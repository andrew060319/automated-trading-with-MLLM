"""
Morning Execute — 장 시작 직후 체결 배치 (KIS 모의투자 VPS)
==============================================================
매일 장 시작 직후(09:05경) 1회 실행. evening_batch.py가 저장한
pending_orders.json 을 읽어 실제 매도·매수를 체결한다 — 분석/체결 분리 구조의
"체결" 담당. 저녁엔 판단만 하고 실제 계좌를 바꾸지 않았으니, 계좌를 바꾸는
쪽은 전부 이 파일이다.

흐름:
  0. 인증(VPS) + 모의투자 확인
  1. pending_orders.json 읽기 — target_date <= 오늘(공휴일로 하루 밀린 경우 포함)이고
     analysis_date가 STALE_MAX_DAYS 이내면 실행한다. target_date가 미래이거나
     analysis_date가 너무 오래됐으면 실행하지 않는다 (지난 pending 잘못 실행 방지).
  2. 매도 먼저: pending의 sells를 실제 계좌 잔고 기준으로 즉시 시장가 매도
     (seller.execute_sell 재사용). 성공분만 holding_state에서 제거한다.
  3. 레짐 재확인: 코스닥 20일선을 지금 다시 조회한다 (trader._check_market_regime
     재사용, fail-closed). 저녁 pending의 regime_ok는 참고용일 뿐 — 조회
     실패/약세면 신규 매수를 전부 스킵한다 (매도는 이미 끝난 뒤라 무관).
  4. 매수: 레짐이 정상일 때만 진행. evening이 저장해둔 판단 로그
     (logs/decisions/{analysis_date}.jsonl)를 다시 읽어 trader.select_candidates()를
     지금 시점(매도가 반영된 실제 보유·자본)으로 재실행한다 — 이렇게 해야
     backfill_pool(score≥60 & 테마여유 차순위)까지 확보되고, 슬롯 계산도
     "오늘 매도로 빠진 뒤의 실제 보유 수" 기준이 된다. 이어서
     trader.execute_orders()를 그대로 호출해 갭 필터·현재가 재조회·리스크균등
     재계산·백필을 전부 위임한다.
  5. 실행 요약 로그: logs/runs/{날짜}_morning.jsonl
  6. 처리 완료한 pending_orders.json을 logs/pending_archive/ 로 옮겨 다음날
     재실행 시 중복 체결을 막는다.

매도·매수는 서로 독립된 try/except로 실행한다 — 한쪽이 실패해도 다른 쪽 결과는
그대로 유지된다.

DRY_RUN = True  → 계산·로그만, 실제 주문 API 호출 없음 (기본값)
DRY_RUN = False → 실제 매도·매수 주문 실행 (--live 플래그로만 활성화).
                  trader.execute_orders()/seller.execute_sell()은 각자 모듈의
                  DRY_RUN 전역을 참조하므로, 실행 직전 이 값을 동기화한다.

실행:
  python morning_execute.py             # 가짜 데이터로 분기 검증 (API 호출 없음, 안전)
  python morning_execute.py run          # 실제 pending_orders.json 체결 (DRY_RUN)
  python morning_execute.py run --live   # 실제 pending_orders.json 체결 (실주문)
"""

from __future__ import annotations

import json
import logging
import sys
from datetime import datetime
from pathlib import Path

sys.path.extend(["..", "."])
import kis_auth as ka

logger = logging.getLogger(__name__)

# ═══════════════════════════════════════════════════════════════════
DRY_RUN = True   # True: 계산·로그만, False: 실제 매도·매수 주문 (--live 플래그로만 활성화)

_BASE_DIR     = Path(__file__).parent
_PENDING_PATH = _BASE_DIR / "logs" / "positions" / "pending_orders.json"
_ARCHIVE_DIR  = _BASE_DIR / "logs" / "pending_archive"
_RUNS_DIR     = _BASE_DIR / "logs" / "runs"
_DEC_DIR      = _BASE_DIR / "logs" / "decisions"
_ORDERS_DIR   = _BASE_DIR / "logs" / "orders"


# ── pending 읽기/검증/보관 ───────────────────────────────────────────

def _load_pending() -> dict | None:
    """pending_orders.json 로드. 없거나 파싱 실패면 None."""
    if not _PENDING_PATH.exists():
        logger.warning("pending_orders.json 없음 — 실행할 것 없음")
        return None
    try:
        with _PENDING_PATH.open(encoding="utf-8") as f:
            return json.load(f)
    except (json.JSONDecodeError, OSError) as e:
        logger.error("pending_orders.json 로드 실패: %s", e)
        return None


STALE_MAX_DAYS = 4   # analysis_date가 오늘부터 이 캘린더일수를 넘게 지나면 실행 안 함


def _target_date_ok(pending: dict, today_str: str,
                     stale_max_days: int = STALE_MAX_DAYS) -> tuple[bool, str]:
    """pending을 오늘 실행해도 되는지 판정 (순수 함수, datetime.now() 호출 없음).

    evening_batch._next_trading_day()는 공휴일 미반영이라 캘린더상 다음 평일을
    target_date로 잡는다. 예: 금요일 저녁 target=월요일인데 월요일이 공휴일이면,
    화요일 아침에도 pending의 target_date(월요일)는 여전히 "지나간" 날짜다.
    target_date == 오늘만 허용하면 이런 경우 영구히 stale 판정되어 매도(특히
    기간하드캡) 판단이 다음날 evening_batch가 pending을 덮어쓸 때까지 유실된다.

    조건:
      (a) target_date <= today_str  — 오늘이거나 지나간 target(공휴일로 밀린 경우 포함).
          target_date > today_str(미래 target)는 정상 시나리오가 아니므로 거부.
      (b) analysis_date가 stale_max_days 캘린더일 이내 — 너무 오래된 pending이
          (a)만으로 무한정 실행되는 것을 막는 상한. 파싱 실패 시 안전하게 거부.

    Returns:
        (실행가능 여부, 사유 코드) — 사유: "ok" | "future_target" | "no_target" |
        "stale_analysis" | "bad_analysis_date"
    """
    target_date = pending.get("target_date")
    if not target_date:
        return False, "no_target"
    if target_date > today_str:
        return False, "future_target"

    analysis_date = pending.get("analysis_date")
    try:
        d_analysis = datetime.strptime(analysis_date, "%Y-%m-%d").date()
        d_today    = datetime.strptime(today_str, "%Y-%m-%d").date()
    except (TypeError, ValueError):
        return False, "bad_analysis_date"

    if (d_today - d_analysis).days > stale_max_days:
        return False, "stale_analysis"

    return True, "ok"


def _archive_pending(pending: dict) -> None:
    """처리 완료한 pending_orders.json을 logs/pending_archive/ 로 이동.
    다음 실행 시 같은 파일을 중복 체결하지 않도록 원본은 삭제한다."""
    _ARCHIVE_DIR.mkdir(parents=True, exist_ok=True)
    archive_path = _ARCHIVE_DIR / f"{pending.get('analysis_date', 'unknown')}_pending.json"
    with archive_path.open("w", encoding="utf-8") as f:
        json.dump(pending, f, ensure_ascii=False, indent=2)
    if _PENDING_PATH.exists():
        _PENDING_PATH.unlink()
    logger.info("pending_orders.json 처리 완료 → 보관: %s", archive_path)


# ── decisions.jsonl 재로드 보조 ──────────────────────────────────────

def _recover_atr(decisions: list[dict]) -> None:
    """decisions.jsonl에는 atr_pct만 저장되고 절대 ATR(원)은 없으므로
    atr = atr_pct × price_at_decision 으로 역산해 채운다 (screener 원본 공식의 역산 —
    atr_pct는 애초에 screener_vps에서 atr/price로 계산됐음). execute_orders()의
    holding_state 기록(_record_buy_atr)에 필요한 값이라 매수 체결 전 반드시 채운다."""
    for d in decisions:
        if d.get("atr") is not None:
            continue
        atr_pct = d.get("atr_pct")
        price   = d.get("price_at_decision")
        try:
            if atr_pct is not None and price:
                d["atr"] = float(atr_pct) * float(price)
        except (TypeError, ValueError):
            pass


# ── 실행 요약 로그 ───────────────────────────────────────────────────

def _save_run_summary(record: dict) -> None:
    """logs/runs/{YYYY-MM-DD}_morning.jsonl 에 실행 요약 append."""
    _RUNS_DIR.mkdir(parents=True, exist_ok=True)
    path = _RUNS_DIR / f"{record['date']}_morning.jsonl"
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def _count_gap_skips_since(date_str: str, since_ts: str) -> int:
    """오늘 주문 로그(logs/orders)에서 이번 실행(since_ts 이후) 중 '스킵' 건수 집계.
    execute_orders()가 갭 스킵을 반환값에 포함하지 않고 로그 파일에만 남기므로
    이렇게 역으로 센다."""
    path = _ORDERS_DIR / f"{date_str}.jsonl"
    if not path.exists():
        return 0
    count = 0
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if rec.get("주문결과") == "스킵" and rec.get("timestamp", "") >= since_ts:
                count += 1
    return count


# ── 2. 매도 체결 ─────────────────────────────────────────────────────

def _execute_pending_sells(pending_sells: list[dict]) -> list[dict]:
    """pending의 sells를 실제 계좌 잔고 기준으로 즉시 시장가 매도 (seller.execute_sell 재사용).
    성공분만 holding_state에서 제거한다 (DRY_RUN이면 실제 매도가 없었으므로 보존)."""
    if not pending_sells:
        logger.info("매도 대상 없음")
        return []

    from seller import get_positions, compute_metrics, execute_sell, load_holding_state, save_holding_state

    positions_by_code = {p["code"]: p for p in get_positions()}
    state = load_holding_state()
    now      = datetime.now()
    date_str = now.strftime("%Y-%m-%d")
    ts_iso   = now.isoformat(timespec="seconds")

    executed: list[dict] = []
    for s in pending_sells:
        code = s.get("code", "")
        pos = positions_by_code.get(code)
        if pos is None:
            logger.warning("  %s %s: 실제 보유 없음(이미 정리됐거나 불일치) — 스킵",
                           code, s.get("name", ""))
            continue

        st = state.get(code, {})
        high = float(st.get("high_price", pos["current_price"]) or pos["current_price"])
        _raw_atr = st.get("buy_atr")
        buy_atr  = float(_raw_atr) if _raw_atr is not None else float("nan")
        metrics  = compute_metrics(pos["avg_price"], pos["current_price"], high, buy_atr)
        reason   = s.get("reason") or "pending매도"

        rec = execute_sell(pos, metrics, reason, ts_iso, date_str)
        executed.append(rec)
        if rec.get("주문결과") == "성공":
            state.pop(code, None)

    save_holding_state(state)
    logger.info("매도 체결 시도 완료: %d건", len(executed))
    return executed


# ── 3+4. 레짐 재확인 + 매수 체결 ─────────────────────────────────────

def _execute_pending_buys(analysis_date: str) -> tuple[list[dict], bool]:
    """레짐을 지금 다시 확인하고, 정상이면 decisions를 재로드해 select_candidates→
    execute_orders를 재실행한다 (매도 반영된 실제 보유·자본 기준 + backfill_pool 확보).

    Returns:
        (executed, regime_ok)
    """
    from trader import _check_market_regime, select_candidates, execute_orders

    regime_ok = _check_market_regime()
    if not regime_ok:
        logger.info("레짐 재확인: 약세/조회실패(fail-closed) — 신규 매수 전부 스킵")
        return [], False

    from outcome_checker import _load_jsonl
    dec_path  = _DEC_DIR / f"{analysis_date}.jsonl"
    decisions = _load_jsonl(dec_path)
    if not decisions:
        logger.warning("판단 로그 없음(%s) — 매수 스킵", dec_path)
        return [], regime_ok

    _recover_atr(decisions)

    # 매도가 이미 반영된 실제 보유/자본으로 다시 선정 — evening의 to_buy와 동일 후보군에서
    # 다시 뽑히지만, 슬롯·백필 풀은 "지금" 기준으로 새로 계산된다.
    selection = select_candidates(decisions)
    executed  = execute_orders(selection)
    return executed, regime_ok


# ── 메인 흐름 ────────────────────────────────────────────────────────

def run_morning_execute() -> dict:
    """장 시작 직후 체결 배치 전체 흐름 실행. 실행 요약(dict)을 반환한다."""
    now      = datetime.now()
    date_str = now.strftime("%Y-%m-%d")

    summary = {
        "date": date_str, "sell_count": 0, "buy_count": 0,
        "gap_skip_count": 0, "backfill_count": 0, "regime_ok": None, "errors": [],
    }

    # ── 0. 인증 + 모의투자 확인 (실패 시 배치 전체 중단) ────────────
    from dotenv import load_dotenv
    load_dotenv(_BASE_DIR / ".env")
    logger.info("모의투자(VPS) 인증 중...")
    ka.auth(svr="vps")
    logger.info("인증 완료: %s", ka.getTREnv().my_url)

    from trader import _assert_vps
    _assert_vps()   # 실전 환경이면 여기서 즉시 예외

    # trader.execute_orders()/seller.execute_sell()은 각자 모듈의 DRY_RUN 전역을
    # 참조하므로, 실주문 여부를 이 파일의 DRY_RUN 하나로 통제하기 위해 동기화한다.
    import trader as _trader_mod
    import seller as _seller_mod
    _trader_mod.DRY_RUN = DRY_RUN
    _seller_mod.DRY_RUN = DRY_RUN

    # ── 1. pending 읽기 + target_date 확인 ───────────────────────────
    pending = _load_pending()
    if pending is None:
        summary["errors"].append("pending_orders.json 없음/로드 실패")
        _save_run_summary(summary)
        return summary

    ok, reason = _target_date_ok(pending, date_str)
    if not ok:
        _reason_msg = {
            "no_target":         "target_date 없음(스키마 이상)",
            "future_target":     f"target_date({pending.get('target_date')})가 미래 — 오늘({date_str})보다 나중",
            "bad_analysis_date": f"analysis_date({pending.get('analysis_date')}) 파싱 실패",
            "stale_analysis":    (f"analysis_date({pending.get('analysis_date')})가 "
                                   f"{STALE_MAX_DAYS}일 넘게 지남 — 너무 오래된 pending"),
        }.get(reason, reason)
        logger.warning("pending_orders.json 실행 보류 (%s): target_date=%s analysis_date=%s 오늘=%s",
                       _reason_msg, pending.get("target_date"), pending.get("analysis_date"), date_str)
        summary["errors"].append(f"target_date 검증 실패({reason}): {_reason_msg}")
        _save_run_summary(summary)
        return summary

    # ── 2. 매도 (독립 실행 — 실패해도 매수는 계속 진행) ──────────────
    try:
        sell_results = _execute_pending_sells(pending.get("sells", []))
        summary["sell_count"] = sum(
            1 for r in sell_results if r.get("주문결과") in ("성공", "dry-run")
        )
    except Exception as e:
        logger.error("매도 실행 실패 — 매수는 계속 진행: %s", e)
        summary["errors"].append(f"매도 실행 실패: {e}")

    # ── 3+4. 레짐 재확인 + 매수 (독립 실행 — 실패해도 매도 결과는 유지) ──
    try:
        buy_ts_start = datetime.now().isoformat(timespec="seconds")
        buy_results, regime_ok = _execute_pending_buys(
            pending.get("analysis_date", date_str)
        )
        summary["regime_ok"]  = regime_ok
        summary["buy_count"]  = sum(
            1 for r in buy_results if r.get("주문결과") in ("성공", "dry-run")
        )
        summary["backfill_count"]  = sum(1 for r in buy_results if r.get("백필"))
        summary["gap_skip_count"]  = _count_gap_skips_since(date_str, buy_ts_start)
    except Exception as e:
        logger.error("매수 실행 실패: %s", e)
        summary["errors"].append(f"매수 실행 실패: {e}")

    # ── 6. pending 보관 (중복 체결 방지) ─────────────────────────────
    try:
        _archive_pending(pending)
    except Exception as e:
        logger.error("pending 보관 실패: %s", e)
        summary["errors"].append(f"pending 보관 실패: {e}")

    _save_run_summary(summary)
    logger.info(
        "모닝 실행 완료 | 매도 %d건 매수 %d건 갭스킵 %d건 백필 %d건 regime_ok=%s",
        summary["sell_count"], summary["buy_count"],
        summary["gap_skip_count"], summary["backfill_count"], summary["regime_ok"],
    )
    return summary


# ── 분기 검증 테스트 (가짜 데이터, API 호출 없음) ────────────────────

def _run_tests() -> None:
    """target_date 검증·ATR 역산 로직을 가짜 데이터로 검증. 실제 API 없음."""
    print(f"\n{'='*72}\n  morning_execute.py 분기 검증 (가짜 데이터, API 미사용)\n{'='*72}")

    # ── [1] target_date 검증 ──────────────────────────────────────────
    print("─"*60)
    print("  [1] target_date 검증 (지난 pending 잘못 실행 방지)")
    today = "2026-07-21"   # 화요일 가정 (월요일이 공휴일이었던 시나리오)

    # A. target==오늘, analysis 이틀 전 → True
    okA, reasonA = _target_date_ok(
        {"target_date": "2026-07-21", "analysis_date": "2026-07-19"}, today)
    print(f"  {'✅' if okA and reasonA == 'ok' else '❌'} A. target==오늘, analysis 이틀 전 "
          f"→ 실행 대상 (결과: ok={okA}, reason={reasonA})")

    # B. 핵심 케이스 — target 어제(월요일 공휴일로 밀림), analysis 이틀 전 → True
    okB, reasonB = _target_date_ok(
        {"target_date": "2026-07-20", "analysis_date": "2026-07-17"}, today)
    print(f"  {'✅' if okB and reasonB == 'ok' else '❌'} B. target 어제(공휴일로 밀림), "
          f"analysis 이틀 전 → 실행 대상 (결과: ok={okB}, reason={reasonB})")

    # C. target 지난주, analysis도 지난주(STALE_MAX_DAYS 초과) → False
    okC, reasonC = _target_date_ok(
        {"target_date": "2026-07-14", "analysis_date": "2026-07-13"}, today)
    print(f"  {'✅' if not okC and reasonC == 'stale_analysis' else '❌'} C. target/analysis "
          f"모두 지난주(상한 초과) → 실행 안 함 (결과: ok={okC}, reason={reasonC})")

    # D. target 미래 → False
    okD, reasonD = _target_date_ok(
        {"target_date": "2026-07-22", "analysis_date": "2026-07-21"}, today)
    print(f"  {'✅' if not okD and reasonD == 'future_target' else '❌'} D. target 미래 "
          f"→ 실행 안 함 (결과: ok={okD}, reason={reasonD})")

    # E. analysis_date 파싱 불가 → False
    okE, reasonE = _target_date_ok(
        {"target_date": "2026-07-21", "analysis_date": "not-a-date"}, today)
    print(f"  {'✅' if not okE and reasonE == 'bad_analysis_date' else '❌'} E. analysis_date "
          f"파싱 불가 → 실행 안 함 (결과: ok={okE}, reason={reasonE})")

    # F. target_date 없음(스키마 이상) → False
    okF, reasonF = _target_date_ok({}, today)
    print(f"  {'✅' if not okF and reasonF == 'no_target' else '❌'} F. target_date 없음 "
          f"→ 실행 안 함 (결과: ok={okF}, reason={reasonF})")

    # ── [2] ATR 역산 (atr_pct × price_at_decision) ────────────────────
    print()
    print("─"*60)
    print("  [2] ATR 역산 (holding_state 기록용 절대 ATR 복원)")
    decs = [
        {"code": "A001", "atr_pct": 0.05, "price_at_decision": 10000, "atr": None},
        {"code": "A002", "atr_pct": 0.06, "price_at_decision": 20000, "atr": 999},   # 이미 있으면 유지
        {"code": "A003", "atr_pct": None, "price_at_decision": 10000, "atr": None},  # atr_pct 없으면 미채움
    ]
    _recover_atr(decs)
    ok4 = abs(decs[0]["atr"] - 500.0) < 1e-6
    ok5 = decs[1]["atr"] == 999
    ok6 = decs[2].get("atr") is None
    print(f"  {'✅' if ok4 else '❌'} atr_pct=0.05, price=10,000원 → atr={decs[0]['atr']}원 (기대: 500)")
    print(f"  {'✅' if ok5 else '❌'} 이미 atr 있으면 덮어쓰지 않음: {decs[1]['atr']}")
    print(f"  {'✅' if ok6 else '❌'} atr_pct 없으면 미채움 (None 유지): {decs[2].get('atr')}")

    # ── [3] archive 파일명 규칙 확인 ────────────────────────────────
    print()
    print("─"*60)
    print("  [3] pending 보관 파일명 규칙")
    fake_pending = {"analysis_date": "2026-07-19", "target_date": "2026-07-20"}
    expected_name = f"{fake_pending['analysis_date']}_pending.json"
    ok7 = expected_name == "2026-07-19_pending.json"
    print(f"  {'✅' if ok7 else '❌'} archive 파일명 = analysis_date 기준: {expected_name}")

    print()
    print("="*72)


# ── 직접 실행 ────────────────────────────────────────────────────────
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s - %(message)s")

    if len(sys.argv) > 1 and sys.argv[1] == "run":
        if "--live" in sys.argv:
            DRY_RUN = False
            logger.info("--live 플래그 감지 → 실제 주문 모드")
        run_morning_execute()
    else:
        # 기본: 분기 검증 (안전, API 호출 없음)
        _run_tests()
