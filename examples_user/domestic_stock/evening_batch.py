"""
Evening Batch — 장 마감 후 분석·판단 배치 (KIS 모의투자 VPS)
================================================================
매일 장 마감 후(16:00경) 1회 실행. 실제 주문은 절대 내지 않고, 다음 거래일
아침 실행할 주문 계획을 logs/positions/pending_orders.json 에 저장한다.
모의투자는 예약주문을 지원하지 않아 "저녁 분석 → 아침 체결"을 두 단계로
분리했다 — 이 배치는 분석/판단만, 실제 체결은 다음 단계(예: morning_execute.py,
미구현)가 pending_orders.json을 읽어 담당한다.

흐름:
  0. 인증(VPS) + 모의투자 확인
  1. 채점: outcome_checker.run_outcome_check() — 과거 판단 1/3/5일 성과 채점
  2. 매도 판단: seller.judge_sells() — 기간하드캡(12영업일)·기간초과(7영업일)
     LLM 판단만. 손절·트레일링은 poller.py가 장중에 처리하므로 여기선 다루지
     않는다. "정리" 결정된 종목만 pending의 sells 목록에 담는다.
  3. 매수 분석: screener_vps → llm_analyzer → trader.select_candidates()
     (score≥60, 테마제한, 슬롯/일일한도까지). 실제 주문(trader.execute_orders)은
     호출하지 않는다 — 갭 필터·현재가 재조회·백필은 아침 실행 단계 소관이며,
     저녁 시점 가격(analysis_price)은 참고용일 뿐이다.
  4. pending_orders.json 저장 + 실행 요약 로그 기록.

각 단계는 독립적으로 실패해도 로그만 남기고 다음 단계로 진행한다
(인증 실패만 배치 전체를 중단시킨다).

실행:
  python evening_batch.py    # 실제 인증 → 채점 → 판단 → 분석 → pending_orders.json 저장
"""

from __future__ import annotations

import json
import logging
import sys
from datetime import datetime, timedelta
from pathlib import Path

sys.path.extend(["..", "."])
import kis_auth as ka

logger = logging.getLogger(__name__)

_BASE_DIR     = Path(__file__).parent
_PENDING_PATH = _BASE_DIR / "logs" / "positions" / "pending_orders.json"
_RUNS_DIR     = _BASE_DIR / "logs" / "runs"


# ── 날짜 유틸 ─────────────────────────────────────────────────────────

def _next_trading_day(d: datetime) -> str:
    """다음 거래일(캘린더상 다음 평일) 문자열(YYYY-MM-DD) 반환. 공휴일은 미반영."""
    nxt = d + timedelta(days=1)
    while nxt.weekday() >= 5:   # 5=토, 6=일
        nxt += timedelta(days=1)
    return nxt.strftime("%Y-%m-%d")


# ── 실행 요약 로그 ───────────────────────────────────────────────────

def _save_run_summary(record: dict) -> None:
    """logs/runs/{YYYY-MM-DD}_evening.jsonl 에 실행 요약 append."""
    _RUNS_DIR.mkdir(parents=True, exist_ok=True)
    path = _RUNS_DIR / f"{record['date']}_evening.jsonl"
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


# ── 매도 판단 결과 → pending 스키마 변환 ──────────────────────────────

def _map_sell_reason(reason: str) -> str:
    """seller.judge_sells()의 내부 사유 문자열을 pending_orders 스키마 값으로 정규화.
    LLM 승인 매도는 "기간초과-LLM(근거...)" 형태라 startswith로 매칭한다."""
    if reason.startswith("기간하드캡"):
        return "기간하드캡"
    if reason.startswith("기간초과"):
        return "기간초과LLM"
    return reason


# ── 매수 분석 보조: 스크리너 df에서 가격·ATR 보완 ─────────────────────

def _inject_price_atr(decisions: list[dict], df) -> None:
    """screener df에서 가격/ATR 보완 (trader.py __main__ 과 동일 패턴 재사용)."""
    price_map   = {str(r["iscd"]): float(r.get("price", 0) or 0) for _, r in df.iterrows()}
    atr_map     = {str(r["iscd"]): r.get("atr")     for _, r in df.iterrows()}
    atr_pct_map = {str(r["iscd"]): r.get("atr_pct") for _, r in df.iterrows()}
    for d in decisions:
        c = str(d.get("code", ""))
        if not d.get("price_at_decision"):
            d["price_at_decision"] = price_map.get(c, 0)
        if d.get("atr") is None:
            d["atr"] = atr_map.get(c)
        if d.get("atr_pct") is None:
            d["atr_pct"] = atr_pct_map.get(c)


# ── 메인 흐름 ────────────────────────────────────────────────────────

def run_evening_batch() -> dict:
    """장 마감 후 분석 배치 전체 흐름 실행. 저장한 pending_orders 내용을 반환한다."""
    now         = datetime.now()
    date_str    = now.strftime("%Y-%m-%d")
    target_date = _next_trading_day(now)

    summary = {
        "date": date_str, "target_date": target_date,
        "scored": 0, "sell_count": 0, "buy_count": 0,
        "regime_ok": None, "errors": [],
    }

    # ── 0. 인증 + 모의투자 확인 (실패 시 배치 전체 중단) ────────────
    from dotenv import load_dotenv
    load_dotenv(_BASE_DIR / ".env")
    logger.info("모의투자(VPS) 인증 중...")
    ka.auth(svr="vps")
    logger.info("인증 완료: %s", ka.getTREnv().my_url)

    from trader import _assert_vps
    _assert_vps()   # 실전 환경이면 여기서 즉시 예외 — 배치 시작조차 안 함

    # ── 1. 채점 ──────────────────────────────────────────────────────
    try:
        from outcome_checker import run_outcome_check
        stats = run_outcome_check()
        summary["scored"] = stats.get("checked", 0) if stats else 0
        logger.info("채점 완료: %d건", summary["scored"])
    except Exception as e:
        logger.error("채점 실패 — 계속 진행: %s", e)
        summary["errors"].append(f"채점 실패: {e}")

    # ── 2. 매도 판단 (LLM 영역만 — 손절·트레일링은 poller.py 소관) ──
    sells: list[dict] = []
    try:
        from seller import judge_sells
        confirmed = judge_sells()   # [(position, metrics, reason), ...]
        for p, metrics, reason in confirmed:
            sells.append({
                "code":           p["code"],
                "name":           p["name"],
                "quantity":       p["qty"],
                "reason":         _map_sell_reason(reason),
                "analysis_price": p["current_price"],
            })
        summary["sell_count"] = len(sells)
        logger.info("매도 판단 완료: %d건", len(sells))
    except Exception as e:
        logger.error("매도 판단 실패 — 계속 진행: %s", e)
        summary["errors"].append(f"매도 판단 실패: {e}")

    # ── 3. 매수 분석 (screener → llm_analyzer → trader.select_candidates) ──
    buys: list[dict] = []
    regime_ok = True
    try:
        from screener_vps import main as run_screener
        df = run_screener()
        if df is None or df.empty:
            logger.warning("스크리너 결과 없음 — 매수 분석 스킵")
        else:
            from llm_analyzer import analyze_candidates
            decisions = analyze_candidates(df)   # 판단 로그(decisions)는 여기서 저장됨
            if not decisions:
                logger.warning("LLM 분석 결과 없음 — 매수 분석 스킵")
            else:
                _inject_price_atr(decisions, df)

                from trader import select_candidates
                selection = select_candidates(decisions)   # 실제 주문(execute_orders)은 호출 안 함
                regime_ok = selection.get("regime_ok", True)
                for d in selection.get("to_buy", []):
                    buys.append({
                        "code":           d.get("code"),
                        "name":           d.get("name"),
                        "score":          d.get("score"),
                        "theme":          d.get("theme"),
                        "risk_flag":      d.get("risk_flag"),
                        "confidence":     d.get("confidence"),
                        "planned_weight": d.get("planned_weight"),
                        "analysis_price": d.get("price_at_decision"),
                        "buy_atr":        d.get("atr"),
                    })
        summary["buy_count"] = len(buys)
        summary["regime_ok"] = regime_ok
        logger.info("매수 분석 완료: %d건 (regime_ok=%s)", len(buys), regime_ok)
    except Exception as e:
        logger.error("매수 분석 실패 — 계속 진행: %s", e)
        summary["errors"].append(f"매수 분석 실패: {e}")

    # ── 4. pending_orders.json 저장 ──────────────────────────────────
    pending = {
        "analysis_date": date_str,
        "target_date":   target_date,
        "sells":         sells,
        "buys":          buys,
        "regime_ok":     regime_ok,
    }
    _PENDING_PATH.parent.mkdir(parents=True, exist_ok=True)
    with _PENDING_PATH.open("w", encoding="utf-8") as f:
        json.dump(pending, f, ensure_ascii=False, indent=2)
    logger.info("pending_orders.json 저장 완료: %s (매도 %d건, 매수 %d건, target_date=%s)",
                _PENDING_PATH, len(sells), len(buys), target_date)

    _save_run_summary(summary)
    return pending


# ── 직접 실행 ────────────────────────────────────────────────────────
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s - %(message)s")
    run_evening_batch()
