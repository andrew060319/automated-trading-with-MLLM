"""
Poller — 장중 5분 폴링 손절·트레일링 청산 (KIS 모의투자 VPS)
============================================================
배경: 국내 증시엔 서버 스탑로스(자동 손절 주문)가 없다. seller.py처럼 하루 몇 번
도는 배치만으로는 손절·트레일링이 "체크 시점에만 보장"된다 — 장중에 손절선을
뚫고 지나가도 다음 배치가 돌 때까지 방치된다. 이 폴러가 장중 5분 간격으로 보유
전 종목을 감시하는 사실상의 스탑로스 엔진이다.

손절·트레일링 판정은 이 파일이 전담한다. seller.py는 더 이상 손절·트레일링을
다루지 않고 기간초과(LLM)·기간하드캡만 담당한다. 계산식은 exit_logic.py
(compute_metrics/compute_exit_line)를 그대로 재사용 — 여기서 재정의하지 않는다.
매수일 당일 일봉 고가는 seller.py의 update_holding_state()가 이미 제외하므로
동일 함수를 그대로 가져다 쓴다 (매수 전 시간대 고점 오염 방지).

안전장치: 반드시 모의투자(VPS) 환경에서만 동작.
         실전 환경이 감지되면 즉시 예외를 발생시키고 주문하지 않음.

DRY_RUN = True  → 계산·로그만, 실제 주문 API 호출 없음 (기본값)
DRY_RUN = False → 실제 매도 주문 실행 (--live 플래그로만 활성화, trader.py/seller.py와 동일 방식)

동작:
  - 장중(09:00~15:20, 평일)에만 POLL_INTERVAL(5분)마다 순회.
  - 매 사이클: 잔고 조회 → 고점 갱신(매수일 당일 제외) → exit_line 계산 →
    현재가 <= exit_line 이면 즉시 시장가 매도.
  - 개장 직후(09:00~09:05)는 갭 체크 구간: 시가가 exit_line 아래로 열리면
    재량 없이 시가로 즉시 매도 (사유에 "-갭" 플래그).
  - 사이클 1회 실패해도 그 사이클만 로그하고 다음 사이클로 계속 (감시 멈춤 방지).

실행:
  python poller.py              # 가짜 데이터로 분기 검증 (API 호출 없음, 안전)
  python poller.py run           # 실제 장중 폴링 시작 (DRY_RUN, 계산·로그만)
  python poller.py run --live    # 실제 장중 폴링 시작 (실주문)
"""

from __future__ import annotations

import json
import logging
import sys
import time
from datetime import datetime, time as dtime
from pathlib import Path

import pandas as pd

sys.path.extend(["..", "."])
import kis_auth as ka
from domestic_stock_functions import inquire_price, order_cash

# 손절·트레일링 계산은 exit_logic 에서 그대로 재사용 (seller.py와 공유, 중복 정의 금지)
from exit_logic import compute_metrics, compute_exit_line, _is_nan
# 보유 조회·일봉·상태 갱신은 seller.py 의 검증된 함수를 그대로 재사용 (새 매도 로직 작성 금지)
from seller import (
    get_positions, fetch_candles, load_holding_state, save_holding_state,
    update_holding_state, _assert_vps,
)
from screener_vps import calc_atr, ATR_PERIOD, _with_retry

logger = logging.getLogger(__name__)

# ═══════════════════════════════════════════════════════════════════
#  폴러 파라미터 (여기서만 조정)
# ═══════════════════════════════════════════════════════════════════
DRY_RUN         = True             # True: 계산·로그만, False: 실제 매도 주문 (--live 플래그로만 활성화)
POLL_INTERVAL   = 300              # 폴링 주기 (초, 5분)
MARKET_OPEN     = dtime(9, 0)      # 장 시작
MARKET_CLOSE    = dtime(15, 20)    # 장 종료 (감시 종료 시각)
GAP_WINDOW_END  = dtime(9, 5)      # 개장 갭 체크 구간 (09:00~09:05)
ORDER_TYPE      = "01"             # "01": 시장가, "00": 지정가
API_DELAY       = 1.0              # API 호출 간 딜레이 (초, rate limit 대응)

_BASE_DIR  = Path(__file__).parent
_SELLS_DIR = _BASE_DIR / "logs" / "sells"   # seller.py 와 동일 파일 위치 공유


# ── 장중 시간 판별 ───────────────────────────────────────────────────

def _is_market_hours(now: datetime) -> bool:
    """평일 09:00~15:20 장중 여부."""
    if now.weekday() >= 5:   # 5=토, 6=일
        return False
    return MARKET_OPEN <= now.time() <= MARKET_CLOSE


def _is_gap_window(now: datetime) -> bool:
    """개장 직후 갭 체크 구간(09:00~09:05) 여부."""
    if now.weekday() >= 5:
        return False
    return MARKET_OPEN <= now.time() <= GAP_WINDOW_END


# ── 시가 조회 (갭 체크용) ────────────────────────────────────────────

def _fetch_today_open(code: str) -> float:
    """당일 시가 재조회 (개장 직후 갭 체크용). 실패 시 0.0."""
    try:
        df = _with_retry(inquire_price, "demo", "J", code)
        if df is None or df.empty:
            return 0.0
        return float(pd.to_numeric(df.iloc[0].get("stck_oprc", 0), errors="coerce") or 0)
    except Exception as e:
        logger.warning("  시가 재조회 오류 (%s): %s", code, e)
        return 0.0


# ── 매도 주문 & 로그 ─────────────────────────────────────────────────

def _save_sell_log(record: dict) -> None:
    """logs/sells/{YYYY-MM-DD}.jsonl 에 매도 내역 append (seller.py와 동일 파일 공유)."""
    _SELLS_DIR.mkdir(parents=True, exist_ok=True)
    with (_SELLS_DIR / f"{record['date']}.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def _execute_sell(position: dict, exit_line: float, eval_price: float, buy_price: float,
                  buy_atr: float, reason: str, ts_iso: str, date_str: str) -> dict:
    """단일 종목 전량 시장가 매도 (DRY_RUN이면 계산·로그만)."""
    trenv = ka.getTREnv()
    code, name = position["code"], position["name"]
    qty = position["qty"]

    mode_tag = "[DRY-RUN]" if DRY_RUN else "[LIVE]"
    pnl_rate = (eval_price - buy_price) / buy_price if buy_price > 0 else 0.0
    logger.info(
        "%s 청산 매도 | %s(%s) | %d주 전량 | 시장가 %.0f원 | 사유: %s | "
        "손익률 %.2f%% (exit_line %.0f원)",
        mode_tag, name, code, qty, eval_price, reason, pnl_rate * 100, exit_line,
    )

    result_status = "dry-run"
    result_msg    = "DRY_RUN=True, 주문 미실행"

    if not DRY_RUN:
        _assert_vps()   # 실제 주문 직전 한 번 더 환경 확인
        try:
            df_result = order_cash(
                env_dv="demo", ord_dv="sell",
                cano=trenv.my_acct, acnt_prdt_cd=trenv.my_prod,
                pdno=code, ord_dvsn=ORDER_TYPE, ord_qty=str(qty),
                ord_unpr="0" if ORDER_TYPE == "01" else str(int(eval_price)),
                excg_id_dvsn_cd="KRX", sll_type="01",
            )
            if not df_result.empty:
                result_status = "성공"
                result_msg    = str(df_result.iloc[0].to_dict().get("odno", ""))
                logger.info("  매도 성공: %s %s %d주 (주문번호: %s)", code, name, qty, result_msg)
            else:
                result_status, result_msg = "실패", "API 응답 없음 (빈 DataFrame)"
                logger.warning("  매도 실패: %s %s", code, name)
        except Exception as e:
            result_status, result_msg = "오류", str(e)
            logger.error("  매도 오류: %s %s — %s", code, name, e)
        time.sleep(API_DELAY)

    record = {
        "timestamp":    ts_iso,
        "date":         date_str,
        "code":         code,
        "name":         name,
        "수량":          qty,
        "매도가":        eval_price,
        "매입가":        buy_price,
        "손익률":        round(pnl_rate, 6),
        "buy_atr":      None if _is_nan(buy_atr) else round(buy_atr, 4),
        "exit_line":    round(exit_line, 2),
        "사유":          reason,
        "주문결과":      result_status,
        "KIS응답메시지":  result_msg,
        "source":       "poller",
        "dry_run":      DRY_RUN,
    }
    _save_sell_log(record)
    return record


# ── 폴링 사이클 (핵심 로직) ───────────────────────────────────────────

def run_cycle(gap_check: bool = False, sold_codes: set[str] | None = None) -> list[dict]:
    """1회 폴링 사이클: 보유 조회 → 고점 갱신 → exit_line 판정 → (필요시) 매도.

    gap_check=True 이면 개장 직후 구간으로 간주해, 시가가 exit_line 아래로
    열린 종목은 재량 없이 시가로 즉시 매도한다.

    sold_codes: 이번 프로세스 세션(하루 장중) 동안 이미 매도 주문을 낸 code 집합.
        run_poller()가 만들어 매 사이클 그대로 넘긴다(파일로 영속화하지 않음 — 날짜가
        바뀌면 새 프로세스가 새 집합으로 시작). 시장가 주문이 5분 내 미체결이거나
        잔고 API 반영이 늦으면 다음 사이클 positions에 같은 종목이 그대로 남아
        재주문될 수 있는데, 이 집합에 있으면 판정 결과와 무관하게 _execute_sell을
        다시 호출하지 않는다. None이면 이번 호출 한정 빈 집합으로 동작(세션 간
        추적 없음 — 직접 호출/테스트용).
    """
    if sold_codes is None:
        sold_codes = set()
    _assert_vps()
    now      = datetime.now()
    date_str = now.strftime("%Y-%m-%d")
    ts_iso   = now.isoformat(timespec="seconds")

    positions = get_positions()
    if not positions:
        logger.info("감시할 보유 종목 없음")
        return []

    # 고점 갱신용 일봉·ATR (seller.py와 동일하게 매수시점 ATR 우선, 결측 시 근사)
    state = load_holding_state()
    candles_by_code: dict = {}
    atr_by_code: dict = {}
    for p in positions:
        df_c = fetch_candles(p["code"])
        candles_by_code[p["code"]] = df_c
        atr_by_code[p["code"]] = (
            calc_atr(df_c) if not df_c.empty and len(df_c) >= ATR_PERIOD + 1 else float("nan")
        )
        time.sleep(API_DELAY)

    # 고점 갱신 — seller.py의 update_holding_state() 그대로 재사용
    # (매수일 당일 일봉 고가는 이미 제외됨: 매수 전 시간대 오염 방지)
    # prune=False: poller의 positions 스냅샷은 morning_execute가 방금 기록한 신규
    # 매수 엔트리보다 뒤처질 수 있으므로, positions에 없다는 이유로 지우지 않는다
    # (확정 매도로 인한 제거는 아래 state.pop(code)에서 별도로 처리).
    state = update_holding_state(state, positions, atr_by_code, date_str, candles_by_code,
                                  prune=False)

    executed: list[dict] = []
    summary: list[str] = []

    for p in positions:
        code = p["code"]
        st   = state.get(code, {})
        high      = float(st.get("high_price", p["current_price"]) or p["current_price"])
        buy_price = float(st.get("buy_price", p["avg_price"]) or p["avg_price"])
        _raw_atr  = st.get("buy_atr")
        buy_atr   = float(_raw_atr) if _raw_atr is not None else float("nan")

        exit_line = compute_exit_line(buy_price, high, buy_atr)
        trailing  = compute_metrics(buy_price, p["current_price"], high, buy_atr)["trailing_active"]

        eval_price = p["current_price"]
        gap_flag   = False

        if gap_check:
            open_price = _fetch_today_open(code)
            time.sleep(API_DELAY)
            if open_price and open_price > 0 and open_price <= exit_line:
                eval_price = open_price
                gap_flag   = True
                logger.info("  %s %s: 개장 갭 감지 — 시가(%.0f원) <= exit_line(%.0f원)",
                            code, p["name"], open_price, exit_line)

        pnl_rate = (eval_price - buy_price) / buy_price if buy_price > 0 else 0.0
        summary.append(
            f"  {code} {p['name']} | 손익 {pnl_rate*100:+.2f}% | 현재가 {eval_price:,.0f}원 "
            f"exit_line {exit_line:,.0f}원 | {'트레일링대기' if trailing else '손절대기'}"
        )

        if eval_price <= exit_line:
            if code in sold_codes:
                logger.info("  %s %s: 이번 세션에 이미 매도 시도함 — 재주문 스킵 "
                            "(잔고/체결 반영 대기 중일 수 있음)", code, p["name"])
            else:
                reason = ("트레일링익절" if trailing else "손절") + ("-갭" if gap_flag else "")
                rec = _execute_sell(p, exit_line, eval_price, buy_price, buy_atr,
                                    reason, ts_iso, date_str)
                executed.append(rec)
                # 결과와 무관하게 추가: 성공이면 재주문 불필요, 실패/오류여도 같은
                # 사이클 타이밍 문제로 계속 재발사하는 것보다 그날은 멈추는 게 안전
                # (진짜 미체결이면 다음날 seller/poller가 다시 잡는다). DRY_RUN도 동일 —
                # 체결 개념이 없어 매 사이클 반복 매도로 로그가 찍히는 것을 막는다.
                sold_codes.add(code)
                if rec.get("주문결과") == "성공":
                    state.pop(code, None)   # 실제 매도 성공한 경우만 holding_state 에서 제거
                                            # (DRY_RUN이면 실제 매도가 없었으므로 고점 추적 보존)

    save_holding_state(state)

    logger.info("사이클 요약 | 감시 %d종목 | 매도 %d건", len(positions), len(executed))
    for line in summary:
        logger.info(line)

    return executed


def run_poller() -> None:
    """장중(09:00~15:20, 평일)에만 POLL_INTERVAL마다 run_cycle() 반복.

    장 시작 전이면 짧은 간격으로 대기하며 개장을 기다리고, 장 마감 이후나
    주말이면 종료한다. 사이클 1회가 예외로 실패해도 감시를 멈추지 않는다.
    """
    mode_tag = "[DRY-RUN]" if DRY_RUN else "[LIVE]"
    logger.info("%s 폴러 시작 | POLL_INTERVAL=%d초", mode_tag, POLL_INTERVAL)

    # 이번 프로세스 세션(하루 장중) 동안 매도 주문을 이미 낸 code — 파일로
    # 영속화하지 않는다. 날짜가 바뀌면(폴러 재시작) 새 프로세스가 새 집합으로 시작.
    sold_codes: set[str] = set()

    while True:
        now = datetime.now()

        if now.weekday() >= 5:
            logger.info("주말(%s) — 폴러 종료", now.strftime("%Y-%m-%d"))
            return
        if now.time() > MARKET_CLOSE:
            logger.info("장 마감 이후(%s) — 폴러 종료", now.strftime("%H:%M:%S"))
            return
        if now.time() < MARKET_OPEN:
            wait_s = min(POLL_INTERVAL, 60)
            logger.info("장 시작 전(%s) — %d초 후 재확인", now.strftime("%H:%M:%S"), wait_s)
            time.sleep(wait_s)
            continue

        gap_check = _is_gap_window(now)
        try:
            run_cycle(gap_check=gap_check, sold_codes=sold_codes)
        except Exception as e:
            logger.error("사이클 오류 — 감시 계속: %s", e)

        time.sleep(POLL_INTERVAL)


# ── 분기 검증 테스트 (가짜 데이터, API 호출 없음) ────────────────────

def _run_tests() -> None:
    """exit_line 판정·매수일 당일 고가 오염 방지·개장 갭·장시간 판별을 검증. 실제 API 없음."""
    print(f"\n{'='*72}\n  poller.py 분기 검증 (가짜 데이터, API 미사용)\n{'='*72}")
    print(f"  POLL_INTERVAL={POLL_INTERVAL}초  장중={MARKET_OPEN}~{MARKET_CLOSE}  "
          f"갭체크={MARKET_OPEN}~{GAP_WINDOW_END}\n")

    # ── [1] exit_line 판정이 exit_logic(=seller의 기존 계산)과 동일한지 ──
    print("─"*60)
    print("  [1] exit_line 판정 (exit_logic.compute_metrics 기반 — seller와 동일 계산 재사용)")

    def show(label: str, avg_price: float, current_price: float, high_price: float,
             buy_atr: float, expect_sell: bool) -> None:
        exit_line = compute_exit_line(avg_price, high_price, buy_atr)
        m = compute_metrics(avg_price, current_price, high_price, buy_atr)
        sell = current_price <= exit_line
        ok = "✅" if sell == expect_sell else "❌"
        reason = "트레일링익절" if m["trailing_active"] else "손절"
        print(f"  [{label}] {ok} exit_line={exit_line:,.1f}  현재가={current_price:,.0f}  "
              f"매도={sell}({reason if sell else '-'})  (기대: {expect_sell})")

    show("손절선 이탈(atr_pct=4%)", 10000, 9300, 10000, 400, True)          # stop_price=9400
    show("트레일 발동 후 하락(atr_pct=6%)", 10000, 10900, 11600, 600, True)  # trail_exit=11000
    show("정상범위(보유중)", 10000, 10200, 10500, 600, False)
    print()

    # ── [2] 매수일 당일 고가 오염 방지 (버그1 회귀, seller.update_holding_state 재사용) ──
    print("─"*60)
    print("  [2] 매수일 당일 고가 오염 방지 (seller.update_holding_state 그대로 재사용)")
    from unittest.mock import patch
    import seller as _seller
    candles = pd.DataFrame({
        "stck_bsop_date": ["20260720"],
        "stck_hgpr":      ["11600"],   # 매수일 당일 아침 급등
        "stck_clpr":      ["10200"],
    })
    with patch.object(_seller, "_lookup_buy_date", return_value="2026-07-20"):
        state = update_holding_state(
            state={},
            positions=[{"code": "X001", "name": "테스트X", "qty": 10,
                        "avg_price": 10000, "current_price": 10000}],
            atr_by_code={"X001": 500}, today_str="2026-07-20",
            candles_by_code={"X001": candles},
            prune=False,   # run_cycle()과 동일하게 prune=False로 호출
        )
    high = state["X001"]["high_price"]
    ok_bugfix = high == 10000
    print(f"  {'✅' if ok_bugfix else '❌'} 매수일 당일 high_price = {high:,.0f}원 "
          f"(기대: 10,000원 — 아침 고점 11,600원 미반영, 트레일링 오발동 방지)\n")

    # 다음날 실제로 고가를 찍으면 반영되는지도 함께 확인
    candles2 = pd.DataFrame({
        "stck_bsop_date": ["20260720", "20260721"],
        "stck_hgpr":      ["11600", "11700"],
        "stck_clpr":      ["10200", "11500"],
    })
    state2 = update_holding_state(
        state={"X001": {"high_price": 10000, "buy_date": "2026-07-20",
                        "buy_price": 10000, "buy_atr": 500}},
        positions=[{"code": "X001", "name": "테스트X", "qty": 10,
                    "avg_price": 10000, "current_price": 11200}],
        atr_by_code={"X001": 500}, today_str="2026-07-21",
        candles_by_code={"X001": candles2},
        prune=False,   # run_cycle()과 동일하게 prune=False로 호출
    )
    high2 = state2["X001"]["high_price"]
    ok_nextday = high2 == 11700
    print(f"  {'✅' if ok_nextday else '❌'} 매수 다음날 high_price = {high2:,.0f}원 "
          f"(기대: 11,700원 — 다음날 고가는 정상 반영)\n")

    # ── [3] 개장 갭 판정 (시가가 exit_line 아래로 열리면 즉시매도) ────
    print("─"*60)
    print("  [3] 개장 갭 판정 (시가 <= exit_line 이면 즉시매도)")
    buy_price, high_price, buy_atr = 10000, 10000, 400   # 손절선(stop_price)=9400
    exit_line = compute_exit_line(buy_price, high_price, buy_atr)
    gap_open    = 9200   # exit_line 아래로 갭다운 시가
    normal_open = 9600   # exit_line 위로 정상 개장
    gap_sell    = gap_open <= exit_line
    normal_sell = normal_open <= exit_line
    print(f"  exit_line={exit_line:,.0f}원  갭 시가={gap_open:,.0f}원  "
          f"{'✅ 갭 즉시매도 판정' if gap_sell else '❌ 미판정(버그)'}")
    print(f"  exit_line={exit_line:,.0f}원  정상 시가={normal_open:,.0f}원  "
          f"{'❌ 오판정(매도, 버그)' if normal_sell else '✅ 갭 미해당 (정상 사이클로 진행)'}\n")

    # ── [4] 장중 시간 판별 ────────────────────────────────────────────
    print("─"*60)
    print("  [4] 장중 시간 판별 (_is_market_hours / _is_gap_window)")
    from datetime import datetime as _dt
    cases = [
        ("평일(월) 09:00 개장",     _dt(2026, 7, 20, 9, 0),  True,  True),
        ("평일(월) 09:05 갭구간 끝", _dt(2026, 7, 20, 9, 5),  True,  True),
        ("평일(월) 09:06 갭구간 밖", _dt(2026, 7, 20, 9, 6),  True,  False),
        ("평일(월) 12:00 장중",     _dt(2026, 7, 20, 12, 0), True,  False),
        ("평일(월) 15:20 마감",     _dt(2026, 7, 20, 15, 20), True, False),
        ("평일(월) 15:21 장외",     _dt(2026, 7, 20, 15, 21), False, False),
        ("평일(월) 08:59 장전",     _dt(2026, 7, 20, 8, 59), False, False),
        ("토요일 10:00",           _dt(2026, 7, 25, 10, 0), False, False),
    ]
    all_time_ok = True
    for label, dt, expect_market, expect_gap in cases:
        m_ok = _is_market_hours(dt) == expect_market
        g_ok = _is_gap_window(dt) == expect_gap
        all_time_ok &= (m_ok and g_ok)
        print(f"  {'✅' if m_ok and g_ok else '❌'} {label}: "
              f"장중={_is_market_hours(dt)}(기대{expect_market})  "
              f"갭구간={_is_gap_window(dt)}(기대{expect_gap})")

    print()

    # ── [5] 세션 내 동일 종목 중복 매도 방지 (sold_codes) ──────────────
    print("─"*60)
    print("  [5] 세션 내 동일 종목 중복 매도 방지 (run_cycle sold_codes, API 없음)")

    _fake_position = {"code": "X001", "name": "테스트X", "qty": 10,
                       "avg_price": 10000, "current_price": 9000}   # 손절선 이탈 유도
    _fake_state = {"X001": {"high_price": 10000, "buy_date": "2026-07-20",
                            "buy_price": 10000, "buy_atr": 400}}

    _sell_calls = {"n": 0}

    def _fake_execute_sell(*args, **kwargs):
        _sell_calls["n"] += 1
        return {"주문결과": "dry-run", "code": "X001"}

    _orig = {
        name: globals()[name]
        for name in ("_assert_vps", "get_positions", "load_holding_state",
                     "fetch_candles", "save_holding_state", "_execute_sell")
    }
    globals()["_assert_vps"]        = lambda: None
    globals()["get_positions"]      = lambda: [dict(_fake_position)]
    globals()["load_holding_state"] = lambda: {k: dict(v) for k, v in _fake_state.items()}
    globals()["fetch_candles"]      = lambda code: pd.DataFrame()
    globals()["save_holding_state"] = lambda state: None
    globals()["_execute_sell"]      = _fake_execute_sell
    try:
        _sold_codes: set[str] = set()

        run_cycle(gap_check=False, sold_codes=_sold_codes)
        ok_first_sell  = _sell_calls["n"] == 1
        ok_added       = "X001" in _sold_codes
        print(f"  {'✅' if ok_first_sell else '❌'} 1회차: 손절선 이탈 종목 → _execute_sell 호출 "
              f"(호출횟수={_sell_calls['n']}, 기대 1)")
        print(f"  {'✅' if ok_added else '❌'} 1회차 후: code가 sold_codes에 추가됨 "
              f"(sold_codes={_sold_codes})")

        run_cycle(gap_check=False, sold_codes=_sold_codes)
        ok_skipped = _sell_calls["n"] == 1   # 2회차에도 여전히 손절선 이탈이지만 재호출 안 됨
        print(f"  {'✅' if ok_skipped else '❌'} 2회차: 같은 code가 sold_codes에 있음 → "
              f"_execute_sell 재호출 안 됨 (누적 호출횟수={_sell_calls['n']}, 기대 1)")
    finally:
        for name, fn in _orig.items():
            globals()[name] = fn

    print()
    print("="*72)


# ── 직접 실행 ────────────────────────────────────────────────────────
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s - %(message)s")

    if len(sys.argv) > 1 and sys.argv[1] == "run":
        if "--live" in sys.argv:
            DRY_RUN = False
            logger.info("--live 플래그 감지 → 실제 주문 모드")

        from dotenv import load_dotenv
        load_dotenv(_BASE_DIR / ".env")
        logger.info("모의투자(VPS) 인증 중...")
        ka.auth(svr="vps")
        logger.info("인증 완료: %s", ka.getTREnv().my_url)

        run_poller()
    else:
        # 기본: 분기 검증 (안전, API 호출 없음)
        _run_tests()
