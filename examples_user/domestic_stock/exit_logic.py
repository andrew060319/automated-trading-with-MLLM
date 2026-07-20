"""
exit_logic.py — ATR 기반 손절·트레일링 청산선 계산 (seller.py/poller.py 공용)
================================================================================
국내 증시엔 서버 스탑로스가 없어 이 계산의 실질 집행은 poller.py(장중 5분 폴링)가
전담한다. seller.py는 더 이상 손절·트레일링을 판정하지 않는다(기간초과 LLM 판단·
기간하드캡만 담당). 이 모듈이 손절·트레일링 계산의 유일한 정의처 — 다른 곳에서
재정의하지 말고 항상 여기서 import.

계산식(변경 금지):
  손절선   = 매수가 - 1.5×buy_atr  (최대 손절폭 -12% 캡, buy_atr 없으면 -12% 캡 폴백)
  발동선   = 매수가 + 2.5×buy_atr  (고점이 이 가격에 닿아야 트레일링 켜짐)
  트레일선 = max(고점 - 1.0×buy_atr, 매수가×1.01)  (발동 후에만 작동, 본전+1% 마지노선)

실행:
  python exit_logic.py    # 손절·트레일링 계산 자체 검증 (가짜 데이터, API 없음)
"""

from __future__ import annotations

import logging

logger = logging.getLogger(__name__)

# ── 손절·트레일링 상수 (여기서만 조정 — seller.py/poller.py 공용) ────
STOP_ATR_MULT        = 1.5      # 손절폭 = 1.5 × buy_atr (매수가 기준)
STOP_CAP             = -0.12    # 손절폭 상한 (최대 -12%)
ACTIVATE_ATR_MULT    = 2.5      # 발동선 = 매수가 + 2.5 × buy_atr (손익비 1.67:1)
TRAIL_ATR_MULT       = 1.0      # 트레일폭 = 1.0 × buy_atr
MIN_PROFIT_ON_TRAIL  = 0.01     # 트레일 익절 최소 보장 수익 (본전+1%, 수수료·거래세 커버)


def _is_nan(v: float) -> bool:
    """NaN 판별 (math/numpy 의존 없이)."""
    return v != v


def compute_metrics(avg_price: float, current_price: float, high_price: float,
                    buy_atr: float) -> dict:
    """ATR 기반 손절·트레일링 메트릭 계산.

    buy_atr: 매수 시점 ATR(절대값, 원). holding_state.buy_atr 에서 가져옴(매일 재계산 아님).
             NaN이면 손절 캡(STOP_CAP=-12%) 폴백, 트레일링 비활성.

    손절선   = 매수가 - 1.5×buy_atr  (최대 손절폭 -12%)
    발동선   = 매수가 + 2.5×buy_atr  (고점이 이 가격에 닿아야 트레일링 켜짐)
    트레일선 = max(고점 - 1.0×buy_atr, 매수가×1.01)  (발동 후에만 작동)
    """
    max_profit_rate = (high_price - avg_price) / avg_price if avg_price > 0 else 0.0
    pnl_rate        = (current_price - avg_price) / avg_price if avg_price > 0 else 0.0
    breakeven_floor = avg_price * (1 + MIN_PROFIT_ON_TRAIL)

    if _is_nan(buy_atr) or buy_atr <= 0 or avg_price <= 0:
        # ATR 없음 — 손절 캡 폴백, 트레일링 비활성
        buy_atr_pct      = float("nan")
        stop_pct         = STOP_CAP
        trailing_active  = False
        activate_abs     = float("nan")
        trail_exit_price = float("nan")
    else:
        buy_atr_pct     = buy_atr / avg_price
        raw_stop        = -(STOP_ATR_MULT * buy_atr_pct)        # 음수, e.g. -0.06
        stop_pct        = max(raw_stop, STOP_CAP)               # 캡 적용 (예: -0.06 → -0.06, -0.15 → -0.12)
        activate_abs    = avg_price + ACTIVATE_ATR_MULT * buy_atr
        trailing_active = high_price >= activate_abs
        if trailing_active:
            trail_line       = high_price - TRAIL_ATR_MULT * buy_atr
            trail_exit_price = max(trail_line, breakeven_floor)  # 본전+1% 마지노선
        else:
            trail_exit_price = float("nan")

    stop_price = avg_price * (1 + stop_pct)
    return {
        "avg_price":        avg_price,
        "current_price":    current_price,
        "high_price":       high_price,
        "buy_atr":          buy_atr,
        "buy_atr_pct":      buy_atr_pct,
        "pnl_rate":         pnl_rate,
        "max_profit_rate":  max_profit_rate,
        "stop_pct":         stop_pct,           # 실제 손절률 (음수, 예: -0.06)
        "stop_price":       stop_price,
        "trailing_active":  trailing_active,    # 발동 여부 (고점 >= activate_abs)
        "activate_abs":     activate_abs,       # 발동 절대가
        "trail_exit_price": trail_exit_price,   # 익절 트리거가 (발동 전엔 NaN)
        "breakeven_floor":  breakeven_floor,
    }


def compute_exit_line(avg_price: float, high_price: float, buy_atr: float) -> float:
    """현재 상태(고점 등)로부터 즉시 청산 판정선(exit_line) 산출.

    compute_metrics()를 그대로 재사용 — 트레일링 미발동 시 손절선(stop_price),
    발동 시 트레일선(trail_exit_price) 중 해당하는 값을 반환한다.
    판정: 현재가(또는 갭 발생 시 시가) <= exit_line 이면 매도.
    손절·트레일 두 경로를 단일 비교로 통합한다 (poller.py가 이 값으로 판정).
    """
    m = compute_metrics(avg_price, avg_price, high_price, buy_atr)
    if m["trailing_active"] and not _is_nan(m["trail_exit_price"]):
        return m["trail_exit_price"]
    return m["stop_price"]


# ── 자체 검증 (가짜 데이터, API 없음) ─────────────────────────────────

def _run_tests() -> None:
    """손절·트레일링 계산 자체 분기 검증. 실제 API 없음."""
    print(f"\n{'='*72}\n  exit_logic.py 계산 검증 (가짜 데이터, API 미사용)\n{'='*72}")
    print(f"  상수: STOP_ATR_MULT={STOP_ATR_MULT} STOP_CAP={STOP_CAP:+.0%}  "
          f"ACTIVATE_ATR_MULT={ACTIVATE_ATR_MULT} TRAIL_ATR_MULT={TRAIL_ATR_MULT}  "
          f"본전+{MIN_PROFIT_ON_TRAIL:.0%}\n")

    def _p(v: float) -> str:
        return "NaN" if _is_nan(v) else f"{v*100:.2f}%"

    def _r(v: float) -> str:
        return "NaN" if _is_nan(v) else f"{v:,.1f}"

    def show(label: str, avg_price: float, current_price: float, high_price: float,
             buy_atr: float, expect_sell: bool) -> None:
        m = compute_metrics(avg_price, current_price, high_price, buy_atr)
        exit_line = compute_exit_line(avg_price, high_price, buy_atr)
        sell = current_price <= exit_line
        ok = "✅" if sell == expect_sell else "❌"
        print(f"[{label}] {ok} exit_line={exit_line:,.1f}  현재가={current_price:,.0f}  "
              f"매도판정={sell}  (기대: {expect_sell})")
        print(f"     buy_atr_pct={_p(m['buy_atr_pct'])}  손익={m['pnl_rate']*100:+.2f}%  "
              f"trailing_active={m['trailing_active']}  trail_exit={_r(m['trail_exit_price'])}\n")

    # A. 손절: atr_pct=4% → 손절폭=6%, stop_price=9400, current=9300(-7%) → 매도
    show("A 손절(atr_pct=4%)", 10000, 9300, 10000, 400, True)

    # B. 손절 캡: atr_pct=10% → raw손절폭 15%→STOP_CAP -12%, stop_price=8800, current=8700 → 매도
    show("B 손절 캡(atr_pct=10%)", 10000, 8700, 10000, 1000, True)
    m_b = compute_metrics(10000, 8700, 10000, 1000)
    cap_ok = abs(m_b["stop_pct"] - STOP_CAP) < 1e-9
    print(f"     ⮕ 핵심검증: stop_pct=={STOP_CAP:+.0%} (STOP_CAP 적용됨)? {'✅' if cap_ok else '❌'}\n")

    # C. 트레일링 발동+익절: activate_abs=11500, high=11600(발동), trail_exit=11000, current=11000 → 매도
    show("C 트레일링 발동+익절(atr_pct=6%)", 10000, 11000, 11600, 600, True)
    m_c = compute_metrics(10000, 11000, 11600, 600)
    print(f"     ⮕ 핵심검증: trailing_active=True? {'✅' if m_c['trailing_active'] is True else '❌'}\n")

    # D. 트레일링 미발동: high=11400(<11500 미발동) → stop_price 기준, current=11200 → 매도 아님
    show("D 트레일링 미발동(high<발동선)", 10000, 11200, 11400, 600, False)
    m_d = compute_metrics(10000, 11200, 11400, 600)
    print(f"     ⮕ 핵심검증: trailing_active=False? {'✅' if m_d['trailing_active'] is False else '❌'}\n")

    # E. 본전+1% 마지노선: high=12000, trail_line=11400, floor=10100, trail_exit=11400, current=11300 → 매도
    show("E 본전+1% 마지노선", 10000, 11300, 12000, 600, True)
    e_m = compute_metrics(10000, 11300, 12000, 600)
    floor_ok = e_m["trail_exit_price"] >= 10000 * (1 + MIN_PROFIT_ON_TRAIL) - 1e-6
    print(f"     ⮕ 핵심검증: trail_exit({_r(e_m['trail_exit_price'])}) "
          f">= 본전+1%({10000*(1+MIN_PROFIT_ON_TRAIL):,.0f})? {'✅' if floor_ok else '❌'}\n")

    # G. ATR 없음 → STOP_CAP 폴백, trailing 비활성, current=8700(-13%) → 매도
    show("G ATR없음→STOP_CAP폴백", 10000, 8700, 10000, float("nan"), True)
    g_m = compute_metrics(10000, 8700, 10000, float("nan"))
    trail_off = g_m["trailing_active"] is False
    stop_cap  = abs(g_m["stop_pct"] - STOP_CAP) < 1e-9
    print(f"     ⮕ 핵심검증: trailing_active=False? {'✅' if trail_off else '❌'}  "
          f"stop_pct=={STOP_CAP:+.0%} (STOP_CAP 폴백)? {'✅' if stop_cap else '❌'}\n")

    print("="*72)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s - %(message)s")
    _run_tests()
