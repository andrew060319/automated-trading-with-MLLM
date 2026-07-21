"""
Seller — 보유기간 기반 매도 판정: 기간초과 LLM 판단 + 기간하드캡 (KIS 모의투자 VPS)
====================================================================================
손절·트레일링은 이 파일이 아니라 poller.py가 전담한다. 국내 증시엔 서버 스탑로스가
없어, seller.py처럼 하루 몇 번 도는 배치만으로는 손절이 "체크 시점에만 보장"되는
문제가 있었다 — poller.py가 장중 5분 간격으로 전 종목을 감시하는 사실상의 스탑로스
엔진이다. 손절·트레일링 계산식(compute_metrics/compute_exit_line)은 exit_logic.py에
있고 seller.py·poller.py가 함께 import한다 (중복 정의 금지).

안전장치: 반드시 모의투자(VPS) 환경에서만 동작.
         실전 환경이 감지되면 즉시 예외를 발생시키고 주문하지 않음.

DRY_RUN = True  → 계산·로그만, 실제 주문 API 호출 없음 (기본값)
DRY_RUN = False → 실제 매도 주문 실행 (--live 플래그로만 활성화, trader.py와 동일 방식)

매도 규칙 (보유 종목별, 먼저 걸리는 규칙 우선):
  1. 기간하드캡    : 보유영업일 > HARD_MAX_HOLDING_DAYS → LLM 무관 무조건 매도(정리)
                     (LLM이 계속 hold로 폴백해도 무기한 보유되는 것을 방지)
  2. 기간초과      : 보유영업일 > MAX_HOLDING_DAYS → LLM 판단(hold/sell)
  3. 정상보유      : 위 어디에도 안 걸림(7영업일 이하) → LLM 호출 없이 그냥 보유
                     (매일 전종목 LLM 판정하던 회색지대 제거 — 스윙 특성상 며칠 내
                     결판나야 정상이고, 매일 판정은 플립플롭만 유발한다)

보유일수는 영업일(주말 제외 근사, 공휴일 미반영) 기준.

실행:
  python seller.py              # 가짜 데이터로 분기 검증 (API 호출 없음, 안전)
  python seller.py run           # 실제 잔고 조회 → 매도 판정·실행 (DRY_RUN, 계산·로그만)
  python seller.py run --live    # 실제 잔고 조회 → 매도 판정·실행 (실주문)
"""

from __future__ import annotations

import json
import logging
import os
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.extend(["..", "."])
import kis_auth as ka
from domestic_stock_functions import inquire_daily_itemchartprice, order_cash

# 지표 계산은 screener_vps 의 검증된 함수를 그대로 재사용
from screener_vps import (
    calc_atr, calc_volume_surge, calc_ma, calc_rsi, calc_macd,
    fetch_supply_data, _supply_lookup_allowed, _with_retry,
    ATR_PERIOD, CANDLE_LOOKBACK, CANDLE_STORE_DAYS,
)
# 잔고 조회는 trader 의 재시도 래퍼를 재사용 (rate limit 대응 동일)
from trader import _fetch_balance, _VPS_URL_MARKER
# 보유 종목 LLM 입력 구성에 차트 흐름/패턴 포매터 재사용
from llm_analyzer import format_price_flow, detect_chart_pattern, _parse_json_response
# 손절·트레일링 계산은 여기서 재정의하지 않고 exit_logic 에서 그대로 재사용 (poller.py와 공유)
from exit_logic import compute_metrics, _is_nan

logger = logging.getLogger(__name__)

# ═══════════════════════════════════════════════════════════════════
#  매도 파라미터 상수 (여기서만 조정)
# ═══════════════════════════════════════════════════════════════════
DRY_RUN              = True     # True: 계산·로그만, False: 실제 매도 주문 (--live 플래그로만 활성화)

MAX_HOLDING_DAYS      = 7        # 보유영업일 초과 시 LLM 판단 대상 (영업일 기준)
HARD_MAX_HOLDING_DAYS = 12       # 보유영업일 하드캡 — LLM 무관 무조건 매도 (LLM 무한보유 방지)

ORDER_TYPE           = "01"     # "01": 시장가, "00": 지정가
API_DELAY            = 1.0      # API 호출 간 딜레이 (초, rate limit 대응)

# ── LLM (기간초과 판단) ───────────────────────────────────────────────
LLM_MODEL            = "claude-sonnet-5"
LLM_MAX_TOKENS       = 8192

# ── 상태/로그 경로 ───────────────────────────────────────────────────
_BASE_DIR     = Path(__file__).parent
_STATE_PATH   = _BASE_DIR / "logs" / "positions" / "holding_state.json"
_SELLS_DIR    = _BASE_DIR / "logs" / "sells"
_ORDERS_DIR   = _BASE_DIR / "logs" / "orders"

# ═══════════════════════════════════════════════════════════════════

LLM_SELL_SYSTEM_PROMPT = """\
당신은 한국 주식 단기 트레이딩의 '매도' 전문가입니다.
이미 보유 중인 종목이 기계적 손절·트레일링익절 규칙에는 걸리지 않았지만
보유기간이 7영업일을 넘겨(기간초과) 매도 여부를 재검토해야 합니다.
각 종목의 보유 손익·기술 지표·뉴스를 보고 계속 보유(hold)할지 매도(sell)할지 판단하세요.

[추측 금지]
제공된 데이터(지표·뉴스·차트)에 없는 것을 추측하지 마라. 추세 훼손(역배열 전환,
MACD 데드크로스, MA20 이탈)이나 진입 근거 소멸이 데이터로 명확히 확인될 때만
sell로 판단하라. 데이터가 애매하거나 판단 근거가 부족하면 '느낌'으로 매도하지
말고 hold로 유지하라.

판단 기준:
- 추세 훼손(역배열 전환, MACD 데드크로스, MA20 이탈)·악재 뉴스 → 매도 우위
- 추세 유지·재상승 여력·우호적 수급/재료 → 보유 우위
- 기간초과라도 추세가 살아있으면 보유 가능, 동력 소진이 데이터로 확인되면 매도

반드시 아래 JSON 배열만 출력하세요 (코드블록·설명 없이 순수 JSON):
[
  {"code": "종목코드", "action": "hold | sell", "reason": "한 문장 근거"}
]"""


# ── 안전장치 ─────────────────────────────────────────────────────────

def _assert_vps() -> None:
    """현재 환경이 모의투자(VPS)인지 확인. 실전이면 즉시 예외."""
    url = ka.getTREnv().my_url
    if _VPS_URL_MARKER not in url:
        raise RuntimeError(
            f"[안전장치] 실전 환경 감지 — 매도 주문 중단!\n"
            f"  현재 URL: {url}\n"
            f"  모의투자로 재인증 후 실행하세요: ka.auth(svr='vps')"
        )


# ── 매도 규칙 판정 (순수 함수, 보유기간 기준) ─────────────────────────

def classify(holding_days: int) -> tuple[str, str]:
    """보유기간 기준 매도 판정 (순수 함수). 손절·트레일링은 poller.py 전담 — 여기선 다루지 않음.

    action: "sell" (하드캡 확정 매도) | "llm" (LLM 판단 필요) | "hold" (LLM 미호출, 그냥 보유)

    하드캡(1번): 보유영업일 > HARD_MAX_HOLDING_DAYS 이면 LLM 무관하게 무조건 매도.
                 LLM이 계속 hold로 폴백해 종목이 무기한 보유되는 것을 막는 안전장치.
    기간초과(2번): 보유영업일 > MAX_HOLDING_DAYS 이면 LLM 판단.
    정상보유(3번): 그 외(7영업일 이하)는 LLM 호출 없이 hold — 스윙 특성상 며칠 내
                   결판나야 정상이고, 매일 전종목 LLM 판정(회색지대)은 플립플롭만
                   유발하므로 제거했다.
    """
    # 1. 기간 하드캡 (LLM 무한보유 방지 — LLM 판단을 거치지 않고 강제 정리)
    if holding_days > HARD_MAX_HOLDING_DAYS:
        return "sell", "기간하드캡"

    # 2. 기간초과 → LLM
    if holding_days > MAX_HOLDING_DAYS:
        return "llm", "기간초과"

    # 3. 정상보유 → LLM 미호출, 그냥 보유
    return "hold", "정상보유"


# ── 보유 종목 조회 ───────────────────────────────────────────────────

def get_positions() -> list[dict]:
    """KIS 잔고 API로 보유수량>0 종목 목록 반환.

    각 항목: {code, name, qty, avg_price, current_price, pnl_rate_api}
    """
    df1, _ = _fetch_balance()
    positions: list[dict] = []
    if df1.empty or "pdno" not in df1.columns:
        return positions

    for _, r in df1.iterrows():
        qty = int(pd.to_numeric(r.get("hldg_qty", 0), errors="coerce") or 0)
        if qty <= 0:
            continue
        positions.append({
            "code":          str(r.get("pdno", "")),
            "name":          str(r.get("prdt_name", "")),
            "qty":           qty,
            "avg_price":     float(pd.to_numeric(r.get("pchs_avg_pric", 0), errors="coerce") or 0),
            "current_price": float(pd.to_numeric(r.get("prpr", 0), errors="coerce") or 0),
            # 평가손익률(%) → 비율. 가격 기반 재계산과 별개로 로그·참고용 보존
            "pnl_rate_api":  float(pd.to_numeric(r.get("evlu_pfls_rt", 0), errors="coerce") or 0) / 100.0,
        })
    return positions


# ── 일봉·지표 ────────────────────────────────────────────────────────

def fetch_candles(code: str) -> pd.DataFrame:
    """종목 일봉(과거→최신 정렬) 조회. 실패 시 빈 DataFrame."""
    try:
        today    = datetime.today()
        date_end = today.strftime("%Y%m%d")
        date_st  = (today - pd.Timedelta(days=CANDLE_LOOKBACK)).strftime("%Y%m%d")
        result = _with_retry(
            inquire_daily_itemchartprice,
            "demo", "J", code, date_st, date_end, "D", "0"
        )
        _, df_c = result if result else (pd.DataFrame(), pd.DataFrame())
        if df_c is None or df_c.empty:
            return pd.DataFrame()
        return df_c.sort_values("stck_bsop_date").reset_index(drop=True)
    except Exception as e:
        logger.warning("일봉 조회 오류 (%s): %s", code, e)
        return pd.DataFrame()


def compute_indicators(df_c: pd.DataFrame) -> dict:
    """일봉으로 RSI/MACD/MA/정배열/거래량서지 계산 (LLM 입력용). 이미 받은 일봉 재사용."""
    if df_c is None or df_c.empty:
        return {}
    close = pd.to_numeric(df_c["stck_clpr"], errors="coerce")
    ma5, ma20, ma60 = calc_ma(close, 5), calc_ma(close, 20), calc_ma(close, 60)
    m, ms, mh, mc = calc_macd(close)
    ma_aligned = (
        pd.notna(ma5) and pd.notna(ma20) and pd.notna(ma60)
        and ma5 > ma20 > ma60
    )
    # 최근 CANDLE_STORE_DAYS 영업일 일봉 (과거→최신) — 차트 흐름/패턴 포매터용
    fields = ["stck_bsop_date", "stck_clpr", "stck_hgpr", "stck_lwpr", "acml_vol", "prdy_ctrt"]
    tail = df_c.tail(CANDLE_STORE_DAYS).copy()
    for f in ["stck_clpr", "stck_hgpr", "stck_lwpr", "acml_vol", "prdy_ctrt"]:
        if f in tail.columns:
            tail[f] = pd.to_numeric(tail[f], errors="coerce")
    avail = [f for f in fields if f in tail.columns]
    return {
        "rsi14": calc_rsi(close), "volume_surge": calc_volume_surge(df_c),
        "ma5": ma5, "ma20": ma20, "ma60": ma60, "ma_aligned": ma_aligned,
        "macd": m, "macd_signal": ms, "macd_hist": mh, "macd_cross": mc,
        "candles": tail[avail].to_dict("records"),
    }


# ── 보유 상태 추적 (holding_state.json) ──────────────────────────────

def load_holding_state() -> dict:
    """logs/positions/holding_state.json 로드 (없으면 {})."""
    if not _STATE_PATH.exists():
        return {}
    try:
        with _STATE_PATH.open(encoding="utf-8") as f:
            return json.load(f)
    except (json.JSONDecodeError, OSError) as e:
        logger.warning("상태파일 로드 실패: %s — 빈 상태로 시작", e)
        return {}


def save_holding_state(state: dict) -> None:
    """holding_state.json 저장 (원자적 쓰기).

    같은 디렉터리에 임시파일로 먼저 쓰고 os.replace()로 교체한다(POSIX atomic
    rename). seller/poller/trader가 각자 다른 시점에 이 파일을 쓰므로, 두 프로세스가
    겹쳐 저장해도 파일이 반쯤 쓰인 상태(찢김)로 남지 않고 최악이라도
    last-write-wins(온전한 한 버전이 이김)가 된다. 파일락은 쓰지 않는다 — API 호출을
    가로지르는 락은 poller의 종일 감시(09:00 갭 구간 포함)를 블로킹할 수 있어서다.
    """
    _STATE_PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = _STATE_PATH.with_suffix(".json.tmp")
    with tmp_path.open("w", encoding="utf-8") as f:
        json.dump(state, f, ensure_ascii=False, indent=2)
    os.replace(tmp_path, _STATE_PATH)


def _lookup_buy_date(code: str) -> str | None:
    """주문 로그(logs/orders/*.jsonl)에서 해당 종목의 가장 최근 매수일 탐색."""
    if not _ORDERS_DIR.exists():
        return None
    best: str | None = None
    for path in _ORDERS_DIR.glob("*.jsonl"):
        try:
            with path.open(encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    rec = json.loads(line)
                    if str(rec.get("code", "")) != code:
                        continue
                    if int(rec.get("시도수량", 0) or 0) <= 0:
                        continue
                    d = rec.get("date")
                    if d and (best is None or d > best):
                        best = d
        except (json.JSONDecodeError, OSError):
            continue
    return best


def update_holding_state(state: dict, positions: list[dict],
                         atr_by_code: dict, today_str: str,
                         candles_by_code: dict | None = None,
                         prune: bool = True) -> dict:
    """보유 종목별 최고가·매수일·매수가·매수시ATR 갱신.

    - 신규 종목: 매수일(주문로그→없으면 오늘), 매수가=현재평단, 매수시ATR=현재ATR(근사),
                최고가=max(평단, 현재가, 매수일 다음날이후 일봉고가) 로 초기화.
    - 기존 종목: max(기존최고가, 현재가, 매수일 다음날이후 일봉고가) 로 최고가 갱신.
    - 매수일 당일 일봉 고가는 반영하지 않음 — 매수 전 시간대(아침 급등 등)의 고점까지
      "보유 중 최고가"로 잡히면 눌림목 매수 직후 트레일링이 오발동하기 때문.

    Args:
        prune: True(기본)면 positions에 없는 종목을 상태에서 제거한다(스테일 엔트리
            청소 — judge_sells()가 하루 1회 도는 권위 있는 정리 패스이므로 여기선 유지).
            False면 기존 엔트리를 전부 보존하고 positions에 있는 종목만 갱신·신규등록한다
            (positions에 없는 code는 건드리지 않음). poller.py는 자신의 positions
            스냅샷이 매수 직후 다른 프로세스(morning_execute)가 막 기록한 엔트리보다
            뒤처질 수 있으므로 False를 넘겨 그 엔트리를 지우지 않는다. 매도 성공 시
            state.pop(code)로 빼는 별도 로직은 이와 무관하게 그대로 동작한다.
    """
    def _daily_high_since(code: str, buy_date: str) -> float:
        """매수일(YYYY-MM-DD) 다음날부터의 일봉 stck_hgpr 최대값. 데이터 없으면 0.0.

        매수일 당일 캔들은 제외한다 (매수 전 시간대 고점 오염 방지 — 당일 고점은
        high_price 갱신 시 별도로 max(buy_price, current_price)만 반영).
        """
        df_c = (candles_by_code or {}).get(code)
        if df_c is None or df_c.empty:
            return 0.0
        if "stck_hgpr" not in df_c.columns or "stck_bsop_date" not in df_c.columns:
            return 0.0
        buy_date_compact = buy_date.replace("-", "")   # YYYYMMDD 형식으로 변환
        mask  = df_c["stck_bsop_date"] > buy_date_compact
        highs = pd.to_numeric(df_c.loc[mask, "stck_hgpr"], errors="coerce").dropna()
        return float(highs.max()) if not highs.empty else 0.0

    if prune:
        held_codes = {p["code"] for p in positions}
        new_state = {c: v for c, v in state.items() if c in held_codes}
    else:
        new_state = dict(state)

    for p in positions:
        code = p["code"]
        cur  = p["current_price"]
        if code not in new_state:
            buy_date   = _lookup_buy_date(code) or today_str
            daily_high = _daily_high_since(code, buy_date)
            new_state[code] = {
                "high_price": max(p["avg_price"], cur, daily_high),
                "buy_date":   buy_date,
                "buy_price":  p["avg_price"],
                "buy_atr":    atr_by_code.get(code, float("nan")),
            }
            logger.info("  신규 상태등록: %s 매수일=%s 매수가=%.0f",
                        code, buy_date, p["avg_price"])
        else:
            buy_date   = new_state[code].get("buy_date", today_str)
            daily_high = _daily_high_since(code, buy_date)
            prev_high  = float(new_state[code].get("high_price", 0) or 0)
            new_high   = max(prev_high, cur, daily_high)
            if new_high > prev_high:
                new_state[code]["high_price"] = new_high
            # 매수시ATR 미기록분 보정
            if not new_state[code].get("buy_atr") or new_state[code]["buy_atr"] != new_state[code]["buy_atr"]:
                new_state[code]["buy_atr"] = atr_by_code.get(code, new_state[code].get("buy_atr"))
    return new_state


def _holding_days(buy_date: str, today: datetime) -> int:
    """매수일(YYYY-MM-DD)부터 오늘까지 경과 영업일수 (주말 제외 근사, 공휴일 미반영)."""
    try:
        bd = datetime.strptime(buy_date, "%Y-%m-%d").date()
        return max(0, int(np.busday_count(bd, today.date())))
    except (ValueError, TypeError):
        return 0


# ── LLM 판단 (기간초과 & 회색지대) ───────────────────────────────────

def _build_llm_block(item: dict) -> str:
    """LLM 입력용 보유 종목 1블록 텍스트 (보유정보 + 지표 + 차트 + 뉴스)."""
    p     = item["position"]
    ind   = item.get("indicators", {}) or {}
    news  = item.get("news", []) or []
    m     = item["metrics"]

    cross = {"golden": "골든크로스", "dead": "데드크로스"}.get(ind.get("macd_cross"), "없음")
    candles = ind.get("candles", [])

    block = (
        f"[{p['name']} ({p['code']})]  사유: {item['reason']}\n"
        f"  매입가: {p['avg_price']:,.0f}원  현재가: {p['current_price']:,.0f}원  "
        f"손익률: {m['pnl_rate']*100:+.2f}%\n"
        f"  보유일수: {item['holding_days']}일  "
        f"보유중 최고수익률: {m['max_profit_rate']*100:+.2f}% (고점 {m['high_price']:,.0f}원)\n"
        "\n[기술 지표]\n"
        f"  RSI14: {ind.get('rsi14', float('nan')):.1f}  "
        f"거래량서지: {ind.get('volume_surge', float('nan')):.2f}\n"
        f"  MA5={ind.get('ma5', 0):,.0f} MA20={ind.get('ma20', 0):,.0f} "
        f"MA60={ind.get('ma60', 0):,.0f}  정배열={'예' if ind.get('ma_aligned') else '아니오'}\n"
        f"  MACD={ind.get('macd', 0):.2f} 시그널={ind.get('macd_signal', 0):.2f} "
        f"히스토={ind.get('macd_hist', 0):.2f} 크로스={cross}\n"
        f"  수급(5일): {item.get('supply_text', '데이터 없음')}\n"
        f"\n[차트 흐름]\n{format_price_flow(candles)}\n"
        f"\n[차트 패턴]\n{detect_chart_pattern(candles)}\n"
    )
    if news:
        block += f"\n[최근 뉴스 ({len(news)}건)]"
        for n in news[:5]:
            block += f"\n  · [{n.get('date', '')[:10]}] {n.get('title', '')} ({n.get('source', '')})"
    else:
        block += "\n[최근 뉴스] 수집된 뉴스 없음"
    return block


def llm_sell_judgment(items: list[dict]) -> dict:
    """기간초과·회색지대 종목을 LLM에 묶어 전달, {code: {action, reason}} 반환.

    API 키 없거나 오류면 안전하게 전부 hold 처리 (실수 매도 방지).
    """
    import os
    if not items:
        return {}
    if not os.environ.get("ANTHROPIC_API_KEY"):
        logger.warning("ANTHROPIC_API_KEY 미설정 — LLM 판단 생략, 전부 보유(hold) 처리")
        return {it["position"]["code"]: {"action": "hold", "reason": "LLM 미수행"} for it in items}

    import anthropic
    sep = "─" * 60
    user_content = (
        "다음 보유 종목들의 매도/보유 여부를 판단해주세요:\n\n"
        + f"\n{sep}\n".join(_build_llm_block(it) for it in items) + "\n"
    )
    logger.info("LLM 매도 판단 시작 (%d종목, 모델: %s)", len(items), LLM_MODEL)

    try:
        client = anthropic.Anthropic()
        with client.messages.stream(
            model=LLM_MODEL, max_tokens=LLM_MAX_TOKENS,
            thinking={"type": "adaptive"},
            system=LLM_SELL_SYSTEM_PROMPT,
            messages=[{"role": "user", "content": user_content}],
        ) as stream:
            final = stream.get_final_message()
        raw = next((b.text for b in final.content if b.type == "text"), "")
        results = _parse_json_response(raw)
        out = {}
        for r in results:
            out[str(r.get("code", ""))] = {
                "action": str(r.get("action", "hold")).lower(),
                "reason": r.get("reason", ""),
            }
        return out
    except Exception as e:  # API/파싱 오류 → 안전하게 보유
        logger.error("LLM 매도 판단 실패: %s — 전부 보유 처리", e)
        return {it["position"]["code"]: {"action": "hold", "reason": f"LLM 오류: {e}"} for it in items}


# ── 매도 주문 & 로그 ─────────────────────────────────────────────────

def _save_sell_log(record: dict) -> None:
    """logs/sells/{YYYY-MM-DD}.jsonl 에 매도 내역 append."""
    _SELLS_DIR.mkdir(parents=True, exist_ok=True)
    with (_SELLS_DIR / f"{record['date']}.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def execute_sell(position: dict, metrics: dict, reason: str,
                 ts_iso: str, date_str: str) -> dict:
    """단일 종목 전량 매도 (DRY_RUN이면 계산·로그만). 주문 전 의도 로그 출력."""
    trenv = ka.getTREnv()
    code, name = position["code"], position["name"]
    qty   = position["qty"]
    price = position["current_price"]

    mode_tag   = "[DRY-RUN]" if DRY_RUN else "[LIVE]"
    trail_exit = metrics["trail_exit_price"]
    act_abs    = metrics.get("activate_abs", float("nan"))
    exit_str   = ("미발동" if not metrics["trailing_active"] else
                  ("NaN" if _is_nan(trail_exit) else f"{trail_exit:.0f}원"))
    logger.info(
        "%s 매도 예정 | %s(%s) | %d주 전량 | %s %.0f원 | 사유: %s | "
        "손익률 %.2f%% (ATR손절 %.1f%% / 발동 %s / 익절선 %s)",
        mode_tag, name, code, qty,
        "시장가" if ORDER_TYPE == "01" else "지정가", price, reason,
        metrics["pnl_rate"] * 100, metrics["stop_pct"] * 100,
        "ATR없음" if _is_nan(act_abs) else f"{act_abs:,.0f}원",
        exit_str,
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
                ord_unpr="0" if ORDER_TYPE == "01" else str(int(price)),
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
        "매도가":        price,
        "매입가":        position["avg_price"],
        "손익률":        round(metrics["pnl_rate"], 6),
        "buy_atr":          None if _is_nan(metrics["buy_atr"]) else round(metrics["buy_atr"], 4),
        "buy_atr_pct":      None if _is_nan(metrics["buy_atr_pct"]) else round(metrics["buy_atr_pct"], 6),
        "stop_pct":         round(metrics["stop_pct"], 6),
        "stop_price":       round(metrics["stop_price"], 2),
        "trailing_active":  metrics["trailing_active"],
        "trail_exit_price": None if _is_nan(metrics["trail_exit_price"]) else round(metrics["trail_exit_price"], 2),
        "사유":          reason,
        "주문결과":      result_status,
        "KIS응답메시지":  result_msg,
        "dry_run":      DRY_RUN,
    }
    _save_sell_log(record)
    return record


# ── 메인 흐름 ────────────────────────────────────────────────────────

def judge_sells() -> list[tuple[dict, dict, str]]:
    """보유 종목의 매도 판단만 수행 (기간하드캡·기간초과 LLM). 실제 주문은 내지 않는다.

    evening_batch.py가 이 함수만 불러 pending_orders.json의 sell 목록을 만든다.
    run_seller()는 이 함수의 결과를 받아 execute_sell()로 실제 실행까지 이어간다.
    손절·트레일링은 여기서 다루지 않는다 (poller.py 전담).

    Returns:
        (position, metrics, reason) 튜플 리스트 — 매도 확정된 종목들.
    """
    _assert_vps()
    now      = datetime.now()
    date_str = now.strftime("%Y-%m-%d")

    # 1. 보유 종목 조회
    positions = get_positions()
    if not positions:
        logger.info("보유 종목 없음 — 종료")
        return []
    logger.info("보유 종목: %d개 %s", len(positions), [p["code"] for p in positions])

    # 2. 종목별 일봉·ATR (ATR은 손절폭 계산에 필수 → 전 종목 1회 조회)
    state    = load_holding_state()
    candles_by_code: dict = {}
    atr_by_code: dict = {}
    for p in positions:
        df_c = fetch_candles(p["code"])
        candles_by_code[p["code"]] = df_c
        atr_by_code[p["code"]] = (
            calc_atr(df_c) if not df_c.empty and len(df_c) >= ATR_PERIOD + 1 else float("nan")
        )
        time.sleep(API_DELAY)

    # 3. 상태 갱신 (최고가/매수일/매수가/매수시ATR) — 일봉 고가 반영
    #    손절·트레일링은 poller.py가 장중 실시간으로 담당하므로 여기선 갱신만 하고
    #    판정에는 쓰지 않는다 (high_price/buy_atr는 poller.py와 상태 공유 목적).
    state = update_holding_state(state, positions, atr_by_code, date_str, candles_by_code)

    # 4. 규칙 판정 (기간하드캡·기간초과만 — 손절·트레일링은 poller.py 전담)
    confirmed_sells: list[tuple[dict, dict, str]] = []   # (position, metrics, reason)
    llm_items: list[dict] = []                            # 기간초과만

    for p in positions:
        code = p["code"]
        st   = state.get(code, {})
        high = float(st.get("high_price", p["current_price"]) or p["current_price"])
        hdays = _holding_days(st.get("buy_date", date_str), now)

        # buy_atr: 매수 시점 고정값 (holding_state에서 로드). 매일 재계산 아님.
        _raw_atr = st.get("buy_atr")
        buy_atr  = float(_raw_atr) if _raw_atr is not None else float("nan")

        # metrics는 판정에 쓰지 않고 LLM 프롬프트·로그의 손익 컨텍스트로만 사용
        metrics = compute_metrics(p["avg_price"], p["current_price"], high, buy_atr)
        action, reason = classify(hdays)

        logger.info(
            "  %s %s | 손익 %.2f%% | 보유 %d일 → %s(%s)",
            code, p["name"], metrics["pnl_rate"] * 100, hdays, action, reason,
        )

        if action == "sell":
            confirmed_sells.append((p, metrics, reason))
        elif action == "llm":  # 기간초과만 일봉(보유분 재사용)+뉴스 추가 수집
            llm_items.append({
                "position": p, "metrics": metrics,
                "reason": reason, "holding_days": hdays,
                "_candles": candles_by_code.get(code),
            })
        # action == "hold": 정상보유(7영업일 이하) — LLM 미호출, 아무것도 안 함

    # 5. LLM 판단 대상만 지표·뉴스·수급 수집 (불필요한 호출 방지)
    if llm_items:
        from news_collector import get_stock_news
        supply_allowed = _supply_lookup_allowed(now)
        date_end = now.strftime("%Y%m%d")
        for it in llm_items:
            code = it["position"]["code"]
            it["indicators"] = compute_indicators(it.pop("_candles"))
            it["news"] = get_stock_news(code, max_items=5, days=3)
            if supply_allowed:
                frgn, inst, ok = fetch_supply_data(code, date_end)
                it["supply_text"] = (
                    f"외국인 {frgn:,.0f}주 / 기관 {inst:,.0f}주" if ok else "데이터 없음"
                )
                time.sleep(API_DELAY)
            else:
                it["supply_text"] = "데이터 없음 (장중 미제공)"

        judgments = llm_sell_judgment(llm_items)
        for it in llm_items:
            code = it["position"]["code"]
            j = judgments.get(code, {"action": "hold", "reason": "판단 없음"})
            if j.get("action") == "sell":
                reason = f"{it['reason']}-LLM({j.get('reason', '')[:40]})"
                confirmed_sells.append((it["position"], it["metrics"], reason))
                logger.info("  LLM 매도 결정: %s %s — %s", code, it["position"]["name"], reason)
            else:
                logger.info("  LLM 보유 유지: %s %s — %s",
                            code, it["position"]["name"], j.get("reason", ""))

    # 6. 상태 저장 (이번 실행 관측 반영 — 판단 여부와 무관하게 항상 저장)
    save_holding_state(state)
    return confirmed_sells


def run_seller() -> list[dict]:
    """보유 종목 매도 판단(judge_sells) → (DRY_RUN 아니면) 매도 실행."""
    now      = datetime.now()
    date_str = now.strftime("%Y-%m-%d")
    ts_iso   = now.isoformat(timespec="seconds")
    mode_tag = "[DRY-RUN]" if DRY_RUN else "[LIVE]"
    logger.info("%s 셀러 시작 | %s", mode_tag, ts_iso)

    confirmed_sells = judge_sells()

    executed: list[dict] = []
    if not confirmed_sells:
        logger.info("%s 매도 대상 없음 — 종료", mode_tag)
    for p, metrics, reason in confirmed_sells:
        executed.append(execute_sell(p, metrics, reason, ts_iso, date_str))

    logger.info("%s 셀러 완료 | 매도 %d건 (DRY_RUN=%s)", mode_tag, len(executed), DRY_RUN)
    return executed


# ── 분기 검증 테스트 (가짜 데이터, API 호출 없음) ────────────────────

def _run_tests() -> None:
    """보유기간 규칙별 분기를 가짜 데이터로 검증. 실제 API/주문 없음.
    손절·트레일링 계산 자체는 더 이상 seller.py 소관이 아님 — `python exit_logic.py`
    로 검증한다 (poller.py도 그 계산을 그대로 재사용)."""
    print(f"\n{'='*72}\n  seller.py 분기 검증 (가짜 데이터, API 미사용)\n{'='*72}")
    print(f"  상수: 기간초과={MAX_HOLDING_DAYS}영업일  하드캡={HARD_MAX_HOLDING_DAYS}영업일\n")

    def show(label: str, hdays: int, expect: str) -> None:
        action, reason = classify(hdays)
        ok = "✅" if reason == expect or action == expect else "❌"
        print(f"[{label}] {ok} 판정: {action} / {reason}  (기대: {expect}, 보유={hdays}영업일)")

    # A. 정상보유 (7영업일 이하) → hold, LLM 미호출
    show("A 정상보유(3영업일)", 3, "정상보유")
    show("A' 정상보유 경계(7영업일)", MAX_HOLDING_DAYS, "정상보유")
    action_a, _ = classify(3)
    print(f"     ⮕ 핵심검증: action=='hold' (LLM 미경유)? {'✅' if action_a == 'hold' else '❌'}\n")

    # B. 기간초과 (8영업일) → llm
    show("B 기간초과(8영업일)", MAX_HOLDING_DAYS + 1, "기간초과")
    action_b, _ = classify(MAX_HOLDING_DAYS + 1)
    print(f"     ⮕ 핵심검증: action=='llm'? {'✅' if action_b == 'llm' else '❌'}\n")

    # C. 기간초과 경계 (하드캡 정확히 12영업일) → 아직 llm (하드캡은 '>' 조건)
    show("C 기간초과 경계(하드캡 직전, 12영업일)", HARD_MAX_HOLDING_DAYS, "기간초과")

    # D. 기간 하드캡 (13영업일) → sell, LLM 무관
    show("D 기간하드캡(13영업일)", HARD_MAX_HOLDING_DAYS + 1, "기간하드캡")
    action_d, reason_d = classify(HARD_MAX_HOLDING_DAYS + 1)
    hardcap_ok = (action_d == "sell" and reason_d == "기간하드캡")
    print(f"     ⮕ 핵심검증: action=='sell' and reason=='기간하드캡' (LLM 미경유)? "
          f"{'✅' if hardcap_ok else '❌'}\n")

    # ── 영업일 계산 테스트 (_holding_days, 주말 제외 근사) ────────────
    print("─"*60)
    print("  영업일 계산 (_holding_days)")
    from datetime import date, timedelta
    _ref_buy    = date(2026, 6, 1)                    # 월요일
    _ref_today  = _ref_buy + timedelta(days=10)        # 캘린더 10일 후
    _biz_days   = _holding_days(_ref_buy.strftime("%Y-%m-%d"),
                                 datetime.combine(_ref_today, datetime.min.time()))
    _expect_biz = int(np.busday_count(_ref_buy, _ref_today))
    biz_ok = _biz_days == _expect_biz
    print(f"  매수일={_ref_buy}  오늘={_ref_today}(캘린더 10일 후)  "
          f"→ 영업일 {_biz_days}일  {'✅' if biz_ok else '❌'}  "
          f"(np.busday_count 직접계산 대비 일치? 기대 {_expect_biz}일)\n")

    # ── compute_metrics 공유 확인 (exit_logic에서 import, 중복정의 없음) ──
    print("─"*60)
    print("  compute_metrics 공유 확인 (exit_logic.py에서 import — poller.py와 동일 함수)")
    import exit_logic
    same_func = compute_metrics is exit_logic.compute_metrics
    print(f"  {'✅' if same_func else '❌'} seller.compute_metrics is exit_logic.compute_metrics "
          f"(중복 정의 아님)\n")

    # ── 포지션 사이징 테스트 (trader._calc_invest_amount 로직 검증) ──
    from trader import _calc_invest_amount as _ps, RISK_PER_TRADE, STOP_ATR_MULT as _smult, STOP_CAP_PCT
    capital = 10_000_000
    print("─"*60)
    print("  포지션 사이징 (trader._calc_invest_amount)")
    for _atr_pct, _label in [(0.04, "4%"), (0.10, "10%")]:
        _stp   = min(_smult * _atr_pct, STOP_CAP_PCT)
        _invest = _ps(_atr_pct, capital)
        _loss   = _invest * _stp
        _capped = _invest >= capital * 0.149  # 15% 캡 근사
        print(f"  atr_pct={_label}: 손절폭={_stp*100:.1f}%  "
              f"투자금={_invest:,.0f}원  "
              f"손절손실={_loss:,.0f}원 ({_loss/capital*100:.2f}%)  "
              f"{'[15%캡]' if _capped else ''}")
    print()

    # ── update_holding_state prune 파라미터 (동시쓰기 clobber 방지) ──
    print("─"*60)
    print("  update_holding_state prune 파라미터 (holding_state.json 동시쓰기 보호)")
    _stale_state = {
        "005930": {"high_price": 60000, "buy_date": "2026-07-20",
                   "buy_price": 58000, "buy_atr": 1000},   # positions엔 없음(다른 프로세스가 방금 기록)
        "086790": {"high_price": 133000, "buy_date": "2026-07-21",
                   "buy_price": 130000, "buy_atr": 2000},  # positions에 있음 → 갱신 대상
    }
    _positions_now = [{"code": "086790", "name": "하나금융지주", "qty": 10,
                        "avg_price": 130000, "current_price": 134000}]

    _res_prune_false = update_holding_state(
        dict(_stale_state), _positions_now, {"086790": 2000}, "2026-07-21",
        candles_by_code={}, prune=False,
    )
    ok_keep = "005930" in _res_prune_false
    print(f"  {'✅' if ok_keep else '❌'} prune=False: positions에 없는 종목(005930) 엔트리 보존됨 "
          f"(다른 프로세스가 방금 기록한 신규매수를 clobber하지 않음)")

    _res_prune_true = update_holding_state(
        dict(_stale_state), _positions_now, {"086790": 2000}, "2026-07-21",
        candles_by_code={}, prune=True,
    )
    ok_prune = "005930" not in _res_prune_true
    print(f"  {'✅' if ok_prune else '❌'} prune=True(기본): positions에 없는 종목(005930) "
          f"제거됨 (judge_sells()의 권위 있는 정리 패스)\n")

    # ── save_holding_state 원자적 쓰기 (임시파일 잔존 없음) ──
    print("─"*60)
    print("  save_holding_state 원자적 쓰기 (os.replace, 임시파일 잔존 확인)")
    import inspect as _inspect
    _src = _inspect.getsource(save_holding_state)
    uses_replace = "os.replace(" in _src
    print(f"  {'✅' if uses_replace else '❌'} os.replace() 기반 원자적 쓰기 사용")

    _tmp_test_path = _STATE_PATH.with_suffix(".json.tmp")
    _orig_state_path = _STATE_PATH
    import tempfile
    with tempfile.TemporaryDirectory() as _td:
        globals()["_STATE_PATH"] = Path(_td) / "holding_state.json"
        save_holding_state({"005930": {"high_price": 60000}})
        _no_leftover_tmp = not globals()["_STATE_PATH"].with_suffix(".json.tmp").exists()
        _final_ok = globals()["_STATE_PATH"].exists()
    globals()["_STATE_PATH"] = _orig_state_path
    print(f"  {'✅' if _final_ok and _no_leftover_tmp else '❌'} 저장 후 최종 파일 존재={_final_ok}, "
          f"임시파일(.json.tmp) 잔존={not _no_leftover_tmp}\n")

    print("="*72)


# ── 직접 실행 ────────────────────────────────────────────────────────
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s - %(message)s")

    if len(sys.argv) > 1 and sys.argv[1] == "run":
        # 실제 잔고 조회 → 매도 판정·실행
        if "--live" in sys.argv:
            DRY_RUN = False
            logger.info("--live 플래그 감지 → 실제 주문 모드")

        from dotenv import load_dotenv
        load_dotenv(_BASE_DIR / ".env")
        logger.info("모의투자(VPS) 인증 중...")
        ka.auth(svr="vps")
        logger.info("인증 완료: %s", ka.getTREnv().my_url)

        _orders = run_seller()
        print(f"\n{'='*60}\n매도 내역 ({len(_orders)}건)  DRY_RUN={DRY_RUN}\n{'='*60}")
        for o in _orders:
            print(f"  {o['주문결과']:6s}  {o['name']}({o['code']})  {o['수량']}주 × "
                  f"{o['매도가']:,.0f}원  손익 {o['손익률']*100:+.2f}%  사유: {o['사유']}")
    else:
        # 기본: 분기 검증 (안전, API 호출 없음)
        _run_tests()
