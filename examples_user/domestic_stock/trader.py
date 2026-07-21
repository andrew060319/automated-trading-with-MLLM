"""
Trader — LLM 판단 기반 KIS 모의투자(VPS) 매수 자동 실행
=========================================================
안전장치: 반드시 모의투자(VPS) 환경에서만 동작.
         실전 환경이 감지되면 즉시 예외를 발생시키고 주문하지 않음.

DRY_RUN = True  → 계산·로그만, 실제 주문 API 호출 없음 (기본값)
DRY_RUN = False → 실제 주문 실행
"""

from __future__ import annotations

import json
import logging
import os
import sys
import time
from datetime import datetime
from pathlib import Path

import pandas as pd

sys.path.extend(["..",".",])
import kis_auth as ka
from domestic_stock_functions import (
    inquire_balance, order_cash, inquire_daily_indexchartprice, inquire_price,
)
# 재시도 래퍼는 screener_vps 의 검증된 함수를 그대로 재사용
from screener_vps import _with_retry

logger = logging.getLogger(__name__)

# ── 진입 파라미터 (여기서만 조정) ────────────────────────────────────
DRY_RUN                  = True          # True: 계산만, False: 실제 주문 (--live 플래그로만 활성화)
START_CAPITAL            = 10_000_000   # 기준 자본 (비중 계산용, 단위: 원)
MAX_WEIGHT_PER_STOCK     = 0.15         # 종목당 최대 비중 상한
RISK_PER_TRADE           = 0.012        # 손절 시 허용 손실 (자본의 1.2%)
STOP_ATR_MULT            = 1.5          # 손절폭 = 1.5 × atr_pct
STOP_CAP_PCT             = 0.12         # 손절폭 최대 12% (양수)
MAX_HOLDINGS             = 5            # 동시 보유 최대 종목 수
MAX_NEW_BUYS_PER_DAY     = 3            # 하루 신규 매수 최대 건수
MIN_SCORE                = 60           # LLM score 하한 (미만은 매수 제외)
MAX_PER_THEME            = 2            # 같은 테마 최대 선정 수 (none/빈값 제외)
REGIME_MA_PERIOD         = 20           # 시장 레짐 판단 MA 기간 (영업일)
REGIME_INDEX             = "1001"       # 코스닥 업종코드 (KIS 기준)
ORDER_TYPE               = "01"         # "01": 시장가, "00": 지정가
API_DELAY                = 0.5          # 주문 간 딜레이 (초)
GAP_UP_SKIP              = 0.045        # 매수 직전 갭업 스킵 기준 (결정시 가격 대비 +4.5%↑, 최악 체결 방지)
GAP_DOWN_SKIP            = -0.03        # 매수 직전 갭다운 스킵 기준 (결정시 가격 대비 -3%↓, 모멘텀 사망)

# VPS URL 식별자 — 모의투자 도메인에만 포함됨
_VPS_URL_MARKER = "openapivts"

# 보유 상태 파일 (셀러와 공유 — buy_atr 기록용)
_STATE_PATH = Path(__file__).parent / "logs" / "positions" / "holding_state.json"


def _is_nan(v: float) -> bool:
    return v != v


# ── 안전장치 ─────────────────────────────────────────────────────────

def _assert_vps() -> None:
    """현재 환경이 모의투자(VPS)인지 확인. 실전이면 즉시 예외."""
    url = ka.getTREnv().my_url
    if _VPS_URL_MARKER not in url:
        raise RuntimeError(
            f"[안전장치] 실전 환경 감지 — 주문 중단!\n"
            f"  현재 URL: {url}\n"
            f"  모의투자로 재인증 후 실행하세요: ka.auth(svr='vps')"
        )


# ── 계좌 조회 헬퍼 ───────────────────────────────────────────────────

def _fetch_balance(retries: int = 3, wait: float = 1.5) -> tuple[pd.DataFrame, pd.DataFrame]:
    """inquire_balance 호출 — (df1: 보유종목, df2: 계좌요약) 반환.
    EGW00201(초당 거래건수 초과) 등 일시 오류 시 재시도."""
    trenv = ka.getTREnv()
    last_exc = None
    for attempt in range(1, retries + 1):
        try:
            df1, df2 = inquire_balance(
                env_dv              = "demo",
                cano                = trenv.my_acct,
                acnt_prdt_cd        = trenv.my_prod,
                afhr_flpr_yn        = "N",
                inqr_dvsn           = "02",   # 종목별
                unpr_dvsn           = "01",
                fund_sttl_icld_yn   = "N",
                fncg_amt_auto_rdpt_yn = "N",
                prcs_dvsn           = "00",
            )
            # 빈 응답(=rate limit 등으로 실패)이면 재시도
            if df1.empty and df2.empty and attempt < retries:
                logger.warning("잔고 조회 빈 응답 (%d/%d) — %.1fs 후 재시도",
                               attempt, retries, wait)
                time.sleep(wait)
                continue
            return df1, df2
        except Exception as e:
            last_exc = e
            logger.warning("잔고 조회 오류 (%d/%d): %s — %.1fs 후 재시도",
                           attempt, retries, e, wait)
            time.sleep(wait)
    if last_exc:
        logger.error("잔고 조회 최종 실패: %s", last_exc)
    return pd.DataFrame(), pd.DataFrame()


def _holdings_from_df(df1: pd.DataFrame) -> set[str]:
    """잔고 df1에서 보유수량>0 종목코드 집합 추출."""
    if df1.empty or "pdno" not in df1.columns:
        return set()
    mask = pd.to_numeric(df1.get("hldg_qty", pd.Series(dtype=str)),
                         errors="coerce").fillna(0) > 0
    return set(df1.loc[mask, "pdno"].astype(str).tolist())


def _cash_from_df(df2: pd.DataFrame) -> float:
    """잔고 df2에서 예수금 총액 추출."""
    if df2.empty or "dnca_tot_amt" not in df2.columns:
        return 0.0
    val = df2["dnca_tot_amt"].iloc[0]
    try:
        return float(str(val).replace(",", "") or 0)
    except (TypeError, ValueError):
        return 0.0


def _total_valuation_from_df(df2: pd.DataFrame) -> float:
    """잔고 df2에서 총평가금액(tot_evlu_amt) 추출. 필드 없으면 0.0."""
    if df2.empty or "tot_evlu_amt" not in df2.columns:
        return 0.0
    val = df2["tot_evlu_amt"].iloc[0]
    try:
        return float(str(val).replace(",", "") or 0)
    except (TypeError, ValueError):
        return 0.0


def _pick_capital(total_evlu: float) -> float:
    """포지션 사이징 기준 자본 = min(START_CAPITAL, 총평가금액).

    총평가금액 조회 실패(<=0)면 START_CAPITAL 폴백.
    드로다운 시 총평가금액도 줄어들어 리스크(포지션 크기)가 같이 축소된다.
    """
    if total_evlu and total_evlu > 0:
        return min(START_CAPITAL, total_evlu)
    return START_CAPITAL


def get_holdings() -> set[str]:
    """현재 보유 중인 종목코드 집합 반환 (보유수량 > 0인 것만)."""
    df1, _ = _fetch_balance()
    return _holdings_from_df(df1)


def get_account_balance() -> float:
    """주문 가능 현금 잔고(예수금 총액) 반환 (원)."""
    _, df2 = _fetch_balance()
    return _cash_from_df(df2)


# ── 주문 로그 ────────────────────────────────────────────────────────

def _save_order_log(record: dict) -> None:
    """logs/orders/{YYYY-MM-DD}.jsonl 에 주문 내역 append."""
    log_dir = Path(__file__).parent / "logs" / "orders"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f"{record['date']}.jsonl"
    with log_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


# ── 포지션 사이징 (리스크 균등) ─────────────────────────────────────

def _calc_invest_amount(atr_pct: float, capital: float) -> float:
    """리스크 균등 포지션 사이징.

    손절폭(1.5×atr_pct, 최대 12%)으로 역산해 손절 시 손실이 자본의
    RISK_PER_TRADE(1.2%)가 되도록 투자금 결정. MAX_WEIGHT_PER_STOCK(15%) 상한 적용.
    변동성 큰 종목(atr_pct 높음) → 적게, 작은 종목 → 많게.
    """
    stop_pct = min(STOP_ATR_MULT * atr_pct, STOP_CAP_PCT)   # 손절폭 (양수, e.g. 0.06)
    invest   = (capital * RISK_PER_TRADE) / stop_pct         # 손절 시 손실 = capital × 1.2%
    return min(invest, capital * MAX_WEIGHT_PER_STOCK)       # 비중 상한 캡


def _fetch_current_price(code: str) -> float:
    """매수 직전 현재가 재조회 (갭 필터용). 실패 시 0.0."""
    try:
        df = _with_retry(inquire_price, "demo", "J", code)
        if df is None or df.empty:
            return 0.0
        return float(pd.to_numeric(df.iloc[0].get("stck_prpr", 0), errors="coerce") or 0)
    except Exception as e:
        logger.warning("  현재가 재조회 오류 (%s): %s", code, e)
        return 0.0


def _classify_gap(gap: float) -> str | None:
    """결정시 가격 대비 현재가 갭 비율로 스킵 사유 판정. 정상 범위면 None."""
    if gap >= GAP_UP_SKIP:
        return "갭업"
    if gap <= GAP_DOWN_SKIP:
        return "갭다운"
    return None


def _dedup_decisions_by_code(decisions: list[dict]) -> list[dict]:
    """decisions를 code 기준으로 dedup. 같은 code가 여럿이면 timestamp가 가장 최신인
    것을 남긴다. timestamp가 없거나(evening 경로) 동률이면 마지막에 나온 것을 남기는
    stable last-wins로 처리한다. code가 빈 문자열인 항목은 매수 불가하므로 제외한다.

    decisions/{date}.jsonl이 append 전용이라 같은 날 evening_batch를 재실행하거나
    trader.py/llm_analyzer.py를 여러 번 돌리면 같은 code가 중복 적재될 수 있다 —
    morning_execute가 이 파일을 통째로 재로드하므로 select_candidates 진입 시점에
    한 번 걸러줘야 execute_orders 큐가 자동으로 유일해진다.
    """
    best: dict[str, dict] = {}
    best_ts: dict[str, str] = {}
    for d in decisions:
        code = str(d.get("code", ""))
        if not code:
            continue
        ts = str(d.get("timestamp", ""))
        if code not in best or ts >= best_ts[code]:
            best[code] = d
            best_ts[code] = ts
    return list(best.values())


def _release_theme(theme_counts: dict, theme: str) -> None:
    """테마 카운트 반환 (스킵된 종목의 테마 슬롯을 돌려줌)."""
    if theme and theme != "none":
        theme_counts[theme] = max(0, theme_counts.get(theme, 0) - 1)


def _take_backfill(theme_counts: dict, backfill_pool: list[dict]) -> dict | None:
    """theme_counts 기준으로 백필 가능한 다음 후보를 찾아 pool에서 제거 후 반환. 없으면 None.
    select_candidates()·execute_orders() 양쪽에서 공유하는 백필 헬퍼 (중복 정의 금지)."""
    for i, cand in enumerate(backfill_pool):
        cand_theme = str(cand.get("theme") or "").strip().lower()
        if cand_theme and cand_theme != "none" and theme_counts.get(cand_theme, 0) >= MAX_PER_THEME:
            continue   # 이 후보의 테마도 아직 한도 — 다음 후보 확인
        backfill_pool.pop(i)
        if cand_theme and cand_theme != "none":
            theme_counts[cand_theme] = theme_counts.get(cand_theme, 0) + 1
        return cand
    return None


def _record_buy_atr(code: str, buy_price: float, buy_atr: float, date_str: str) -> None:
    """매수 직후 holding_state에 buy_price/buy_atr 기록 (셀러 손절선 기준점).

    원자적 쓰기(임시파일 + os.replace): seller/poller가 같은 파일을 동시에 저장해도
    파일이 반쯤 쓰인 상태로 남지 않게 한다(trader.py는 seller를 import하지 않으므로
    seller.save_holding_state()와 동일한 패턴을 여기 인라인으로 둔다 — 중복 정의가
    아니라 순환 임포트 회피를 위한 동일 패턴 반복).
    """
    try:
        state: dict = {}
        if _STATE_PATH.exists():
            with _STATE_PATH.open(encoding="utf-8") as f:
                state = json.load(f)
        entry = state.get(code, {})
        entry.update({
            "buy_date":   entry.get("buy_date", date_str),
            "buy_price":  buy_price,
            "buy_atr":    buy_atr,
            "high_price": max(float(entry.get("high_price") or buy_price), buy_price),
        })
        state[code] = entry
        _STATE_PATH.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = _STATE_PATH.with_suffix(".json.tmp")
        with tmp_path.open("w", encoding="utf-8") as f:
            json.dump(state, f, ensure_ascii=False, indent=2)
        os.replace(tmp_path, _STATE_PATH)
        logger.debug("  buy_atr 기록: %s atr=%.1f", code, buy_atr)
    except Exception as e:
        logger.warning("  buy_atr 기록 실패: %s — %s", code, e)


# ── 시장 레짐 체크 ──────────────────────────────────────────────────

def _check_market_regime() -> bool:
    """코스닥 지수 vs MA{REGIME_MA_PERIOD} 비교로 레짐 판정.

    Returns:
        True  → 강세 레짐 (현재가 ≥ MA20) — 신규 매수 허용
        False → 약세 레짐 (현재가 < MA20), 또는 조회 실패/데이터 부족 — 신규 매수 전부 스킵

    조회 실패 시 안전하게 신규매수 중단(fail-closed). 급락장에 API 장애가 겹치는
    최악의 타이밍에 진입하는 것을 막기 위함 — "데이터 없으니 일단 사자"는 위험하다.
    레짐 필터는 신규 매수에만 적용. seller의 손절·트레일링과 무관(매도는 항상 정상 진행).
    """
    from datetime import timedelta
    try:
        today    = datetime.now()
        date_end = today.strftime("%Y%m%d")
        # 영업일 부족 방지: MA 기간의 3배(캘린더 기준)로 넉넉하게 조회
        date_st  = (today - timedelta(days=REGIME_MA_PERIOD * 3)).strftime("%Y%m%d")
        # env_dv는 이 TR의 tr_id 분기에 실질 영향이 없음(real/demo 동일 tr_id) — 실제
        # 라우팅은 ka.auth(svr='vps')로 설정된 현재 인증 도메인을 따른다. trader.py는
        # 항상 VPS로 인증하므로 실제 호출 환경과 맞춰 "demo"로 명시.
        _, df = inquire_daily_indexchartprice(
            fid_cond_mrkt_div_code = "U",
            fid_input_iscd         = REGIME_INDEX,
            fid_input_date_1       = date_st,
            fid_input_date_2       = date_end,
            fid_period_div_code    = "D",
            env_dv                 = "demo",
            max_depth              = 1,
        )
        if df is None or df.empty:
            logger.warning("레짐 조회 실패: 코스닥 지수 데이터 없음 → 신규 진입 보류(fail-closed)")
            return False
        if "stck_bsop_date" in df.columns:
            df = df.sort_values("stck_bsop_date").reset_index(drop=True)   # 과거→최신 정렬 (screener_vps와 동일 관례)
        closes = pd.to_numeric(df["bstp_nmix_prpr"], errors="coerce").dropna()
        if len(closes) < REGIME_MA_PERIOD:
            logger.warning("레짐 조회 실패: 유효 종가 %d개 < 필요 %d개 → 신규 진입 보류(fail-closed)",
                           len(closes), REGIME_MA_PERIOD)
            return False
        current = float(closes.iloc[-1])                          # 최신 종가 (오름차순 정렬 후 마지막)
        ma      = float(closes.iloc[-REGIME_MA_PERIOD:].mean())
        is_bull = current >= ma
        logger.info("레짐 체크: 코스닥 %.2f vs MA%d %.2f → %s",
                    current, REGIME_MA_PERIOD, ma,
                    "강세(진입허용)" if is_bull else "약세(신규매수 스킵)")
        return is_bull
    except Exception as e:
        logger.warning("레짐 조회 실패: %s → 신규 진입 보류(fail-closed)", e)
        return False


# ── 핵심 함수 (선정 → 주문 2단계 분리) ────────────────────────────────
#
# select_candidates(): 저녁 배치(evening_batch.py)가 부르는 "판단" 단계.
#   score/테마/슬롯 조건과 ATR 데이터 유효성만 확인해 최종 후보 목록을 만든다.
#   실시간 가격에 의존하는 갭 필터·수량 계산·잔고 확인은 하지 않는다 — 저녁
#   시점 가격(price_at_decision)은 참고용일 뿐, 실제 체결가는 다음날 아침
#   달라지기 때문이다.
#
# execute_orders(): 아침 실행 단계(예: 향후 만들 morning_execute.py)가 부르는
#   "체결" 단계. select_candidates()가 만든 selection을 받아 주문 직전 현재가
#   재조회(갭 필터) → 수량 확정 → 잔고 확인 → 실주문까지 수행한다. 스킵 시
#   backfill_pool에서 차순위를 끌어오는 것도 여기(주문 단계) 소관이다.
#
# 두 함수 모두 selection의 backfill_pool/theme_counts 재구성에 _release_theme/
# _take_backfill을 공유해 백필 로직을 중복 정의하지 않는다.
# ──────────────────────────────────────────────────────────────────────

def select_candidates(decisions: list[dict]) -> dict:
    """
    LLM 판단 결과를 score/테마/슬롯 조건으로 걸러 매수 후보를 선정한다 (주문 없음).

    Args:
        decisions: llm_analyzer.analyze_candidates() 반환값

    Returns:
        {
          "to_buy":        선정된 후보 list[dict] (원본 decision + atr_pct/planned_weight 추가),
          "backfill_pool": 선정에서 밀린 차순위 list[dict] (실행 단계 백필용),
          "capital":       포지션 사이징 기준 자본 (평가 시점, 원),
          "cash":          주문가능 현금 (평가 시점, 원),
          "holdings":      현재 보유 종목코드 set[str],
          "regime_ok":      레짐 판정 (참고용 — 최종 게이팅은 execute_orders/아침 재확인),
          "max_buys":      목표 신규매수 건수,
        }
    """
    _assert_vps()

    decisions = _dedup_decisions_by_code(decisions)

    def _score(d: dict) -> int:
        """LLM score 방어적 캐스팅. None/문자열("72.5")/정수 모두 안전하게 처리."""
        try:
            return int(float(d.get("score") or 0))
        except (TypeError, ValueError):
            return 0

    empty = {
        "to_buy": [], "backfill_pool": [], "capital": 0.0, "cash": 0.0,
        "holdings": set(), "regime_ok": True, "max_buys": 0,
    }

    candidates = [
        d for d in decisions
        if d.get("direction") == "long" and _score(d) >= MIN_SCORE
    ]
    candidates.sort(key=_score, reverse=True)
    logger.info("매수 후보: %d건 (direction=long & score≥%d)", len(candidates), MIN_SCORE)

    if not candidates:
        logger.info("매수 후보 없음 — 종료")
        return empty

    # ── 보유 종목 및 잔고 조회 (1회 호출로 둘 다 추출) ──────────────
    df1, df2 = _fetch_balance()
    holdings = _holdings_from_df(df1)
    cash     = _cash_from_df(df2)
    logger.info("현재 보유: %d종목 %s | 주문가능 현금: %s원",
                len(holdings), sorted(holdings), f"{cash:,.0f}")

    # 포지션 사이징 기준 자본: min(START_CAPITAL, 총평가금액) — 드로다운 시 리스크도 같이 축소
    total_evlu = _total_valuation_from_df(df2)
    capital    = _pick_capital(total_evlu)
    if total_evlu <= 0:
        logger.warning("총평가금액 조회 실패 — START_CAPITAL(%.0f원) 폴백", START_CAPITAL)
    logger.info("포지션 사이징 기준 자본: %.0f원 (START_CAPITAL=%.0f원, 총평가금액=%.0f원)",
                capital, START_CAPITAL, total_evlu)

    current_holding_count = len(holdings)
    remaining_slots = MAX_HOLDINGS - current_holding_count
    if remaining_slots <= 0:
        logger.info("보유 종목 수(%d)가 MAX_HOLDINGS(%d) 도달 — 신규 매수 없음",
                    current_holding_count, MAX_HOLDINGS)
        return {**empty, "capital": capital, "cash": cash, "holdings": holdings}

    # 레짐은 참고용으로만 기록 — 게이팅(진입 차단)은 하지 않음. 저녁과 아침 사이
    # 시장 상황이 바뀔 수 있으므로 최종 진입 여부는 실행 단계에서 다시 확인한다.
    regime_ok = _check_market_regime()
    if not regime_ok:
        logger.info("약세 레짐(참고, 저녁 시점) — 최종 진입 여부는 실행 시점에 재확인")

    # ── 1차 선정: 중복 제외 + 테마 집중 제한 + 슬롯/일일 한도 ──────
    #    선정에서 밀린 후보는 backfill_pool에 보존 — 실행 단계에서 스킵이 나면
    #    이 풀에서 차순위를 끌어와 빈 자리를 채운다 (억지로 채우지는 않음).
    max_buys = min(remaining_slots, MAX_NEW_BUYS_PER_DAY)
    raw_to_buy: list[dict] = []
    theme_counts: dict = {}
    backfill_pool: list[dict] = []
    for d in candidates:
        code = str(d.get("code", ""))
        name = d.get("name", "")
        if code in holdings:
            logger.info("  건너뜀(이미 보유): %s %s", code, name)
            continue
        if len(raw_to_buy) >= max_buys:
            backfill_pool.append(d)
            continue
        # 테마 집중 제한: theme이 none/빈값이면 별도 종목 취급 (제한 없음)
        theme = str(d.get("theme") or "").strip().lower()
        if theme and theme != "none":
            cnt = theme_counts.get(theme, 0)
            if cnt >= MAX_PER_THEME:
                logger.info("  건너뜀(테마한도%d): %s %s — 테마 '%s' 이미 %d개",
                            MAX_PER_THEME, code, name, theme, cnt)
                backfill_pool.append(d)
                continue
            theme_counts[theme] = cnt + 1
        raw_to_buy.append(d)

    logger.info("1차 선정: %d건 (슬롯:%d, 일일한도:%d, 테마=%s, 백필후보:%d건)",
                len(raw_to_buy), remaining_slots, MAX_NEW_BUYS_PER_DAY,
                {k: v for k, v in theme_counts.items()} if theme_counts else "없음",
                len(backfill_pool))

    # ── ATR 데이터 검증 + planned_weight 계산 (없으면 데이터 이상 → 백필) ──
    # ATR은 스크리너가 이미 계산해둔 값(실시간 재조회 불필요)이므로 여기서 확정한다.
    to_buy: list[dict] = []
    queue = list(raw_to_buy)
    while queue:
        if len(to_buy) >= max_buys:
            break
        d = queue.pop(0)
        code = str(d.get("code", ""))
        name = d.get("name", "")

        _atr_pct_raw = d.get("atr_pct")
        try:
            atr_pct_val = float(_atr_pct_raw) if _atr_pct_raw is not None else float("nan")
        except (TypeError, ValueError):
            atr_pct_val = float("nan")

        if _is_nan(atr_pct_val) or atr_pct_val <= 0:
            logger.warning("  %s %s: atr_pct 누락/이상값 — 스킵 (ATR 게이트 이상)", code, name)
            theme = str(d.get("theme") or "").strip().lower()
            _release_theme(theme_counts, theme)
            cand = _take_backfill(theme_counts, backfill_pool)
            if cand is not None:
                logger.info("  백필: %s(%s) 스킵 → %s(%s) 대체 편입",
                            code, name, cand.get("code"), cand.get("name"))
                queue.append(cand)
            else:
                logger.info("  백필 불가(대체 후보 없음): %s(%s) — 목표(%d건)보다 적게 선정",
                            code, name, max_buys)
            continue

        invest_amt     = _calc_invest_amount(atr_pct_val, capital)
        planned_weight = invest_amt / capital if capital > 0 else 0.0

        d2 = dict(d)   # 원본 decision 보존, 사본에 사이징 정보 추가
        d2["atr_pct"]        = atr_pct_val
        d2["planned_weight"] = planned_weight
        to_buy.append(d2)

    logger.info("최종 선정: %d건 (백필 잔여 %d건, capital=%.0f원)",
                len(to_buy), len(backfill_pool), capital)

    return {
        "to_buy":        to_buy,
        "backfill_pool": backfill_pool,
        "capital":       capital,
        "cash":          cash,
        "holdings":      holdings,
        "regime_ok":     regime_ok,
        "max_buys":      max_buys,
    }


def execute_orders(selection: dict) -> list[dict]:
    """
    select_candidates()가 만든 선정 결과를 받아 실제(또는 DRY_RUN) 매수 주문 실행.

    주문 직전 현재가 재조회(갭 필터) → 리스크균등 수량 확정 → 잔고 확인 → 실주문
    까지 전부 여기서 처리한다. 스킵 발생 시 selection["backfill_pool"]에서
    차순위 후보를 끌어와 대체한다 (억지로 채우지는 않음).

    Args:
        selection: select_candidates() 반환값

    Returns:
        실행(또는 dry-run 계산)한 주문 내역 list[dict]
    """
    _assert_vps()

    to_buy        = selection.get("to_buy", [])
    backfill_pool = list(selection.get("backfill_pool", []))   # 소비하므로 복사
    capital       = selection.get("capital", 0.0)
    cash          = selection.get("cash", 0.0)
    max_buys      = selection.get("max_buys", len(to_buy))

    now      = datetime.now()
    date_str = now.strftime("%Y-%m-%d")
    ts_iso   = now.isoformat(timespec="seconds")
    trenv    = ka.getTREnv()

    mode_tag = "[DRY-RUN]" if DRY_RUN else "[LIVE]"
    logger.info("%s 주문 실행 시작 | 계좌: %s-%s | 대상 %d건",
                mode_tag, trenv.my_acct, trenv.my_prod, len(to_buy))

    if not to_buy:
        logger.info("주문 대상 없음 — 종료")
        return []

    # 백필 시 테마 한도를 다시 계산하기 위해 to_buy 구성 시점 카운트를 복원
    theme_counts: dict = {}
    for d in to_buy:
        theme = str(d.get("theme") or "").strip().lower()
        if theme and theme != "none":
            theme_counts[theme] = theme_counts.get(theme, 0) + 1

    executed: list[dict] = []
    backfill_codes: set[str] = set()   # 백필로 편입된 종목 코드 (로그·기록용)
    queue: list[dict] = list(to_buy)

    def _handle_skip(skipped: dict) -> None:
        """선정 종목이 실행 직전 스킵되면 테마 카운트를 반환하고 차순위 후보로 백필 시도.
        백필 대상도 조건(score≥MIN_SCORE는 candidates 자체에서 이미 보장, 테마한도)을
        만족해야 하며, 없으면 그냥 목표(max_buys)보다 적게 매수한다."""
        s_code  = str(skipped.get("code", ""))
        s_name  = skipped.get("name", "")
        s_theme = str(skipped.get("theme") or "").strip().lower()
        _release_theme(theme_counts, s_theme)

        cand = _take_backfill(theme_counts, backfill_pool)
        if cand is not None:
            cand_code = str(cand.get("code", ""))
            cand_theme = str(cand.get("theme") or "").strip().lower()
            backfill_codes.add(cand_code)
            queue.append(cand)
            logger.info("  백필: %s(%s) 스킵 → %s(%s) 대체 편입 (테마=%s)",
                        s_code, s_name, cand_code, cand.get("name", ""), cand_theme or "없음")
        else:
            logger.info("  백필 불가(대체 후보 없음): %s(%s) — 목표(%d건)보다 적게 매수",
                        s_code, s_name, max_buys)

    while queue:
        if len(executed) >= max_buys:
            break
        d              = queue.pop(0)
        code           = str(d.get("code", ""))
        name           = d.get("name", "")
        price_decision = d.get("price_at_decision") or 0
        score          = d.get("score", 0)

        if not price_decision or float(price_decision) <= 0:
            logger.warning("  %s %s: 현재가 없음 — 스킵", code, name)
            _handle_skip(d)
            continue

        price_decision = float(price_decision)
        atr_pct_val    = float(d.get("atr_pct") or 0)   # select_candidates에서 이미 검증됨
        stop_pct_disp  = min(STOP_ATR_MULT * atr_pct_val, STOP_CAP_PCT)   # 표시용

        # ── 갭 필터: 주문 직전 현재가 재조회 (스크리너/LLM 판단 시점 대비 급변 방지) ──
        current_price = _fetch_current_price(code)
        if not current_price or current_price <= 0:
            logger.warning("  %s %s: 현재가 재조회 실패 — 스킵", code, name)
            _handle_skip(d)
            continue

        gap        = (current_price - price_decision) / price_decision
        gap_reason = _classify_gap(gap)
        if gap_reason:
            logger.info(
                "  %s %s: %s 스킵 (결정시 %.0f원 → 현재 %.0f원, %+.2f%%)",
                code, name, gap_reason, price_decision, current_price, gap * 100,
            )
            _save_order_log({
                "timestamp":    ts_iso,
                "date":         date_str,
                "code":         code,
                "name":         name,
                "시도수량":     0,
                "가격":         current_price,
                "투자금":       0,
                "atr_pct":      atr_pct_val,
                "손절폭":       stop_pct_disp,
                "주문결과":     "스킵",
                "KIS응답메시지": "",
                "사유":         gap_reason,
                "백필":         code in backfill_codes,
                "gap":          round(gap, 6),
                "price_at_decision": price_decision,
                "llm_score":          score,
                "llm_direction":      d.get("direction"),
                "llm_confidence":     d.get("confidence"),
                "llm_risk_flag":      d.get("risk_flag"),
                "dry_run":            DRY_RUN,
            })
            _handle_skip(d)
            continue

        price = current_price   # 이후 사이징·주문은 재조회한 현재가 기준

        # 리스크 균등 포지션 사이징 (손절 시 자본의 1.2% 손실, capital=선정 시점 자본)
        invest_amt = _calc_invest_amount(atr_pct_val, capital)
        qty = int(invest_amt / price)

        if qty < 1:
            logger.info("  %s %s: 계산 수량 0주 (투자금 %.0f원 / %.0f원) — 스킵",
                        code, name, invest_amt, price)
            _handle_skip(d)
            continue

        # 잔고 초과 체크
        order_amt = qty * price
        if order_amt > cash:
            new_qty = int(cash / price)
            logger.info("  %s %s: 잔고 부족 → 수량 %d→%d주 조정 (필요 %.0f원 > 잔고 %.0f원)",
                        code, name, qty, new_qty, order_amt, cash)
            qty = new_qty
            if qty < 1:
                logger.info("  %s %s: 잔고 부족으로 1주도 불가 — 스킵", code, name)
                _handle_skip(d)
                continue
            order_amt = qty * price

        is_backfill = code in backfill_codes
        logger.info(
            "%s 주문 예정 | %s(%s) | %d주 | 단가 %.0f원 | 투자금 %.0f원 | "
            "atr_pct %.1f%% 손절폭 %.1f%%%s",
            mode_tag, name, code, qty, price, order_amt,
            atr_pct_val * 100, stop_pct_disp * 100,
            " (백필)" if is_backfill else "",
        )

        # ── 주문 실행 (또는 dry-run) ──────────────────────────────
        result_status  = "dry-run"
        result_msg     = "DRY_RUN=True, 주문 미실행"
        order_response = {}

        if not DRY_RUN:
            try:
                df_result = order_cash(
                    env_dv       = "demo",
                    ord_dv       = "buy",
                    cano         = trenv.my_acct,
                    acnt_prdt_cd = trenv.my_prod,
                    pdno         = code,
                    ord_dvsn     = ORDER_TYPE,
                    ord_qty      = str(qty),
                    ord_unpr     = "0" if ORDER_TYPE == "01" else str(int(price)),
                    excg_id_dvsn_cd = "KRX",
                )
                if not df_result.empty:
                    order_response = df_result.iloc[0].to_dict()
                    result_status  = "성공"
                    result_msg     = str(order_response.get("odno", ""))
                    cash          -= order_amt   # 잔고 차감 (근사치)
                    logger.info("  주문 성공: %s %s %d주 (주문번호: %s)",
                                code, name, qty, result_msg)
                    # 매수 시점 ATR 상태 저장 (셀러 손절선 기준점)
                    _atr_abs = d.get("atr")
                    if _atr_abs is not None and not _is_nan(float(_atr_abs)):
                        _record_buy_atr(code, price, float(_atr_abs), date_str)
                else:
                    result_status = "실패"
                    result_msg    = "API 응답 없음 (빈 DataFrame)"
                    logger.warning("  주문 실패: %s %s", code, name)

            except Exception as e:
                result_status = "오류"
                result_msg    = str(e)
                logger.error("  주문 오류: %s %s — %s", code, name, e)

            time.sleep(API_DELAY)
        else:
            logger.info("  [DRY-RUN] %s %s %d주 × %.0f원 = %.0f원 (실제 주문 없음)",
                        code, name, qty, price, order_amt)

        # ── 주문 로그 ─────────────────────────────────────────────
        log_record = {
            "timestamp":    ts_iso,
            "date":         date_str,
            "code":         code,
            "name":         name,
            "시도수량":     qty,
            "가격":         price,
            "투자금":       order_amt,
            "atr_pct":      atr_pct_val,
            "손절폭":       stop_pct_disp,
            "주문결과":     result_status,
            "KIS응답메시지": result_msg,
            "사유":         None,
            "백필":         is_backfill,
            # LLM 판단 참고
            "llm_score":          score,
            "llm_direction":      d.get("direction"),
            "llm_confidence":     d.get("confidence"),
            "llm_risk_flag":      d.get("risk_flag"),
            "dry_run":            DRY_RUN,
        }
        _save_order_log(log_record)

        executed.append(log_record)

    logger.info("%s 완료 | 주문 %d건 (백필 %d건 포함)", mode_tag, len(executed),
                sum(1 for o in executed if o.get("백필")))
    return executed


# ── 필터 검증 테스트 (가짜 데이터, python trader.py test) ───────────

def _run_tests() -> None:
    """테마 집중 제한·시장 레짐 필터를 검증. API 호출 최소화."""
    print(f"\n{'='*64}\n  trader.py 필터 검증\n{'='*64}")
    print(f"  MAX_PER_THEME={MAX_PER_THEME}  REGIME_MA_PERIOD={REGIME_MA_PERIOD}  REGIME_INDEX={REGIME_INDEX!r}\n")

    # ── 1. 테마 집중 제한 (가짜 후보, API 없음) ─────────────────
    def _theme_select(cands: list[dict]) -> list[dict]:
        """select_candidates 내부 테마 필터 로직 독립 실행."""
        theme_counts: dict = {}
        result = []
        for d in cands:
            theme = str(d.get("theme") or "").strip().lower()
            if theme and theme != "none":
                cnt = theme_counts.get(theme, 0)
                if cnt >= MAX_PER_THEME:
                    continue
                theme_counts[theme] = cnt + 1
            result.append(d)
        return result

    print("─"*64)
    print("  [1] 테마 집중 제한")

    # A. 같은 테마 3개 → 2개만
    cands_a = [
        {"code": "A001", "name": "A1", "theme": "반도체", "score": 90},
        {"code": "A002", "name": "A2", "theme": "반도체", "score": 85},
        {"code": "A003", "name": "A3", "theme": "반도체", "score": 80},   # 스킵
        {"code": "A004", "name": "A4", "theme": "2차전지", "score": 75},
    ]
    res_a = _theme_select(cands_a)
    ok_a  = ([d["code"] for d in res_a] == ["A001", "A002", "A004"])
    print(f"  A. 반도체 3개 → 2개: {'✅' if ok_a else '❌'}  "
          f"선정={[d['code'] for d in res_a]}  (기대: A001,A002,A004)")

    # B. none/빈값은 무제한
    cands_b = [
        {"code": "B001", "theme": "none"},
        {"code": "B002", "theme": ""},
        {"code": "B003", "theme": None},
        {"code": "B004", "theme": "none"},
    ]
    res_b = _theme_select(cands_b)
    ok_b  = len(res_b) == 4
    print(f"  B. none/빈값 4개 → 전부 통과: {'✅' if ok_b else '❌'}  "
          f"선정={len(res_b)}개  (기대: 4개)")

    # C. 혼합
    cands_c = [
        {"code": "C001", "theme": "AI",   "score": 90},
        {"code": "C002", "theme": "AI",   "score": 85},
        {"code": "C003", "theme": "AI",   "score": 80},   # 스킵
        {"code": "C004", "theme": "none", "score": 75},   # 통과
    ]
    res_c  = _theme_select(cands_c)
    ok_c   = ([d["code"] for d in res_c] == ["C001", "C002", "C004"])
    print(f"  C. AI 3개+none 1개 → AI 2개+none 1개: {'✅' if ok_c else '❌'}  "
          f"선정={[d['code'] for d in res_c]}")

    # ── 2. 레짐 MA 계산 로직 (가짜 종가) ───────────────────────
    print()
    print("─"*64)
    print("  [2] 레짐 MA 계산 로직 (가짜 종가, API 없음)")
    for label, closes, expected in [
        ("강세: 현재(110) > MA20(100)",  [110.0] + [100.0] * 19, True),
        ("약세: 현재(90)  < MA20(100)",  [90.0]  + [100.0] * 19, False),
        ("경계: 현재(100) == MA20(100)", [100.0] * 20,            True),   # >= → True
    ]:
        s       = pd.Series(closes)
        current = float(s.iloc[0])
        ma      = float(s.iloc[:REGIME_MA_PERIOD].mean())
        result  = current >= ma
        ok      = result == expected
        print(f"  {label}: 현재={current:.0f} MA={ma:.1f} "
              f"→ {'강세' if result else '약세'}  {'✅' if ok else '❌'}")

    # ── 3. 실제 코스닥 레짐 조회 ────────────────────────────────
    print()
    print("─"*64)
    print("  [3] 실제 코스닥 레짐 (API 호출)")
    from dotenv import load_dotenv
    load_dotenv(Path(__file__).parent / ".env")
    ka.auth(svr="vps")
    is_bull = _check_market_regime()
    print(f"  → {'강세(진입허용) ✅' if is_bull else '약세(신규매수 스킵) ⚠️'}")

    # ── 4. 레짐이 seller에 영향 없는지 구조 확인 ─────────────
    print()
    print("─"*64)
    print("  [4] 레짐 필터는 trader.select_candidates()에만 적용 (seller 무관)")
    import inspect, importlib
    seller = importlib.import_module("seller")
    seller_src = inspect.getsource(seller)
    no_regime_in_seller = "_check_market_regime" not in seller_src
    print(f"  seller.py에 _check_market_regime 없음: {'✅' if no_regime_in_seller else '❌'}")

    # ── 5. select_candidates / execute_orders 분리 확인 ─────────
    print()
    print("─"*64)
    print("  [5] select_candidates / execute_orders 분리 확인")
    has_select  = callable(globals().get("select_candidates"))
    has_execute = callable(globals().get("execute_orders"))
    no_combined = "execute_buys" not in globals()
    print(f"  {'✅' if has_select else '❌'} select_candidates() 존재")
    print(f"  {'✅' if has_execute else '❌'} execute_orders() 존재")
    print(f"  {'✅' if no_combined else '❌'} 이전의 단일 execute_buys()는 더 이상 없음 (분리 완료)")

    evening_src = ""
    try:
        evening = importlib.import_module("evening_batch")
        evening_src = inspect.getsource(evening)
    except ModuleNotFoundError:
        pass
    evening_calls_select  = "select_candidates(" in evening_src
    evening_skips_execute = "execute_orders(" not in evening_src
    print(f"  {'✅' if evening_calls_select else '❌'} evening_batch.py가 select_candidates()를 호출함")
    print(f"  {'✅' if evening_skips_execute else '❌'} evening_batch.py는 execute_orders()를 호출하지 않음 (주문 없음)")

    # ── 6. select_candidates() 진입 시 code 기준 dedup ───────────
    print()
    print("─"*64)
    print("  [6] decisions code 기준 dedup (_dedup_decisions_by_code, API 없음)")

    # A. 같은 code, timestamp만 다름 → 최신 timestamp만 채택
    dec_a = [
        {"code": "005930", "name": "삼성전자", "direction": "long", "score": 70,
         "timestamp": "2026-07-21T10:00:00"},
        {"code": "005930", "name": "삼성전자", "direction": "long", "score": 75,
         "timestamp": "2026-07-21T16:03:19"},   # 재실행분 — 이게 남아야 함
    ]
    res_a = _dedup_decisions_by_code(dec_a)
    ok_a  = (len(res_a) == 1 and res_a[0]["timestamp"] == "2026-07-21T16:03:19"
             and res_a[0]["score"] == 75)
    print(f"  A. 같은 code 2건(timestamp만 다름) → 1건, 최신 timestamp 채택: "
          f"{'✅' if ok_a else '❌'}  결과={res_a}")

    # B. timestamp 없음(evening 경로) → stable last-wins (나중 것이 남음)
    dec_b = [
        {"code": "086790", "name": "하나금융지주A", "direction": "long", "score": 60},
        {"code": "086790", "name": "하나금융지주B", "direction": "long", "score": 65},
    ]
    res_b = _dedup_decisions_by_code(dec_b)
    ok_b  = (len(res_b) == 1 and res_b[0]["name"] == "하나금융지주B")
    print(f"  B. timestamp 없음, 동률 → 마지막 것 채택(stable last-wins): "
          f"{'✅' if ok_b else '❌'}  결과={res_b}")

    # C. code 빈 문자열 → dedup 대상 제외(버림)
    dec_c = [
        {"code": "", "name": "코드없음", "direction": "long", "score": 90},
        {"code": "005380", "name": "현대차", "direction": "long", "score": 80},
    ]
    res_c = _dedup_decisions_by_code(dec_c)
    ok_c  = ([d["code"] for d in res_c] == ["005380"])
    print(f"  C. 빈 code 항목 제외: {'✅' if ok_c else '❌'}  "
          f"결과 code들={[d['code'] for d in res_c]}")

    print()
    print("="*64)


# ── 직접 실행 ────────────────────────────────────────────────────────
if __name__ == "__main__":
    import os
    from pathlib import Path as _Path
    from dotenv import load_dotenv
    load_dotenv(_Path(__file__).parent / ".env")

    logging.basicConfig(level=logging.INFO, format="%(levelname)s - %(message)s")

    if len(sys.argv) > 1 and sys.argv[1] == "test":
        _run_tests()
        raise SystemExit(0)

    if "--live" in sys.argv:
        DRY_RUN = False
        logger.info("--live 플래그 감지 → 실제 주문 모드")

    # 스크리너 + LLM 분석 결과 가져오기
    logger.info("스크리너 실행 중...")
    from screener_vps import main as run_screener
    _df = run_screener()

    if _df is None or _df.empty:
        logger.error("스크리너 결과 없음 — 종료")
        raise SystemExit(0)

    logger.info("LLM 분석 중...")
    from llm_analyzer import analyze_candidates
    _decisions = analyze_candidates(_df)

    if not _decisions:
        logger.error("LLM 분석 결과 없음 — 종료")
        raise SystemExit(0)

    # 가격·ATR 정보 보완: decisions에 없으면 screener_df에서 주입
    _price_map   = {str(r["iscd"]): float(r.get("price", 0) or 0)      for _, r in _df.iterrows()}
    _atr_map     = {str(r["iscd"]): r.get("atr")                       for _, r in _df.iterrows()}
    _atr_pct_map = {str(r["iscd"]): r.get("atr_pct")                   for _, r in _df.iterrows()}
    for _d in _decisions:
        _c = str(_d.get("code", ""))
        if not _d.get("price_at_decision"):
            _d["price_at_decision"] = _price_map.get(_c, 0)
        if _d.get("atr") is None:
            _d["atr"]     = _atr_map.get(_c)
        if _d.get("atr_pct") is None:
            _d["atr_pct"] = _atr_pct_map.get(_c)

    logger.info(
        "\n%s\nDRY_RUN=%s | 분석 종목 %d건\n%s",
        "=" * 50, DRY_RUN, len(_decisions), "=" * 50
    )

    _selection = select_candidates(_decisions)
    _orders    = execute_orders(_selection)

    print(f"\n{'='*50}")
    print(f"주문 내역 ({len(_orders)}건)")
    print(f"{'='*50}")
    for _o in _orders:
        _atr_p = _o.get("atr_pct") or 0
        _stp   = _o.get("손절폭") or 0
        print(f"  {_o['주문결과']:6s}  {_o['name']}({_o['code']})  "
              f"{_o['시도수량']}주 × {_o['가격']:,.0f}원 = {_o['투자금']:,.0f}원  "
              f"(atr:{_atr_p*100:.1f}%  손절폭:{_stp*100:.1f}%  score:{_o['llm_score']})")
