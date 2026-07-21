"""
KIS 국내주식 스크리너 - 모의투자(VPS)
======================================
스크리너는 알파 발굴기가 아니라 LLM이 볼 후보를 넓게 담는 "리콜 장치".
점수 튜닝보다 게이트(자격요건)로 부적격 종목을 거르고, 점수는 단순·강건하게 둔다.

Stage 1: 거래대금 상위 + 거래량 급증 종목 수집 → 중복 제거
Gate  1: 거래대금 / 시가총액 하한선, 관리·정지·ETF 제외
Gate  2: ATR 게이트 — atr_pct 4~10% 종목만 (변동성=리스크 지표, 게이트로만 사용)
Stage 2: 점수 = 거래량급증·5일수익률·20일고점근접 (각 1/3, percentile rank)
                + 이평선 정배열 보너스 + 수급 가점
         (RSI/MACD/일봉 보관은 점수 아닌 LLM 입력용으로 계산)
Output : 상위 TOP_N 종목 출력
"""

import sys
import time
import logging
import unicodedata
from datetime import datetime, timedelta

import numpy as np
import pandas as pd

sys.path.extend(['..', '.'])
import kis_auth as ka
from domestic_stock_functions import (
    volume_rank,
    inquire_price,
    inquire_daily_itemchartprice,
    investor_trade_by_stock_daily,
)
from news_collector import get_stock_news

# ═══════════════════════════════════════════════════════════════════
#  파라미터 상수 (여기서만 바꾸면 됩니다)
# ═══════════════════════════════════════════════════════════════════

# ── 1단 게이트 필터 (자격요건) ───────────────────────────────────
#   스크리너 = 알파 발굴기가 아니라 LLM이 볼 후보를 넓게 담는 "리콜 장치".
#   점수 튜닝보다 게이트(자격요건)로 부적격 종목을 걸러내는 데 집중한다.
MIN_TRADE_AMOUNT  = 100_0000_0000    # 거래대금 하한선 (원): 100억
MIN_MARKET_CAP    = 1000_0000_0000   # 시가총액 하한선 (원): 1000억 — 유동성/체결품질 방어선(잡주 컷 아님)
MAX_MARKET_CAP    = 1_0000_0000_0000  # 시가총액 상한선 (원): 1조 — 중소형 상한.
                                      # 대형주 유입 차단 + 코스닥 레짐 벤치마크(REGIME_INDEX="1001")와
                                      # 유니버스 정합. DRY_RUN 관찰하며 조정하는 값 — 좁게 시작(1조),
                                      # 종목이 과도하게 마르면 상향 조정.

# ── ATR(변동성) 게이트 ───────────────────────────────────────────
#   변동성은 수익 팩터가 아니라 리스크 지표 → 점수에서 제거하고 게이트로만 사용.
#   하한: 너무 안 움직여 단기 트레이딩에 부적합한 종목 제외.
#   상한: 극단 변동성 잡주 제외 → 손절/트레일링이 정상 작동하는 범위만 통과시킨다.
ATR_GATE_MIN      = 0.04             # atr_pct(=ATR/현재가) 하한 (4%)
ATR_GATE_MAX      = 0.10             # atr_pct 상한 (10%)

# ── 2단 랭킹 팩터 (정렬용 — 각 1/3 균등, percentile rank 정규화) ──
#   점수는 최종 후보의 "정렬 순서"용일 뿐이라 단순·강건하게 둔다(정밀 튜닝 불필요).
#   등락률(당일)·ATR(변동성)은 제거. 5일 수익률로 "오늘만 튄 종목 vs 며칠째 오르는
#   종목"을 구분하고, 고점 근접도로 가격 위치(돌파/눌림)를 반영해 중복(당일 급등) 완화.
W_VOLUME_SURGE    = 1/3              # 거래량 급증률 (관심 유입)
W_RETURN_5D       = 1/3              # 5일 수익률 (단기 추세)
W_HIGH_PROXIMITY  = 1/3              # 20일 고점 근접도 (가격 위치)
RETURN_DAYS       = 5                # 단기 수익률 기간 (영업일)
HIGH_PROX_DAYS    = 20               # 고점 근접도 기준 기간 (영업일)

# ── 기술 지표 ────────────────────────────────────────────────────
ATR_PERIOD        = 14               # ATR 계산 기간 (영업일)
CANDLE_LOOKBACK   = 120              # 일봉 조회 캘린더 일수 (영업일 60+ 확보용)

# ── 이평선 정배열 보너스 ─────────────────────────────────────────
W_MA_ALIGN_BONUS  = 0.1              # 정배열(MA5>MA20>MA60) 시 기존 score에 가산

# ── 수급 가점 ────────────────────────────────────────────────────
W_SUPPLY          = 0.2              # 외국인/기관 수급 점수 가중치
SUPPLY_DAYS       = 5                # 수급 집계 기간 (영업일)
SUPPLY_ENABLE_AFTER = "15:40"        # 이 시각 이전엔 수급 조회 건너뜀 (장중 미제공)
                                     # "" 로 두면 시간 무관 항상 조회 시도

# ── 출력 ─────────────────────────────────────────────────────────
TOP_N             = 20               # 최종 후보 수

# ── 일봉 보관 ────────────────────────────────────────────────────
CANDLE_STORE_DAYS = 15               # LLM 전달용 일봉 보관 일수 (영업일)

# ── 뉴스 수집 ────────────────────────────────────────────────────
NEWS_MAX_ITEMS    = 5                # 종목당 최대 뉴스 건수 (llm_analyzer.NEWS_MAX_ITEMS와 동일하게 유지)
NEWS_DAYS         = 3                # 최근 N일 이내 기사만 수집

# ── API 딜레이 (모의투자 호출 제한 대응) ─────────────────────────
API_DELAY         = 1.0              # 초 (rate limit: EGW00201 방지)
API_RETRY         = 3                # rate limit 시 최대 재시도 횟수
API_RETRY_WAIT    = 2.0              # 재시도 대기 시간 (초)

# ── 순위 API 제외 코드 (10자리) ──────────────────────────────────
# 순서: 투자위험경고주의 / 관리종목 / 정리매매 / 불성실공시 /
#       우선주 / 거래정지 / ETF / ETN / 신용주문불가 / SPAC
EXLS_CODE         = "0110011100"     # 관리·정리매매·거래정지·ETF·ETN 제외

# ═══════════════════════════════════════════════════════════════════

logging.basicConfig(level=logging.INFO, format='%(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def _is_empty_result(result) -> bool:
    """API 반환값의 비어있음 여부 판정.

    DataFrame 단일 반환(예: inquire_price)과 튜플 반환(예:
    inquire_daily_itemchartprice의 (output1, output2))을 모두 다룬다.
    튜플이면 실제 데이터가 담긴 두 번째 요소(output2)의 empty 여부로 판단
    — 호출부들이 `_, df_c = result` 형태로 그 요소를 쓰는 것과 동일한 관례.
    """
    if result is None:
        return True
    if isinstance(result, tuple):
        target = result[1] if len(result) > 1 else (result[0] if result else None)
        return target is None or (hasattr(target, 'empty') and target.empty)
    return hasattr(result, 'empty') and result.empty


def _with_retry(fn, *args, **kwargs):
    """EGW00201(초당 거래건수 초과) 발생 시 재시도"""
    for attempt in range(API_RETRY):
        result = fn(*args, **kwargs)
        # 빈 응답이면 rate limit일 수 있으므로 재시도
        if _is_empty_result(result):
            if attempt < API_RETRY - 1:
                logger.debug("재시도 %d/%d...", attempt + 1, API_RETRY)
                time.sleep(API_RETRY_WAIT)
                continue
        return result
    return result


# ── 컬럼 매핑 (volume_rank 반환 필드 → 내부 이름) ────────────────
COL_MAP = {
    'mksc_shrn_iscd': 'iscd',
    'hts_kor_isnm':   'name',
    'stck_prpr':      'price',
    'prdy_ctrt':      'change_rate',
    'acml_vol':       'volume',
    'acml_tr_pbmn':   'trade_amount',
}


# ────────────────────────────────────────────────────────────────────
# Stage 1 helpers
# ────────────────────────────────────────────────────────────────────

def _call_volume_rank(blng_cls: str) -> pd.DataFrame:
    """volume_rank 공통 호출 래퍼"""
    df = volume_rank(
        fid_cond_mrkt_div_code="J",
        fid_cond_scr_div_code="20171",
        fid_input_iscd="0000",
        fid_div_cls_code="0",
        fid_blng_cls_code=blng_cls,
        fid_trgt_cls_code="111111111",
        fid_trgt_exls_cls_code=EXLS_CODE,
        fid_input_price_1="",
        fid_input_price_2="",
        fid_vol_cnt="",
        fid_input_date_1="",
    )
    return df if df is not None else pd.DataFrame()


def fetch_universe() -> pd.DataFrame:
    """거래대금 상위 + 거래량 급증 합산 후 중복 제거"""
    logger.info("거래대금 상위 조회 (fid_blng_cls_code=3)...")
    df_amt = _call_volume_rank("3")   # 거래금액순
    time.sleep(API_DELAY)

    logger.info("거래량 급증 조회 (fid_blng_cls_code=1)...")
    df_vol = _call_volume_rank("1")   # 거래증가율
    time.sleep(API_DELAY)

    frames = []
    for df in [df_amt, df_vol]:
        if df.empty:
            continue
        df = df.rename(columns=COL_MAP)
        keep = [c for c in COL_MAP.values() if c in df.columns]
        frames.append(df[keep])

    if not frames:
        return pd.DataFrame()

    combined = pd.concat(frames, ignore_index=True).drop_duplicates(subset='iscd')

    for col in ['price', 'change_rate', 'volume', 'trade_amount']:
        if col in combined.columns:
            combined[col] = pd.to_numeric(combined[col], errors='coerce').fillna(0)

    logger.info("1차 유니버스: %d 종목", len(combined))
    return combined


# ────────────────────────────────────────────────────────────────────
# Gate 1 helpers
# ────────────────────────────────────────────────────────────────────

def get_market_cap_won(iscd: str) -> float:
    """inquire_price에서 시총(억원) 조회 → 원 단위로 환산"""
    df = _with_retry(inquire_price, "demo", "J", iscd)
    if df is None or df.empty:
        return 0.0
    val = df.iloc[0].get('hts_avls', 0)
    try:
        return float(val) * 1_0000_0000   # 억원 → 원
    except Exception:
        return 0.0


def apply_gate(df: pd.DataFrame) -> pd.DataFrame:
    """1단 게이트: 거래대금 + 시가총액 필터"""
    # 거래대금 필터
    before = len(df)
    df = df[df['trade_amount'] >= MIN_TRADE_AMOUNT].copy()
    logger.info("거래대금 필터: %d → %d종목 (하한 %.0f억)", before, len(df), MIN_TRADE_AMOUNT / 1e8)

    # 시가총액 필터 (종목별 현재가 API 조회)
    logger.info("시가총액 조회 중 (%d종목)...", len(df))
    mktcaps = []
    for iscd in df['iscd']:
        mktcaps.append(get_market_cap_won(iscd))
        time.sleep(API_DELAY)

    df['market_cap'] = mktcaps
    before = len(df)
    df = df[(df['market_cap'] >= MIN_MARKET_CAP) &
            (df['market_cap'] <= MAX_MARKET_CAP)].copy()
    logger.info("시가총액 필터: %d → %d종목 (하한 %.0f억 ~ 상한 %.0f억)",
                before, len(df), MIN_MARKET_CAP / 1e8, MAX_MARKET_CAP / 1e8)
    if before > 0 and len(df) < TOP_N:
        logger.warning("시가총액 필터 통과 %d종목 < TOP_N(%d) — 억지로 채우지 않고 있는 만큼만 진행",
                       len(df), TOP_N)
    return df


# ────────────────────────────────────────────────────────────────────
# Stage 2 helpers
# ────────────────────────────────────────────────────────────────────

def calc_atr(df_candle: pd.DataFrame) -> float:
    """일봉 DataFrame에서 ATR(ATR_PERIOD) 계산"""
    df = df_candle.copy().sort_values('stck_bsop_date').reset_index(drop=True)
    h = pd.to_numeric(df['stck_hgpr'], errors='coerce')
    l = pd.to_numeric(df['stck_lwpr'], errors='coerce')
    c = pd.to_numeric(df['stck_clpr'], errors='coerce')
    pc = c.shift(1)
    tr = pd.concat([h - l, (h - pc).abs(), (l - pc).abs()], axis=1).max(axis=1)
    atr_series = tr.rolling(ATR_PERIOD).mean().dropna()
    return float(atr_series.iloc[-1]) if not atr_series.empty else float('nan')


def calc_volume_surge(df_candle: pd.DataFrame) -> float:
    """오늘 거래량 / 최근 (n-1)일 평균 거래량"""
    df = df_candle.copy().sort_values('stck_bsop_date').reset_index(drop=True)
    vols = pd.to_numeric(df['acml_vol'], errors='coerce').fillna(0)
    if len(vols) < 2:
        return float('nan')
    today_vol = vols.iloc[-1]
    avg_vol   = vols.iloc[:-1].mean()
    return float(today_vol / avg_vol) if avg_vol > 0 else float('nan')


def calc_return_nd(close: pd.Series, days: int) -> float:
    """최근 days 영업일 종가 수익률. (오늘 / days일 전 - 1)

    '오늘만 튄 종목'과 '며칠째 오르는 종목'을 구분하기 위한 단기 추세 팩터.
    """
    if len(close) < days + 1:
        return float('nan')
    c_now, c_prev = close.iloc[-1], close.iloc[-1 - days]
    if pd.notna(c_now) and pd.notna(c_prev) and c_prev > 0:
        return float(c_now / c_prev - 1)
    return float('nan')


def calc_high_proximity(df_candle: pd.DataFrame, days: int) -> float:
    """최근 days 영업일 고점 대비 현재가 근접도 (현재가 / 기간고점).

    1.0 근처 = 기간 고점 돌파권(가격 위치 상단), 낮을수록 고점 대비 눌림/하락.
    가격 위치를 반영해 '당일 급등' 신호와의 중복을 완화한다.
    """
    df = df_candle.copy().sort_values('stck_bsop_date').reset_index(drop=True)
    highs = pd.to_numeric(df['stck_hgpr'], errors='coerce').tail(days)
    close = pd.to_numeric(df['stck_clpr'], errors='coerce')
    period_high = highs.max()
    cur = close.iloc[-1]
    if pd.notna(period_high) and period_high > 0 and pd.notna(cur):
        return float(cur / period_high)
    return float('nan')


def calc_ma(close: pd.Series, period: int) -> float:
    """종가 시리즈에서 단순이동평균(SMA) 마지막 값 반환"""
    ma = close.rolling(period).mean()
    val = ma.iloc[-1]
    return float(val) if pd.notna(val) else float('nan')


def calc_rsi(close: pd.Series, period: int = 14) -> float:
    """Wilder RSI(period) 마지막 값 반환 (0~100)"""
    delta = close.diff()
    gain  = delta.clip(lower=0)
    loss  = (-delta).clip(lower=0)
    avg_gain = gain.ewm(alpha=1 / period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / period, adjust=False).mean()
    rs  = avg_gain / avg_loss.replace(0, float('nan'))
    rsi = 100 - (100 / (1 + rs))
    val = rsi.iloc[-1]
    return float(val) if pd.notna(val) else float('nan')


def calc_macd(close: pd.Series):
    """MACD(12/26/9) 반환: (macd, signal, hist, cross)
    cross: 'golden' / 'dead' / 'none'  — 최근 2봉 내 시그널선 교차
    """
    ema12  = close.ewm(span=12, adjust=False).mean()
    ema26  = close.ewm(span=26, adjust=False).mean()
    macd_line   = ema12 - ema26
    signal_line = macd_line.ewm(span=9, adjust=False).mean()
    hist        = macd_line - signal_line

    def _last(s):
        v = s.iloc[-1]
        return float(v) if pd.notna(v) else float('nan')

    cross = "none"
    if len(macd_line) >= 2:
        prev = macd_line.iloc[-2] - signal_line.iloc[-2]
        curr = macd_line.iloc[-1] - signal_line.iloc[-1]
        if pd.notna(prev) and pd.notna(curr):
            if prev <= 0 and curr > 0:
                cross = "golden"
            elif prev >= 0 and curr < 0:
                cross = "dead"

    return _last(macd_line), _last(signal_line), _last(hist), cross


def fetch_supply_data(iscd: str, date_str: str) -> tuple:
    """종목별 최근 SUPPLY_DAYS 영업일 외국인·기관 순매수 수량 합계 반환.

    Returns:
        (frgn, inst, available)
        available=True  : 정상 조회 (frgn/inst 유효)
        available=False : 조회 실패·빈 응답 (frgn/inst 의미 없음 → 중립 처리)
                          OPSQ2001(TIME LIMIT) 등 장중 미제공 케이스 포함
    """
    try:
        # output1: 당일 시세 요약(수급 컬럼 없음) / output2: 일자별 투자자매매동향 (수급 컬럼 여기 있음)
        _, df2 = investor_trade_by_stock_daily(
            fid_cond_mrkt_div_code="J",
            fid_input_iscd=iscd,
            fid_input_date_1=date_str,
            fid_org_adj_prc="",
            fid_etc_cls_code="",
            max_depth=1,
        )
        if df2 is None or df2.empty:
            return 0.0, 0.0, False
        # 필수 수급 컬럼 없으면 비거래일/잘못된 응답 → 중립 처리
        if 'frgn_ntby_qty' not in df2.columns or 'orgn_ntby_qty' not in df2.columns:
            logger.warning("수급 컬럼 없음 (%s) — 비거래일 응답으로 추정, 중립 처리 (컬럼: %s)",
                           iscd, list(df2.columns))
            return 0.0, 0.0, False
        df2 = df2.copy()
        if 'stck_bsop_date' in df2.columns:
            df2 = df2.sort_values('stck_bsop_date', ascending=False)
        df2 = df2.head(SUPPLY_DAYS)
        frgn = pd.to_numeric(df2['frgn_ntby_qty'], errors='coerce').fillna(0).sum()
        inst = pd.to_numeric(df2['orgn_ntby_qty'],  errors='coerce').fillna(0).sum()
        return float(frgn), float(inst), True
    except Exception as e:
        logger.warning("수급 조회 오류 (%s): %s", iscd, e)
        return 0.0, 0.0, False


def _supply_lookup_allowed(now: datetime) -> bool:
    """SUPPLY_ENABLE_AFTER 설정에 따라 현재 시각에 수급 조회를 할지 결정.

    주말(토·일)은 수급 API가 가격 데이터만 반환하고 수급 컬럼이 없으므로 항상 건너뜀.
    """
    if now.weekday() >= 5:   # 5=토요일, 6=일요일
        return False
    if not SUPPLY_ENABLE_AFTER:
        return True
    try:
        hh, mm = map(int, SUPPLY_ENABLE_AFTER.split(":"))
    except ValueError:
        logger.warning("SUPPLY_ENABLE_AFTER 형식 오류(%s) → 항상 조회", SUPPLY_ENABLE_AFTER)
        return True
    return (now.hour, now.minute) >= (hh, mm)


def minmax(s: pd.Series) -> pd.Series:
    """Min-max 정규화 (0~1)"""
    lo, hi = s.min(), s.max()
    if hi == lo:
        return pd.Series(0.5, index=s.index)
    return (s - lo) / (hi - lo)


def pctrank(s: pd.Series) -> pd.Series:
    """Percentile rank 정규화 (0~1). 순위 기반이라 극단값(상한가 등)에 강건 —
    min-max처럼 한 종목이 전체 분포를 압축시키지 않는다."""
    return s.rank(pct=True)


def score_candidates(df: pd.DataFrame) -> pd.DataFrame:
    """일봉 지표 계산 후 가중합 + 이평선 정배열 보너스 점수화"""
    today    = datetime.today()
    date_end = today.strftime("%Y%m%d")
    date_st  = (today - timedelta(days=CANDLE_LOOKBACK)).strftime("%Y%m%d")

    atrs, vsurges = [], []
    returns_5d, high_proxs = [], []
    ma5s, ma20s, ma60s = [], [], []
    rsi14s = []
    macds, macd_signals, macd_hists, macd_crosses = [], [], [], []
    candles_store = []  # 종목별 일봉 dict 리스트 (과거→최신 순)

    def _append_nan():
        atrs.append(float('nan'));    vsurges.append(float('nan'))
        returns_5d.append(float('nan')); high_proxs.append(float('nan'))
        ma5s.append(float('nan'));    ma20s.append(float('nan'));   ma60s.append(float('nan'))
        rsi14s.append(float('nan'))
        macds.append(float('nan'));   macd_signals.append(float('nan'))
        macd_hists.append(float('nan')); macd_crosses.append('none')
        candles_store.append([])

    # 일봉에서 추출할 필드 (순서 = 과거→최신)
    _CANDLE_FIELDS = ['stck_bsop_date', 'stck_clpr', 'stck_hgpr', 'stck_lwpr',
                      'acml_vol', 'prdy_ctrt']

    for iscd in df['iscd']:
        try:
            result = _with_retry(
                inquire_daily_itemchartprice,
                "demo", "J", iscd, date_st, date_end, "D", "0"
            )
            _, df_c = result if result else (pd.DataFrame(), pd.DataFrame())
            time.sleep(API_DELAY)

            if df_c is None or df_c.empty or len(df_c) < ATR_PERIOD + 1:
                _append_nan()
                continue

            df_c  = df_c.sort_values('stck_bsop_date').reset_index(drop=True)
            close = pd.to_numeric(df_c['stck_clpr'], errors='coerce')

            atrs.append(calc_atr(df_c))
            vsurges.append(calc_volume_surge(df_c))
            returns_5d.append(calc_return_nd(close, RETURN_DAYS))
            high_proxs.append(calc_high_proximity(df_c, HIGH_PROX_DAYS))
            ma5s.append(calc_ma(close, 5))
            ma20s.append(calc_ma(close, 20))
            ma60s.append(calc_ma(close, 60))
            rsi14s.append(calc_rsi(close))
            m, ms, mh, mc = calc_macd(close)
            macds.append(m); macd_signals.append(ms)
            macd_hists.append(mh); macd_crosses.append(mc)

            # ── 일봉 보관: 최근 CANDLE_STORE_DAYS 영업일, 과거→최신 순 ──
            tail = df_c.tail(CANDLE_STORE_DAYS).copy()
            for f in ['stck_clpr', 'stck_hgpr', 'stck_lwpr', 'acml_vol']:
                if f in tail.columns:
                    tail[f] = pd.to_numeric(tail[f], errors='coerce')
            if 'prdy_ctrt' in tail.columns:
                tail['prdy_ctrt'] = pd.to_numeric(tail['prdy_ctrt'], errors='coerce')
            else:
                tail['prdy_ctrt'] = close.tail(CANDLE_STORE_DAYS).pct_change() * 100
            avail = [f for f in _CANDLE_FIELDS if f in tail.columns]
            candles_store.append(tail[avail].to_dict('records'))

        except Exception as e:
            logger.warning("일봉 오류 (%s): %s", iscd, e)
            _append_nan()

    df = df.copy()
    df['atr']           = atrs
    df['volume_surge']  = vsurges
    df['return_5d']     = returns_5d
    df['high_proximity'] = high_proxs
    df['ma5']           = ma5s
    df['ma20']          = ma20s
    df['ma60']          = ma60s
    df['rsi14']         = rsi14s
    df['macd']          = macds
    df['macd_signal']   = macd_signals
    df['macd_hist']     = macd_hists
    df['macd_cross']    = macd_crosses
    # dropna 전에 추가해야 행 제거 시 함께 정렬됨
    df['daily_candles'] = candles_store

    df = df.dropna(subset=['atr', 'volume_surge', 'return_5d', 'high_proximity']).reset_index(drop=True)

    if df.empty:
        return df

    # ── ATR 게이트: atr_pct 가 [ATR_GATE_MIN, ATR_GATE_MAX] 범위인 종목만 통과 ──
    #   변동성은 알파가 아니라 리스크 지표. 극단 변동성(상한 초과)·저변동(하한 미만)을
    #   걸러 손절/트레일링이 정상 작동하는 종목만 LLM 후보로 넘긴다.
    df['atr_pct'] = df['atr'] / df['price']
    before = len(df)
    df = df[(df['atr_pct'] >= ATR_GATE_MIN) &
            (df['atr_pct'] <= ATR_GATE_MAX)].reset_index(drop=True)
    logger.info("ATR 게이트: %d → %d종목 (atr_pct %.0f~%.0f%%)",
                before, len(df), ATR_GATE_MIN * 100, ATR_GATE_MAX * 100)

    if df.empty:
        return df

    # 이평선 정배열: MA5 > MA20 > MA60 (NaN 종목은 False → 보너스 0)
    df['ma_aligned'] = (
        df['ma5'].notna() & df['ma20'].notna() & df['ma60'].notna() &
        (df['ma5'] > df['ma20']) & (df['ma20'] > df['ma60'])
    )

    # 현재가 vs MA20 (LLM 참고용)
    df['price_vs_ma20'] = df.apply(
        lambda r: ('above' if r['price'] > r['ma20'] else 'below')
                  if pd.notna(r['ma20']) else 'unknown',
        axis=1
    )

    # ── 수급 데이터 수집 (Gate 통과 종목에만 적용) ───────────────
    frgn_nets, inst_nets, supply_avails = [], [], []
    if not _supply_lookup_allowed(today):
        logger.info("수급 조회 건너뜀 (현재 시각 < %s, 장중 미제공) → 전 종목 중립 처리",
                    SUPPLY_ENABLE_AFTER)
        frgn_nets    = [float('nan')] * len(df)
        inst_nets    = [float('nan')] * len(df)
        supply_avails = [False] * len(df)
    else:
        logger.info("수급 데이터 조회 중 (%d종목)...", len(df))
        for iscd in df['iscd']:
            frgn, inst, avail = fetch_supply_data(iscd, date_end)
            if avail:
                frgn_nets.append(frgn)
                inst_nets.append(inst)
            else:
                frgn_nets.append(float('nan'))   # 데이터 없음 → NaN (매도로 오인 방지)
                inst_nets.append(float('nan'))
            supply_avails.append(avail)
            time.sleep(API_DELAY)

    df['foreign_net_5d']   = frgn_nets
    df['inst_net_5d']      = inst_nets
    df['supply_available'] = supply_avails

    # 수급 점수: 가용 종목만 [-1,+1] 정규화 후 50:50 가중합 (순매도=음수 기여)
    #            미가용(NaN) 종목은 0(중립)으로 고정해 매도로 잘못 패널티 주지 않음
    df['supply_score'] = 0.0
    avail_mask = df['supply_available'].astype(bool)
    if avail_mask.any():
        frgn_norm = 2 * minmax(df.loc[avail_mask, 'foreign_net_5d']) - 1
        inst_norm = 2 * minmax(df.loc[avail_mask, 'inst_net_5d']) - 1
        df.loc[avail_mask, 'supply_score'] = 0.5 * frgn_norm + 0.5 * inst_norm

    # ── 점수: 3개 팩터 percentile rank 균등 가중 + 정배열 보너스 + 수급 가점 ──
    #   ATR·당일등락률은 점수에서 제외(전자는 게이트로, 후자는 5일수익률로 대체).
    #   percentile rank라 상한가 등 극단값이 있어도 다른 종목 점수가 압축되지 않는다.
    df['score'] = (
        W_VOLUME_SURGE   * pctrank(df['volume_surge']) +
        W_RETURN_5D      * pctrank(df['return_5d']) +
        W_HIGH_PROXIMITY * pctrank(df['high_proximity']) +
        df['ma_aligned'].astype(float) * W_MA_ALIGN_BONUS +
        W_SUPPLY         * df['supply_score']
    )
    return df.sort_values('score', ascending=False).head(TOP_N).reset_index(drop=True)


# ────────────────────────────────────────────────────────────────────
# 뉴스 수집
# ────────────────────────────────────────────────────────────────────

def collect_news(df: pd.DataFrame) -> pd.DataFrame:
    """상위 종목별 뉴스 수집 후 'news' 컬럼 추가.
    각 셀: [{"title", "date", "source", "url"}, ...] (최신순)
    수집 실패 종목은 빈 리스트.
    """
    logger.info("뉴스 수집 중 (%d종목, 최근 %d일, 건당 최대 %d건)...",
                len(df), NEWS_DAYS, NEWS_MAX_ITEMS)
    news_col = []
    for iscd in df['iscd']:
        items = get_stock_news(iscd, max_items=NEWS_MAX_ITEMS, days=NEWS_DAYS)
        news_col.append(items)
        logger.debug("%s 뉴스 %d건", iscd, len(items))

    df = df.copy()
    df['news'] = news_col
    total = sum(len(n) for n in news_col)
    logger.info("뉴스 수집 완료: 총 %d건", total)
    return df


# ────────────────────────────────────────────────────────────────────
# 출력 헬퍼: 한글 2칸 기준 너비 정렬
# ────────────────────────────────────────────────────────────────────

def _wlen(s: str) -> int:
    """터미널 표시 너비 (한글·한자 2칸, ASCII 1칸)"""
    return sum(2 if unicodedata.east_asian_width(c) in ('W', 'F') else 1 for c in s)


def _wljust(s: str, w: int) -> str:
    return s + ' ' * max(0, w - _wlen(s))


def _wrjust(s: str, w: int) -> str:
    return ' ' * max(0, w - _wlen(s)) + s


# ────────────────────────────────────────────────────────────────────
# 출력
# ────────────────────────────────────────────────────────────────────

def print_result(df: pd.DataFrame, ts: datetime) -> None:
    # 컬럼 표시 너비 (터미널 기준, 한글 2칸)
    C = dict(no=3, iscd=8, name=18, price=10, chg=7, tamt=10,
             atrp=6, ret5=7, hiprox=6, vsurge=7, rsi=5, align=5, supply=6, score=7)
    SEP = '  '
    W   = sum(C.values()) + (len(C) - 1) * len(SEP)

    def row(*cells):
        return SEP.join(cells)

    print(f"\n{'='*W}")
    print(f"  KIS 국내주식 스크리너  |  기준시각: {ts.strftime('%Y-%m-%d %H:%M')}")
    print(f"  거래대금 ≥ {MIN_TRADE_AMOUNT/1e8:.0f}억  |  "
          f"시총 {MIN_MARKET_CAP/1e8:.0f}억~{MAX_MARKET_CAP/1e8:.0f}억  |  상위 {TOP_N}종목")
    print(f"  ATR 게이트 {ATR_GATE_MIN:.0%}~{ATR_GATE_MAX:.0%}  |  "
          f"점수 팩터(각 1/3, percentile rank): 거래량급증 · 5일수익률 · 20일고점근접")
    print(f"  정배열 보너스 +{W_MA_ALIGN_BONUS}  |  수급 가점 ×{W_SUPPLY} ({SUPPLY_DAYS}일)")
    print(f"{'='*W}")
    print(row(
        _wrjust('#',            C['no']),
        _wrjust('코드',         C['iscd']),
        _wljust('종목명',       C['name']),
        _wrjust('현재가',       C['price']),
        _wrjust('등락률',       C['chg']),
        _wrjust('거래대금(억)', C['tamt']),
        _wrjust('ATR%',         C['atrp']),
        _wrjust('5일%',         C['ret5']),
        _wrjust('고점%',        C['hiprox']),
        _wrjust('급증',         C['vsurge']),
        _wrjust('RSI',          C['rsi']),
        _wrjust('정배열',       C['align']),
        _wrjust('수급',         C['supply']),
        _wrjust('점수',         C['score']),
    ))
    print('-' * W)
    for i, r in df.iterrows():
        rsi_str     = f"{r['rsi14']:.1f}" if pd.notna(r.get('rsi14')) else 'N/A'
        align_str   = 'O' if r.get('ma_aligned') else 'X'
        if not r.get('supply_available', False):
            supply_str = '외-기-'   # 수급 데이터 없음 (중립)
        else:
            frgn_arrow = '▲' if r.get('foreign_net_5d', 0) > 0 else '▼'
            inst_arrow = '▲' if r.get('inst_net_5d',    0) > 0 else '▼'
            supply_str = f"외{frgn_arrow}기{inst_arrow}"
        print(row(
            _wrjust(str(i + 1),                          C['no']),
            _wrjust(r['iscd'],                           C['iscd']),
            _wljust(str(r['name']),                      C['name']),
            _wrjust(f"{int(r['price']):,}",              C['price']),
            _wrjust(f"{float(r['change_rate']):+.2f}%",  C['chg']),
            _wrjust(f"{r['trade_amount'] / 1e8:.1f}",    C['tamt']),
            _wrjust(f"{r['atr_pct'] * 100:.1f}",         C['atrp']),
            _wrjust(f"{r['return_5d'] * 100:+.1f}",      C['ret5']),
            _wrjust(f"{r['high_proximity'] * 100:.0f}",  C['hiprox']),
            _wrjust(f"{r['volume_surge']:.1f}x",         C['vsurge']),
            _wrjust(rsi_str,                             C['rsi']),
            _wrjust(align_str,                           C['align']),
            _wrjust(supply_str,                          C['supply']),
            _wrjust(f"{r['score']:.3f}",                 C['score']),
        ))
    print('=' * W)
    print()


# ────────────────────────────────────────────────────────────────────
# Main
# ────────────────────────────────────────────────────────────────────

def main():
    ts = datetime.now()

    # 인증
    logger.info("모의투자(VPS) 인증 중...")
    ka.auth(svr="vps")
    logger.info("인증 완료: %s", ka.getTREnv().my_url)

    # Stage 1: 유니버스 수집
    universe = fetch_universe()
    if universe.empty:
        logger.error("유니버스 수집 실패")
        return

    # Gate 1: 거래대금 + 시가총액 필터
    gated = apply_gate(universe)
    if gated.empty:
        logger.warning("게이트 통과 종목 없음")
        return

    # Stage 2: 지표 계산 + 점수화
    logger.info("일봉 조회 및 지표 계산 시작 (%d종목)...", len(gated))
    result = score_candidates(gated)
    if result.empty:
        logger.warning("점수화 후 종목 없음")
        return

    # 뉴스 수집 (상위 TOP_N 종목 대상)
    result = collect_news(result)

    # 출력
    print_result(result, ts)
    return result


# ── 필터 검증 테스트 (가짜 데이터, python screener_vps.py test) ─────────

def _run_tests() -> None:
    """시가총액 게이트(하한·상한) 경계값을 가짜 데이터로 검증. 실제 API 호출 없음."""
    print(f"\n{'='*64}\n  screener_vps.py 필터 검증\n{'='*64}")
    print(f"  MIN_MARKET_CAP={MIN_MARKET_CAP/1e8:.0f}억  MAX_MARKET_CAP={MAX_MARKET_CAP/1e8:.0f}억\n")

    print("─"*64)
    print("  [1] 시가총액 게이트 (하한 미만 / 구간 내 / 상한 초과 / 경계값)")

    fake_caps = {
        "A001": MIN_MARKET_CAP - 100_0000_0000,   # 하한 미만(900억) → 제외
        "B001": 5000_0000_0000,                    # 구간 내(5000억) → 통과
        "C001": MAX_MARKET_CAP + 100_0000_0000,   # 상한 초과(1.1조) → 제외
        "D001": MIN_MARKET_CAP,                    # 하한 경계(정확히 1000억) → 통과(>=)
        "E001": MAX_MARKET_CAP,                    # 상한 경계(정확히 1조) → 통과(<=)
    }
    fake_df = pd.DataFrame({
        "iscd":         list(fake_caps.keys()),
        "trade_amount": [200_0000_0000] * len(fake_caps),   # 전부 거래대금 필터는 통과
    })

    _orig_get_market_cap_won = globals()["get_market_cap_won"]
    _orig_api_delay          = globals()["API_DELAY"]
    globals()["get_market_cap_won"] = lambda iscd: fake_caps[iscd]
    globals()["API_DELAY"] = 0   # 테스트 중 딜레이 제거
    try:
        result = apply_gate(fake_df)
    finally:
        globals()["get_market_cap_won"] = _orig_get_market_cap_won
        globals()["API_DELAY"] = _orig_api_delay

    passed = set(result["iscd"])
    expect = {"B001", "D001", "E001"}
    ok = passed == expect
    print(f"  {'✅' if ok else '❌'} 통과 종목: {sorted(passed)}  (기대: {sorted(expect)})")
    print(f"      A001(하한미만 900억) 제외: {'✅' if 'A001' not in passed else '❌'}")
    print(f"      B001(구간내 5000억) 포함: {'✅' if 'B001' in passed else '❌'}")
    print(f"      C001(상한초과 1.1조) 제외: {'✅' if 'C001' not in passed else '❌'}")
    print(f"      D001(하한 경계 1000억, >=) 포함: {'✅' if 'D001' in passed else '❌'}")
    print(f"      E001(상한 경계 1조, <=) 포함: {'✅' if 'E001' in passed else '❌'}")

    print()
    print("="*64)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "test":
        _run_tests()
        raise SystemExit(0)
    main()
