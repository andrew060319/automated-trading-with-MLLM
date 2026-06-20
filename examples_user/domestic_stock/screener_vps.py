"""
KIS 국내주식 스크리너 - 모의투자(VPS)
======================================
Stage 1: 거래대금 상위 + 거래량 급증 종목 수집 → 중복 제거
Gate  1: 거래대금 / 시가총액 하한선 필터, 관리·정지 종목 제외
Stage 2: 일봉 60일 기반 ATR(14) / MA5·20·60 / RSI(14) / MACD(12/26/9) 계산
         → 3지표 가중합 + 이평선 정배열 보너스 점수화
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
)

# ═══════════════════════════════════════════════════════════════════
#  파라미터 상수 (여기서만 바꾸면 됩니다)
# ═══════════════════════════════════════════════════════════════════

# ── 1단 게이트 필터 ──────────────────────────────────────────────
MIN_TRADE_AMOUNT  = 100_0000_0000    # 거래대금 하한선 (원): 100억
MIN_MARKET_CAP    = 3000_0000_0000   # 시가총액 하한선 (원): 3000억

# ── 2단 랭킹 가중치 (합계 = 1.0) ────────────────────────────────
W_CHANGE_RATE     = 0.30             # 등락률 가중치
W_ATR             = 0.40             # ATR(변동성) 가중치
W_VOLUME_SURGE    = 0.30             # 거래량 급증률 가중치

# ── 기술 지표 ────────────────────────────────────────────────────
ATR_PERIOD        = 14               # ATR 계산 기간 (영업일)
CANDLE_LOOKBACK   = 120              # 일봉 조회 캘린더 일수 (영업일 60+ 확보용)

# ── 이평선 정배열 보너스 ─────────────────────────────────────────
W_MA_ALIGN_BONUS  = 0.1              # 정배열(MA5>MA20>MA60) 시 기존 score에 가산

# ── 출력 ─────────────────────────────────────────────────────────
TOP_N             = 20               # 최종 후보 수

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


def _with_retry(fn, *args, **kwargs):
    """EGW00201(초당 거래건수 초과) 발생 시 재시도"""
    for attempt in range(API_RETRY):
        result = fn(*args, **kwargs)
        # 빈 DataFrame이면 rate limit일 수 있으므로 재시도
        if result is None or (hasattr(result, 'empty') and result.empty):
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
    df = df[df['market_cap'] >= MIN_MARKET_CAP].copy()
    logger.info("시가총액 필터: %d → %d종목 (하한 %.0f억)", before, len(df), MIN_MARKET_CAP / 1e8)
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


def minmax(s: pd.Series) -> pd.Series:
    """Min-max 정규화 (0~1)"""
    lo, hi = s.min(), s.max()
    if hi == lo:
        return pd.Series(0.5, index=s.index)
    return (s - lo) / (hi - lo)


def score_candidates(df: pd.DataFrame) -> pd.DataFrame:
    """일봉 지표 계산 후 가중합 + 이평선 정배열 보너스 점수화"""
    today    = datetime.today()
    date_end = today.strftime("%Y%m%d")
    date_st  = (today - timedelta(days=CANDLE_LOOKBACK)).strftime("%Y%m%d")

    atrs, vsurges = [], []
    ma5s, ma20s, ma60s = [], [], []
    rsi14s = []
    macds, macd_signals, macd_hists, macd_crosses = [], [], [], []

    def _append_nan():
        atrs.append(float('nan'));    vsurges.append(float('nan'))
        ma5s.append(float('nan'));    ma20s.append(float('nan'));   ma60s.append(float('nan'))
        rsi14s.append(float('nan'))
        macds.append(float('nan'));   macd_signals.append(float('nan'))
        macd_hists.append(float('nan')); macd_crosses.append('none')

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
            ma5s.append(calc_ma(close, 5))
            ma20s.append(calc_ma(close, 20))
            ma60s.append(calc_ma(close, 60))
            rsi14s.append(calc_rsi(close))
            m, ms, mh, mc = calc_macd(close)
            macds.append(m); macd_signals.append(ms)
            macd_hists.append(mh); macd_crosses.append(mc)

        except Exception as e:
            logger.warning("일봉 오류 (%s): %s", iscd, e)
            _append_nan()

    df = df.copy()
    df['atr']          = atrs
    df['volume_surge'] = vsurges
    df['ma5']          = ma5s
    df['ma20']         = ma20s
    df['ma60']         = ma60s
    df['rsi14']        = rsi14s
    df['macd']         = macds
    df['macd_signal']  = macd_signals
    df['macd_hist']    = macd_hists
    df['macd_cross']   = macd_crosses

    df = df.dropna(subset=['atr', 'volume_surge']).reset_index(drop=True)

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

    df['score'] = (
        W_CHANGE_RATE  * minmax(df['change_rate'].clip(lower=0)) +
        W_ATR          * minmax(df['atr']) +
        W_VOLUME_SURGE * minmax(df['volume_surge']) +
        df['ma_aligned'].astype(float) * W_MA_ALIGN_BONUS
    )
    return df.sort_values('score', ascending=False).head(TOP_N).reset_index(drop=True)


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
    C = dict(no=3, iscd=8, name=20, price=10, chg=8,
             tamt=12, mktcap=10, atr=9, vsurge=8, rsi=6, align=6, score=6)
    SEP = '  '
    W   = sum(C.values()) + (len(C) - 1) * len(SEP)  # 128

    def row(*cells):
        return SEP.join(cells)

    print(f"\n{'='*W}")
    print(f"  KIS 국내주식 스크리너  |  기준시각: {ts.strftime('%Y-%m-%d %H:%M')}")
    print(f"  거래대금 ≥ {MIN_TRADE_AMOUNT/1e8:.0f}억  |  시총 ≥ {MIN_MARKET_CAP/1e8:.0f}억  |  상위 {TOP_N}종목")
    print(f"  가중치: 등락률 {W_CHANGE_RATE:.0%} / ATR {W_ATR:.0%} / 거래량급증 {W_VOLUME_SURGE:.0%}  "
          f"|  정배열 보너스 +{W_MA_ALIGN_BONUS}")
    print(f"{'='*W}")
    print(row(
        _wrjust('#',            C['no']),
        _wrjust('코드',         C['iscd']),
        _wljust('종목명',       C['name']),
        _wrjust('현재가',       C['price']),
        _wrjust('등락률',       C['chg']),
        _wrjust('거래대금(억)', C['tamt']),
        _wrjust('시총(억)',     C['mktcap']),
        _wrjust('ATR',          C['atr']),
        _wrjust('급증배율',     C['vsurge']),
        _wrjust('RSI',          C['rsi']),
        _wrjust('정배열',       C['align']),
        _wrjust('점수',         C['score']),
    ))
    print('-' * W)
    for i, r in df.iterrows():
        mktcap_eok = r.get('market_cap', 0) / 1e8
        rsi_str    = f"{r['rsi14']:.1f}" if pd.notna(r.get('rsi14')) else 'N/A'
        align_str  = 'O' if r.get('ma_aligned') else 'X'
        print(row(
            _wrjust(str(i + 1),                          C['no']),
            _wrjust(r['iscd'],                           C['iscd']),
            _wljust(str(r['name']),                      C['name']),
            _wrjust(f"{int(r['price']):,}",              C['price']),
            _wrjust(f"{float(r['change_rate']):+.2f}%",  C['chg']),
            _wrjust(f"{r['trade_amount'] / 1e8:.1f}",    C['tamt']),
            _wrjust(f"{mktcap_eok:.0f}",                 C['mktcap']),
            _wrjust(f"{r['atr']:.1f}",                   C['atr']),
            _wrjust(f"{r['volume_surge']:.2f}x",         C['vsurge']),
            _wrjust(rsi_str,                             C['rsi']),
            _wrjust(align_str,                           C['align']),
            _wrjust(f"{r['score']:.4f}",                 C['score']),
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

    # 출력
    print_result(result, ts)


if __name__ == "__main__":
    main()
