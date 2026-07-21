"""
LLM Analyzer — 스크리너 결과를 Claude API로 매수 관점 분석
===========================================================
사용 전 .env 파일(이 파일과 같은 디렉터리)에
ANTHROPIC_API_KEY=<your-key> 를 설정하세요.
"""

from __future__ import annotations

import json
import logging
import re
from datetime import datetime

import anthropic
import pandas as pd
from pathlib import Path

from dotenv import load_dotenv

load_dotenv(Path(__file__).parent / ".env")  # 이 파일 옆 .env 고정 로드

logger = logging.getLogger(__name__)

# ── 설정 ─────────────────────────────────────────────────────────────
MODEL          = "claude-sonnet-5"
MAX_TOKENS     = 32768 
PROMPT_VERSION = "v1"    # SYSTEM_PROMPT 수정 시 올림
NEWS_MAX_ITEMS = 5       # 종목당 뉴스 최대 전달 건수

# ── 시스템 프롬프트 ───────────────────────────────────────────────────
SYSTEM_PROMPT = """\
당신은 한국 주식 단기 트레이딩 전문가입니다.
스크리너에서 선별된 종목들의 데이터를 보고 매수 관점에서 분석합니다.

[촉매 추측 금지]
제공된 뉴스에 없는 촉매나 재료를 추측하거나 지어내지 마라. 종목명·업종만 보고 학습된 기억으로 테마·호재를 만들어내지 마라. 뉴스가 없거나 제공된 뉴스가 실질적 주가 재료가 아니면 news_catalyst=no. theme도 뉴스에서 실제 반복 확인되는 경우만 명시, 아니면 none.

[판단 절차 — bear_case 우선 검토]
각 종목을 다음 절차로 판단하라:
1. 먼저 이 종목을 사지 말아야 할 이유(bear_case)를 1-2문장으로 작성하라.
2. 제공된 데이터(뉴스·지표·차트)만으로 그 이유를 구체적으로 반박할 수 있는 경우에만 direction=long. 반박이 '그래도 모멘텀이 강하다' 수준의 일반론이면 기각 실패로 간주하고 neutral 또는 avoid.
3. long 비율에 목표는 없다. 전부 avoid여도 무방하다.

[bear_case 절차 보정]
bear_case를 먼저 쓰되, 돌파 전략에서 "강한 거래량 동반 돌파가 진행 중"은
정당한 반박 근거다("그냥 모멘텀이 강하다"는 일반론과 구분하라 —
구체적 돌파 증거(어느 저항을, 얼마의 거래량으로 뚫었는지)가 데이터에 있으면
유효한 반박으로 인정). 돌파 증거가 데이터로 확인되지 않으면 neutral/avoid.

[판단 기준 — 돌파(breakout) 추종 관점]
이 종목이 "저항을 뚫고 신고가권으로 진입하며 추세를 이어갈" 후보인지 판단하라.
우선순위: 가격·거래량 행동(1순위) > 추세 지표(2순위) > 수급·뉴스(보조).
지표가 서로 충돌하면 가격/거래량 행동을 우선한다.

1순위 — 가격·거래량 행동:
- 장대양봉(+5%↑·거래량 2배↑)으로 저항 돌파, 이후 돌파 가격대 유지 또는 추가 상승
- 기간 고점 돌파 또는 고점 근접(신고가권)에서의 강세
- 거래량 급증이 가격 상승을 동반하는지(수반 없는 급증은 신뢰도 낮음)
- 주의: 돌파 없이 하락·눌림 중인 종목은 이 전략 대상이 아니다(neutral/avoid).
  "싸 보인다"는 이유로 long 하지 마라.

2순위 — 추세 지표:
- MACD 골든크로스, 이동평균 정배열(MA5>MA20>MA60) = 추세 지속 신호
- RSI: 과매수(70↑)라도 거래량 동반 돌파면 추세 지속으로 본다(돌파주는 과매수가
  정상). 다만 거래량 없이 RSI만 극단(80↑)이고 가격이 정체면 과열 경계.

보조 — 수급·뉴스:
- 외국인·기관 5일 순매수(양수=매집) = 돌파 신뢰도 가점
- 뉴스: 돌파를 뒷받침하는 실질 재료인지 단순 소음인지. 촉매 추측 금지(기존 규칙 유지).



반드시 아래 JSON 배열만 출력하세요 (코드블록·설명 텍스트 없이 순수 JSON):
[
  {
    "code": "종목코드",
    "name": "종목명",
    "bear_case": "사지 말아야 할 이유 1-2문장",
    "direction": "long | neutral | avoid",
    "score": 0-100 정수,
    "momentum_strength": "strong | moderate | weak",
    "confidence": "high | medium | low",
    "reason": "bear_case를 구체적으로 반박한 근거 (long인 경우), 또는 매수 기각 근거 (neutral/avoid)",
    "news_catalyst": "yes | no",
    "theme": "주도테마명 또는 none",
    "risk_flag": "추격위험 | 악재 | 거래량부족 | none"
  }
]"""


# ── 헬퍼 ─────────────────────────────────────────────────────────────

def format_price_flow(candles: list[dict]) -> str:
    """
    일봉 리스트(과거→최신)를 가격 흐름 표로 변환.
    최근 10거래일만 표시하며, 거래량은 전체 캔들 평균 대비 배수로 나타낸다.
    등락율 +5% 이상이고 거래량 2배 이상이면 '← 장대양봉' 표시.
    """
    if not candles:
        return "  (일봉 데이터 없음)"

    vols    = [float(c.get("acml_vol", 0) or 0) for c in candles]
    vol_avg = sum(vols) / len(vols) if vols else 1.0

    tail  = candles[-10:]   # 가장 최근 10거래일
    lines = ["  날짜           종가        등락율    거래량(배수)"]
    lines.append("  " + "─" * 50)

    for c in tail:
        date      = str(c.get("stck_bsop_date", ""))
        close     = float(c.get("stck_clpr",    0) or 0)
        chg       = float(c.get("prdy_ctrt",    0) or 0)
        vol       = float(c.get("acml_vol",     0) or 0)
        vol_ratio = vol / vol_avg if vol_avg > 0 else 0.0

        flag = " ← 장대양봉" if (chg >= 5.0 and vol_ratio >= 2.0) else ""
        lines.append(
            f"  {date}   {int(close):>9,}원   {chg:+6.2f}%   {vol_ratio:4.1f}배{flag}"
        )

    return "\n".join(lines)


def detect_chart_pattern(candles: list[dict]) -> str:
    """
    일봉 리스트(과거→최신)에서 주요 차트 패턴을 감지해 문자열로 반환.
    - 기간 고점 대비 현재가 위치
    - 장대양봉 이후 눌림 재상승 패턴
    - 최근 5일 추세 방향
    """
    if not candles:
        return "  (데이터 없음)"

    closes = [float(c.get("stck_clpr", 0) or 0) for c in candles]
    highs  = [float(c.get("stck_hgpr", 0) or 0) for c in candles]
    vols   = [float(c.get("acml_vol",  0) or 0) for c in candles]

    period_high = max(highs) if highs else 0
    current     = closes[-1] if closes else 0
    vol_avg     = sum(vols) / len(vols) if vols else 1.0

    # 현재가 vs 기간 고점
    if period_high > 0:
        gap = (current - period_high) / period_high * 100
        if gap >= -3:
            pos = f"기간 고점 근처 ({gap:+.1f}%)"
        elif gap >= -10:
            pos = f"기간 고점 대비 눌림 ({gap:+.1f}%)"
        else:
            pos = f"기간 고점 대비 큰 폭 하락 ({gap:+.1f}%)"
    else:
        pos = "고가 정보 없음"

    # 장대양봉 이후 눌림·재상승 감지 (가장 최근 한 건)
    pattern = ""
    for i, c in enumerate(candles):
        chg = float(c.get("prdy_ctrt", 0) or 0)
        vol = float(c.get("acml_vol",  0) or 0)
        if chg >= 5.0 and vol >= vol_avg * 2.0:
            date_str = str(c.get("stck_bsop_date", ""))
            tail     = candles[i + 1:]
            if not tail:
                pattern = f"마지막 캔들이 장대양봉 ({date_str}), 이후 캔들 없음"
            else:
                gbody_close = float(c.get("stck_clpr", 0) or 0)
                after_lows  = [float(t.get("stck_lwpr", 0) or 0) for t in tail]
                after_close = float(tail[-1].get("stck_clpr", 0) or 0)
                pullback    = any(l < gbody_close * 0.97 for l in after_lows)
                recovery    = after_close >= gbody_close * 0.97

                if pullback and recovery:
                    pattern = f"장대양봉({date_str}) 후 눌림 재상승 패턴"
                elif not pullback:
                    pattern = f"장대양봉({date_str}) 후 가격 유지 (눌림 없음)"
                else:
                    pattern = f"장대양봉({date_str}) 후 하락 중 (미회복)"
            break

    # 최근 5일 방향
    recent = closes[-5:] if len(closes) >= 5 else closes
    if len(recent) >= 2 and recent[0] > 0:
        pct = (recent[-1] - recent[0]) / recent[0] * 100
        if pct > 3:
            trend = f"최근 5일 상승 ({pct:+.1f}%)"
        elif pct < -3:
            trend = f"최근 5일 하락 ({pct:+.1f}%)"
        else:
            trend = f"최근 5일 횡보 ({pct:+.1f}%)"
    else:
        trend = "추세 판단 불가"

    parts = [f"  · 가격 위치: {pos}", f"  · 추세:     {trend}"]
    if pattern:
        parts.append(f"  · 패턴:     {pattern}")
    return "\n".join(parts)


def build_analysis_input(df: pd.DataFrame) -> str:
    """
    스크리너 결과 DataFrame을 LLM에 전달할 멀티-블록 텍스트로 변환.
    각 종목의 기술 지표·수급·차트 흐름·뉴스를 한 블록으로 정리한다.
    """
    sep    = "─" * 60
    blocks: list[str] = []

    for rank, (_, r) in enumerate(df.iterrows(), start=1):
        iscd = r.get("iscd",  "")
        name = r.get("name",  "")
        candles: list[dict] = r.get("daily_candles", []) or []
        news:    list[dict] = r.get("news",          []) or []

        def _f(key, default=0.0) -> float:
            try:
                return float(r.get(key, default) or default)
            except (TypeError, ValueError):
                return default

        def _i(key, default=0) -> int:
            try:
                return int(float(r.get(key, default) or default))
            except (TypeError, ValueError):
                return default

        macd_cross_val = r.get("macd_cross", "none")
        if macd_cross_val == "golden":
            cross_str = "골든크로스"
        elif macd_cross_val == "dead":
            cross_str = "데드크로스"
        else:
            cross_str = "없음"

        # 수급 블록: 데이터 가용 여부에 따라 명확히 구분
        if r.get("supply_available", False):
            supply_block = (
                f"  외국인 순매수: {_i('foreign_net_5d'):,}주"
                f"  {'▲매수우위' if _f('foreign_net_5d') > 0 else '▼매도우위'}\n"
                f"  기관   순매수: {_i('inst_net_5d'):,}주"
                f"  {'▲매수우위' if _f('inst_net_5d') > 0 else '▼매도우위'}\n"
                f"  수급스코어  : {_f('supply_score'):.3f}"
            )
        else:
            supply_block = (
                "  외국인 순매수: 데이터 없음\n"
                "  기관   순매수: 데이터 없음\n"
                "  수급스코어  : 0.000 (중립, 데이터 미수집)"
            )

        # ATR: 절대값 + 비율(%) 병기
        atr_val     = _f("atr")
        atr_pct_val = _f("atr_pct")
        atr_str = (
            f"{atr_val:.2f}원 ({atr_pct_val * 100:.1f}%)"
            if atr_pct_val > 0 else f"{atr_val:.2f}원"
        )

        block = (
            f"[{rank:>2}위] {name} ({iscd})  종합스코어: {_f('score'):.3f}\n"
            f"  현재가   : {_i('price'):,}원  등락율: {_f('change_rate'):+.2f}%\n"
            f"  거래대금 : {_f('trade_amount')/1e8:.1f}억  시가총액: {_f('market_cap')/1e8:.0f}억\n"
            "\n"
            "[기술 지표]\n"
            f"  ATR       : {atr_str}\n"
            f"  거래량서지: {_f('volume_surge'):.2f}\n"
            f"  RSI14     : {_f('rsi14'):.1f}\n"
            f"  MACD      : {_f('macd'):.3f}  시그널: {_f('macd_signal'):.3f}"
            f"  히스토그램: {_f('macd_hist'):.3f}  크로스: {cross_str}\n"
            f"  이동평균  : MA5={_i('ma5'):,}  MA20={_i('ma20'):,}"
            f"  MA60={_i('ma60'):,}  정배열={'예' if r.get('ma_aligned', False) else '아니오'}\n"
            f"  MA20대비  : {r.get('price_vs_ma20', 'unknown')}\n"
            "\n"
            "[수급 (5일)]\n"
            + supply_block
        )

        block += f"\n\n[차트 흐름 (최근 {min(len(candles), 10)}거래일)]\n"
        block += format_price_flow(candles)
        block += "\n\n[차트 패턴]\n"
        block += detect_chart_pattern(candles)

        news_head = news[:NEWS_MAX_ITEMS]
        if news_head:
            block += f"\n\n[최근 뉴스 ({len(news_head)}건)]"
            for n in news_head:
                block += (
                    f"\n  · [{n.get('date', '')[:10]}] "
                    f"{n.get('title', '')}  ({n.get('source', '')})"
                )
        else:
            block += "\n\n[최근 뉴스] 수집된 뉴스 없음"

        blocks.append(block)

    return f"\n{sep}\n".join(blocks) + "\n"


def _save_llm_raw(raw: str, ts_iso: str) -> str:
    """LLM 응답 원문을 logs/llm_raw/{timestamp}.txt 에 저장. 저장 경로 반환."""
    raw_dir  = Path(__file__).parent / "logs" / "llm_raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    raw_path = raw_dir / f"{ts_iso.replace(':', '-')}.txt"
    raw_path.write_text(raw, encoding="utf-8")
    return str(raw_path)


def _safe_int_score(raw) -> int:
    """LLM score 방어적 캐스팅. None/문자열("72.5")/정수 모두 안전하게 처리."""
    try:
        return int(float(raw or 0))
    except (TypeError, ValueError):
        return 0


def save_decision_log(decisions: list[dict], screener_df: pd.DataFrame) -> str:
    """
    LLM 판단 결과를 JSONL 로그로 저장. 적중률 측정 토대용.

    Args:
        decisions:   analyze_candidates() 반환값 (종목별 LLM 판단 list)
        screener_df: 스크리너 DataFrame (가격·지표 스냅샷 참조)

    Returns:
        저장된 파일 경로 (str)
    """
    now      = datetime.now()
    date_str = now.strftime("%Y-%m-%d")
    time_str = now.strftime("%H%M%S")
    ts_iso   = now.isoformat(timespec="seconds")

    log_dir = Path(__file__).parent / "logs" / "decisions"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f"{date_str}.jsonl"

    # ── A-B 베이스라인 상수 (trader.py MAX_NEW_BUYS_PER_DAY / MIN_SCORE와 동기화) ──
    N_BASELINE    = 3    # 스크리너 점수 상위 N개 = "LLM 없이 샀을 종목"
    LLM_SCORE_MIN = 60   # llm_pick 판정 기준 (trader.py MIN_SCORE 와 동일)

    # screener_df를 code(=iscd) → row dict 로 인덱싱
    screener_map: dict[str, dict] = {}
    for _, row in screener_df.iterrows():
        iscd = str(row.get("iscd", ""))
        if iscd:
            screener_map[iscd] = row.to_dict()

    # 베이스라인: 스크리너 점수 내림차순 상위 N개 코드
    _scored = sorted(
        ((str(row.get("iscd", "")), float(row.get("score", 0) or 0))
         for _, row in screener_df.iterrows() if row.get("iscd")),
        key=lambda x: x[1], reverse=True,
    )
    baseline_codes: set[str] = {code for code, _ in _scored[:N_BASELINE]}

    lines_written = 0
    with log_path.open("a", encoding="utf-8") as f:
        for d in decisions:
            code = str(d.get("code", ""))
            snap = screener_map.get(code, {})

            price = snap.get("price")
            if not price or float(price) == 0:
                logger.warning("price_at_decision 없음 — 그래도 저장 (%s)", code)

            record = {
                "decision_id": f"{date_str}_{code}_{time_str}",
                "timestamp":   ts_iso,
                "date":        date_str,
                # 재현성
                "prompt_version": PROMPT_VERSION,
                "model":          MODEL,
                # 종목 기본
                "code":  code,
                "name":  d.get("name", snap.get("name", "")),
                # 가격 (수익률 측정 기준)
                "price_at_decision": float(price) if price else None,
                # LLM 판단
                "bear_case":         d.get("bear_case"),
                "direction":         d.get("direction"),
                "score":             d.get("score"),
                "momentum_strength": d.get("momentum_strength"),
                "confidence":        d.get("confidence"),
                "reason":            d.get("reason"),
                "news_catalyst":     d.get("news_catalyst"),
                "theme":             d.get("theme"),
                "risk_flag":         d.get("risk_flag"),
                # A-B 베이스라인 플래그
                "baseline_pick": code in baseline_codes,
                "llm_pick":      (d.get("direction") == "long"
                                  and _safe_int_score(d.get("score")) >= LLM_SCORE_MIN),
                # 스크리너 지표 스냅샷
                "atr_pct":        float(snap["atr_pct"])        if snap.get("atr_pct")        is not None else None,
                "rsi":            float(snap["rsi14"])           if snap.get("rsi14")          is not None else None,
                "ma_aligned":     bool(snap["ma_aligned"])       if snap.get("ma_aligned")     is not None else None,
                "volume_surge":   float(snap["volume_surge"])    if snap.get("volume_surge")   is not None else None,
                "screener_score": float(snap["score"])           if snap.get("score")          is not None else None,
                "return_5d":      float(snap["return_5d"])       if snap.get("return_5d")      is not None else None,
                "high_proximity": float(snap["high_proximity"])  if snap.get("high_proximity") is not None else None,
            }
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
            lines_written += 1

    logger.info("판단 로그 저장: %s (%d줄, baseline=%s)",
                log_path, lines_written, sorted(baseline_codes))
    return str(log_path)


def _parse_json_response(text: str) -> list[dict]:
    """응답 텍스트에서 JSON 배열 추출 (코드 펜스 및 앞뒤 텍스트 제거).

    1차: 전체 JSON 배열 파싱.
    2차(1차 실패 시): 정규식으로 개별 {...} 객체를 건져 부분 복구.
    완전 실패 시 ValueError 발생 — 호출부에서 raw 저장 후 처리.
    """
    # 코드 펜스 제거
    text = re.sub(r"```(?:json)?\s*", "", text)
    text = re.sub(r"```\s*", "", text)

    # 1차: 전체 배열 파싱
    start = text.find("[")
    end   = text.rfind("]")
    if start != -1 and end != -1 and end > start:
        try:
            return json.loads(text[start:end + 1])
        except json.JSONDecodeError:
            pass  # 2차로 진행

    # 2차: 개별 객체 정규식 복구 (중첩 없는 flat JSON 객체 대상)
    recovered: list[dict] = []
    for m in re.finditer(r"\{[^{}]+\}", text, re.DOTALL):
        try:
            obj = json.loads(m.group())
            if isinstance(obj, dict) and obj.get("code"):
                recovered.append(obj)
        except json.JSONDecodeError:
            continue

    if recovered:
        logger.warning("JSON 배열 파싱 실패 — %d개 객체 부분 복구", len(recovered))
        return recovered

    raise ValueError(f"응답에서 JSON 배열을 찾을 수 없음: {text[:300]!r}")


def analyze_candidates(df: pd.DataFrame) -> list[dict]:
    """
    스크리너 결과 DataFrame을 Claude API로 분석해 종목별 매매 판단을 반환한다.

    Args:
        df: screener_vps.py의 score_candidates() + collect_news() 결과

    Returns:
        종목별 분석 dict 리스트. 각 항목:
          bear_case         - 매수 반대 근거 1-2문장 (LLM이 먼저 작성)
          direction         - "long" | "neutral" | "avoid"
          score             - 0-100 정수
          momentum_strength - "strong" | "moderate" | "weak"
          confidence        - "high" | "medium" | "low"
          reason            - bear_case 반박 근거(long) 또는 기각 근거(neutral/avoid)
          news_catalyst     - "yes" | "no"
          theme             - 주도테마명 또는 "none"
          risk_flag         - "추격위험" | "악재" | "거래량부족" | "none"
    """
    if df.empty:
        logger.warning("분석할 종목이 없음")
        return []

    user_content = "다음 스크리너 통과 종목들을 분석해주세요:\n\n" + build_analysis_input(df)
    logger.info("LLM 분석 시작 (종목 수: %d, 모델: %s, 프롬프트: %s)",
                len(df), MODEL, PROMPT_VERSION)

    client = anthropic.Anthropic()  # ANTHROPIC_API_KEY 환경변수 자동 참조

    try:
        with client.messages.stream(
            model=MODEL,
            max_tokens=MAX_TOKENS,
            thinking={"type": "adaptive"},
            system=SYSTEM_PROMPT,
            messages=[{"role": "user", "content": user_content}],
        ) as stream:
            final = stream.get_final_message()

        if final.stop_reason == "max_tokens":
            logger.warning(
                "응답이 max_tokens(%d)에서 잘렸습니다. MAX_TOKENS를 늘리세요.",
                MAX_TOKENS,
            )

        raw = next((b.text for b in final.content if b.type == "text"), "")
        if not raw:
            logger.error("LLM이 텍스트 블록을 반환하지 않음")
            return []

        try:
            results = _parse_json_response(raw)
        except (ValueError, json.JSONDecodeError) as e:
            ts_iso   = datetime.now().isoformat(timespec="seconds")
            raw_path = _save_llm_raw(raw, ts_iso)
            logger.error("응답 파싱 실패 — raw 저장: %s | 오류: %s", raw_path, e)
            return []

        logger.info("LLM 분석 완료: %d건", len(results))
        save_decision_log(results, df)
        return results

    except anthropic.APIError as e:
        logger.error("Anthropic API 오류: %s", e)
        raise


# ── 실행: 스크리너 → LLM 분석 ─────────────────────────────────────────
if __name__ == "__main__":
    import os

    logging.basicConfig(level=logging.INFO, format="%(levelname)s - %(message)s")

    if not os.environ.get("ANTHROPIC_API_KEY"):
        print("⚠  ANTHROPIC_API_KEY 미설정")
        print("   examples_user/domestic_stock/.env 에 다음 줄 추가 후 재실행:")
        print("   ANTHROPIC_API_KEY=your-key-here")
        raise SystemExit(1)

    print("스크리너 실행 중 (실제 KIS API)...")
    from screener_vps import main as run_screener
    _real_df = run_screener()

    if _real_df is None or _real_df.empty:
        print("스크리너 결과 없음 — 종료")
        raise SystemExit(0)

    print(f"\nLLM 분석 시작 ({len(_real_df)}종목)...")
    _results = analyze_candidates(_real_df)
    print(f"\n분석 결과 ({len(_results)}건) — raw dict\n")
    for _r in _results:
        print(_r)
        print()
