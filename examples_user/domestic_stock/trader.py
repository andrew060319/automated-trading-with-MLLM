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
import sys
import time
from datetime import datetime
from pathlib import Path

import pandas as pd

sys.path.extend(["..",".",])
import kis_auth as ka
from domestic_stock_functions import inquire_balance, order_cash

logger = logging.getLogger(__name__)

# ── 진입 파라미터 (여기서만 조정) ────────────────────────────────────
DRY_RUN                  = False         # True: 계산만, False: 실제 주문
START_CAPITAL            = 10_000_000   # 기준 자본 (비중 계산용, 단위: 원)
MAX_WEIGHT_PER_STOCK     = 0.15         # 종목당 최대 비중
MAX_HOLDINGS             = 5            # 동시 보유 최대 종목 수
MAX_NEW_BUYS_PER_DAY     = 3            # 하루 신규 매수 최대 건수
MIN_SCORE                = 60           # LLM score 하한 (미만은 매수 제외)
RISK_FLAG_MULTIPLIER     = 0.5          # risk_flag 있으면 투자금 ×
LOW_CONFIDENCE_MULTIPLIER = 0.5         # confidence == 'low'이면 투자금 ×
ORDER_TYPE               = "01"         # "01": 시장가, "00": 지정가
API_DELAY                = 0.5          # 주문 간 딜레이 (초)

# VPS URL 식별자 — 모의투자 도메인에만 포함됨
_VPS_URL_MARKER = "openapivts"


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


# ── 비중 계산 ────────────────────────────────────────────────────────

def _calc_invest_amount(d: dict) -> tuple[float, float]:
    """
    진입 규칙에 따라 종목 투자금과 비중 배율을 계산.

    Returns:
        (invest_amount, weight_mult)
        weight_mult: risk/confidence 반영된 최종 배율
    """
    base       = START_CAPITAL * MAX_WEIGHT_PER_STOCK
    weight_mult = 1.0

    risk = str(d.get("risk_flag", "") or "").strip()
    if risk and risk.lower() != "none":
        weight_mult *= RISK_FLAG_MULTIPLIER
        logger.debug("%s: risk_flag='%s' → 비중 ×%.1f", d.get("code"), risk, RISK_FLAG_MULTIPLIER)

    if str(d.get("confidence", "")).lower() == "low":
        weight_mult *= LOW_CONFIDENCE_MULTIPLIER
        logger.debug("%s: confidence=low → 비중 ×%.1f", d.get("code"), LOW_CONFIDENCE_MULTIPLIER)

    return base * weight_mult, weight_mult


# ── 핵심 함수 ────────────────────────────────────────────────────────

def execute_buys(decisions: list[dict]) -> list[dict]:
    """
    LLM 판단 결과를 받아 진입 규칙에 따라 모의투자 매수 주문 실행.

    Args:
        decisions: llm_analyzer.analyze_candidates() 반환값

    Returns:
        실행(또는 dry-run 계산)한 주문 내역 list[dict]
    """
    # ── 1. 안전장치 확인 ─────────────────────────────────────────────
    _assert_vps()

    now      = datetime.now()
    date_str = now.strftime("%Y-%m-%d")
    ts_iso   = now.isoformat(timespec="seconds")
    trenv    = ka.getTREnv()

    mode_tag = "[DRY-RUN]" if DRY_RUN else "[LIVE]"
    logger.info("%s 트레이더 시작 | 계좌: %s-%s", mode_tag, trenv.my_acct, trenv.my_prod)

    # ── 2. 후보 필터링 ───────────────────────────────────────────────
    candidates = [
        d for d in decisions
        if d.get("direction") == "long" and int(d.get("score", 0)) >= MIN_SCORE
    ]
    candidates.sort(key=lambda d: int(d.get("score", 0)), reverse=True)
    logger.info("매수 후보: %d건 (direction=long & score≥%d)", len(candidates), MIN_SCORE)

    if not candidates:
        logger.info("매수 후보 없음 — 종료")
        return []

    # ── 3. 보유 종목 및 잔고 조회 (1회 호출로 둘 다 추출) ──────────
    df1, df2 = _fetch_balance()
    holdings = _holdings_from_df(df1)
    cash     = _cash_from_df(df2)
    logger.info("현재 보유: %d종목 %s | 주문가능 현금: %s원",
                len(holdings), sorted(holdings), f"{cash:,.0f}")

    current_holding_count = len(holdings)
    remaining_slots = MAX_HOLDINGS - current_holding_count
    if remaining_slots <= 0:
        logger.info("보유 종목 수(%d)가 MAX_HOLDINGS(%d) 도달 — 신규 매수 없음",
                    current_holding_count, MAX_HOLDINGS)
        return []

    # ── 4. 선정: 중복 제외 + 슬롯/일일 한도 적용 ──────────────────
    max_buys    = min(remaining_slots, MAX_NEW_BUYS_PER_DAY)
    to_buy: list[dict] = []
    for d in candidates:
        if len(to_buy) >= max_buys:
            break
        code = str(d.get("code", ""))
        if code in holdings:
            logger.info("  건너뜀(이미 보유): %s %s", code, d.get("name"))
            continue
        to_buy.append(d)

    logger.info("최종 매수 선정: %d건 (슬롯:%d, 일일한도:%d)",
                len(to_buy), remaining_slots, MAX_NEW_BUYS_PER_DAY)

    # ── 5. 종목별 주문 실행 ──────────────────────────────────────────
    executed: list[dict] = []

    for d in to_buy:
        code  = str(d.get("code", ""))
        name  = d.get("name", "")
        price = d.get("price_at_decision") or 0
        score = d.get("score", 0)

        if not price or float(price) <= 0:
            logger.warning("  %s %s: 현재가 없음 — 스킵", code, name)
            continue

        price = float(price)

        # 비중 계산
        invest_amt, weight_mult = _calc_invest_amount(d)
        qty = int(invest_amt / price)  # 내림

        if qty < 1:
            logger.info("  %s %s: 계산 수량 0주 (투자금 %.0f원 / %.0f원) — 스킵",
                        code, name, invest_amt, price)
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
                continue
            order_amt = qty * price

        logger.info(
            "%s 주문 예정 | %s(%s) | %d주 | 단가 %.0f원 | 투자금 %.0f원 | 비중배율 %.2f",
            mode_tag, name, code, qty, price, order_amt, weight_mult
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
            "비중배율":     weight_mult,
            "주문결과":     result_status,
            "KIS응답메시지": result_msg,
            # LLM 판단 참고
            "llm_score":          score,
            "llm_direction":      d.get("direction"),
            "llm_confidence":     d.get("confidence"),
            "llm_risk_flag":      d.get("risk_flag"),
            "dry_run":            DRY_RUN,
        }
        _save_order_log(log_record)

        executed.append(log_record)

    logger.info("%s 완료 | 주문 %d건", mode_tag, len(executed))
    return executed


# ── 직접 실행 ────────────────────────────────────────────────────────
if __name__ == "__main__":
    import os
    from pathlib import Path as _Path
    from dotenv import load_dotenv
    load_dotenv(_Path(__file__).parent / ".env")

    logging.basicConfig(level=logging.INFO, format="%(levelname)s - %(message)s")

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

    # 가격 정보 보완: decisions의 price_at_decision이 없으면 screener_df에서 주입
    _price_map = {str(r["iscd"]): float(r.get("price", 0) or 0)
                  for _, r in _df.iterrows()}
    for _d in _decisions:
        if not _d.get("price_at_decision"):
            _d["price_at_decision"] = _price_map.get(str(_d.get("code", "")), 0)

    logger.info(
        "\n%s\nDRY_RUN=%s | 분석 종목 %d건\n%s",
        "=" * 50, DRY_RUN, len(_decisions), "=" * 50
    )

    _orders = execute_buys(_decisions)

    print(f"\n{'='*50}")
    print(f"주문 내역 ({len(_orders)}건)")
    print(f"{'='*50}")
    for _o in _orders:
        print(f"  {_o['주문결과']:6s}  {_o['name']}({_o['code']})  "
              f"{_o['시도수량']}주 × {_o['가격']:,.0f}원 = {_o['투자금']:,.0f}원  "
              f"(배율:{_o['비중배율']:.2f}  score:{_o['llm_score']})")
