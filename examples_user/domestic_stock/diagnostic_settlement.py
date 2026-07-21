"""
diagnostic_settlement.py — "아침 매도로 자본 비우고 그 돈으로 매수" 설계 진단
================================================================================
목적: morning_execute.py는 매도를 먼저 체결한 뒤(2단계), 그 직후 trader.select_candidates()를
다시 호출해 "방금 매도로 빈 현금"을 매수 자본으로 쓴다고 가정한다. 이 스크립트는 그 가정이
실제로 성립하는지 — 즉 매도 직후 재조회한 잔고에 매도 대금이 즉시 반영되는지 — 를
관측하기 위한 1회성 진단 도구다.

배경 가설: 국내 주식은 매도 대금이 T+2 정산이다. trader._cash_from_df()가 쓰는
dnca_tot_amt(예수금총금액)에는 방금 낸 매도 대금이 즉시 반영되지 않을 수 있다.
그러면 morning_execute에서 슬롯은 비는데 매수 자본이 모자라 수량 축소/스킵이 일어날 수
있다. 다만 KIS 모의투자(VPS)가 실거래와 정산을 동일하게 흉내내는지는 실제로 관찰하기
전까지 알 수 없다 — 이 스크립트는 그 관찰을 위한 것이다.

이 스크립트는 진단 전용이다. 실주문·파일 수정·holding_state 변경을 전혀 하지 않고
잔고 조회(inquire_balance) 결과를 있는 그대로 덤프해서 사람이 눈으로 비교하게 해준다.
이 결과를 보고 trader.py의 cash 소스(_cash_from_df, 현재 dnca_tot_amt)를 바꿀지는
사람이 별도로 판단한다 — 이 스크립트 자체는 아무것도 바꾸지 않는다.

수동 관찰 절차 (이 스크립트가 자동으로 매도하지는 않음 — 안전을 위해 사람이 직접):
  1. 이 스크립트를 실행해 매도 전 잔고 스냅샷을 기록해둔다 (아래 출력 전체를 저장/캡처).
  2. KIS 모의투자 앱/HTS에서 보유 종목 중 하나를 소량(예: 1주) 수동으로 시장가 매도한다.
  3. 체결 확인 후 이 스크립트를 즉시 재실행한다.
  4. 두 스냅샷을 비교해 어느 필드가 매도 대금만큼 즉시 증가했는지 확인한다.
     - dnca_tot_amt(예수금총금액)가 즉시 증가하면 → 현재 trader.py의 가정이 맞다.
     - dnca_tot_amt는 그대로인데 prvs_rcdl_excc_amt(가수도정산금액) 등 다른 필드가
       증가하면 → trader._cash_from_df()가 잘못된 필드를 보고 있다는 뜻이므로
       cash 소스 교체를 검토해야 한다.

실행:
  python diagnostic_settlement.py    # 관측만, 실주문 없음, DRY_RUN 개념 자체가 없음(읽기 전용)
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

import pandas as pd

sys.path.extend(["..", "."])
import kis_auth as ka

from trader import _fetch_balance, _assert_vps

logging.basicConfig(level=logging.INFO, format="%(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

# ── df2(계좌요약)에서 "현금/예수금/주문가능/가용" 뉘앙스를 가진 필드 후보 ──
# KIS 공식 예제(examples_llm/domestic_stock/inquire_balance/chk_inquire_balance.py)의
# COLUMN_MAPPING에서 계좌요약(df2) 관련 필드만 추린 것. 여기 없는 필드가 응답에 나오면
# 아래 "매핑에 없는 컬럼"란에 원본 이름 그대로 표시되므로 놓치지 않는다.
_DF2_COLUMN_LABELS = {
    "dnca_tot_amt":         "예수금총금액",       # 현재 trader._cash_from_df()가 쓰는 필드
    "nxdy_excc_amt":        "익일정산금액",       # D+1 정산 예정 금액
    "prvs_rcdl_excc_amt":   "가수도정산금액",     # 당일 매도분 포함 가능성 있는 필드 (핵심 관찰 대상)
    "cma_evlu_amt":         "CMA평가금액",
    "bfdy_buy_amt":         "전일매수금액",
    "thdt_buy_amt":         "금일매수금액",
    "nxdy_auto_rdpt_amt":   "익일자동상환금액",
    "bfdy_sll_amt":         "전일매도금액",
    "thdt_sll_amt":         "금일매도금액",       # 오늘 매도 실행됐는지 확인용 (0이면 매도 반영 안 됨)
    "d2_auto_rdpt_amt":     "D+2자동상환금액",
    "bfdy_tlex_amt":        "전일제비용금액",
    "thdt_tlex_amt":        "금일제비용금액",
    "tot_loan_amt":         "총대출금액",
    "scts_evlu_amt":        "유가평가금액",
    "tot_evlu_amt":         "총평가금액",         # 현재 trader._total_valuation_from_df()가 쓰는 필드
    "nass_amt":             "순자산금액",
    "pchs_amt_smtl_amt":    "매입금액합계금액",
    "evlu_amt_smtl_amt":    "평가금액합계금액",
    "evlu_pfls_smtl_amt":   "평가손익합계금액",
    "bfdy_tot_asst_evlu_amt": "전일총자산평가금액",
    "asst_icdc_amt":        "자산증감액",
    "asst_icdc_erng_rt":    "자산증감수익율",
}

# 위 매핑 중, "현금/예수금/주문가능/가용" 뉘앙스로 좁힌 후보 (매도대금 반영 여부의
# 핵심 관찰 대상). 라벨에 아래 키워드가 하나라도 들어가면 후보로 표시한다.
_CASH_KEYWORDS = ("현금", "예수금", "주문가능", "가용", "정산", "가수도")


def _fmt_amt(val) -> str:
    """금액 문자열을 천단위 콤마로 포맷 (파싱 실패 시 원본 그대로)."""
    try:
        return f"{float(str(val).replace(',', '') or 0):,.0f}"
    except (TypeError, ValueError):
        return str(val)


def dump_balance() -> None:
    """inquire_balance 응답(df1: 보유종목, df2: 계좌요약) 전체를 사람이 보기 좋게 덤프."""
    df1, df2 = _fetch_balance()

    print(f"\n{'='*78}\n  잔고 진단 스냅샷 (읽기 전용 — 매도/매수 없음)\n{'='*78}")

    # ── df1: 보유종목별 상세 (주문가능수량 등 참고용) ──────────────────
    print("\n" + "─"*78)
    print("  [df1] 보유종목 상세 (전체 컬럼)")
    print("─"*78)
    if df1.empty:
        print("  보유 종목 없음")
    else:
        for _, row in df1.iterrows():
            code = row.get("pdno", "?")
            name = row.get("prdt_name", "?")
            print(f"\n  ▸ {name} ({code})")
            for col in df1.columns:
                print(f"      {col:24s} = {row[col]}")

    # ── df2: 계좌요약 전체 컬럼 원본 덤프 ────────────────────────────
    print("\n" + "─"*78)
    print("  [df2] 계좌요약 (전체 컬럼, 원본 값)")
    print("─"*78)
    if df2.empty:
        print("  계좌요약 응답 없음 (조회 실패)")
        return

    row2 = df2.iloc[0]
    for col in df2.columns:
        label = _DF2_COLUMN_LABELS.get(col, "(매핑에 없는 컬럼 — 원본 이름 그대로)")
        print(f"  {col:24s} {label:16s} = {row2[col]}")

    # ── 현금/예수금/주문가능/가용 뉘앙스 필드 후보만 추려서 비교 ──────
    print("\n" + "─"*78)
    print(f"  [현금성 필드 후보] 라벨에 {_CASH_KEYWORDS} 중 하나라도 포함된 필드")
    print("─"*78)
    candidates = [
        (col, label) for col, label in _DF2_COLUMN_LABELS.items()
        if col in df2.columns and any(k in label for k in _CASH_KEYWORDS)
    ]
    if not candidates:
        print("  후보 없음 (매핑/키워드를 벗어난 필드일 수 있음 — 위 전체 덤프를 직접 확인)")
    else:
        for col, label in candidates:
            val = row2[col]
            mark = "  ← 현재 trader._cash_from_df()가 이 필드 사용" if col == "dnca_tot_amt" else ""
            print(f"  {col:24s} {label:12s} = {_fmt_amt(val):>15s}원{mark}")

    print("\n" + "─"*78)
    print("  [금일 매도 반영 여부 참고] thdt_sll_amt(금일매도금액)")
    print("─"*78)
    thdt_sll = row2.get("thdt_sll_amt")
    print(f"  thdt_sll_amt = {_fmt_amt(thdt_sll)}원 "
          f"(0이면 아직 오늘 매도가 이 응답에 반영 안 된 것 — 위 수동 관찰 절차 참고)")

    print(f"\n{'='*78}")
    print("  이 스크립트는 관측만 합니다. cash 소스 교체 여부는 사람이 판단해서")
    print("  trader.py를 별도로 수정해야 합니다 (이 스크립트는 아무것도 바꾸지 않음).")
    print(f"{'='*78}\n")


if __name__ == "__main__":
    from dotenv import load_dotenv
    load_dotenv(Path(__file__).parent / ".env")

    logger.info("모의투자(VPS) 인증 중...")
    ka.auth(svr="vps")
    logger.info("인증 완료: %s", ka.getTREnv().my_url)

    _assert_vps()   # 실전 환경이면 여기서 즉시 예외 (읽기 전용 스크립트라도 안전장치 유지)

    dump_balance()
