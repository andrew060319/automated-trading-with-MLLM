"""
outcome_checker.py — LLM 판단 적중률 채점 + A-B 베이스라인 비교
=================================================================
사용법:
    python outcome_checker.py           # 채점 + A-B 집계
    python outcome_checker.py summary   # A-B 집계만 출력
    python outcome_checker.py test      # 자체 검증
"""

from __future__ import annotations

import json
import logging
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd

sys.path.extend(["..", "."])
import kis_auth as ka
from domestic_stock_functions import (
    inquire_daily_itemchartprice,
    inquire_daily_indexchartprice,
)

logger = logging.getLogger(__name__)

# ── 경로 (테스트 시 전역 교체) ────────────────────────────────────────
_BASE    = Path(__file__).parent
_DEC_DIR = _BASE / "logs" / "decisions"
_OUT_DIR = _BASE / "logs" / "outcomes"

# ── 채점 파라미터 ─────────────────────────────────────────────────────
HOLDING_DAYS   = [1, 3, 5]   # d1 / d3 / d5
SCORING_WINDOW = 14          # 최근 N 캘린더일치 decisions 파일만 대상 (≒ 10 영업일)
KOSDAQ_CODE    = "1001"
API_DELAY      = 0.5         # API 호출 간 딜레이 (초)


# ── 날짜 유틸 ─────────────────────────────────────────────────────────

def _yyyymmdd(date_str: str) -> str:
    """'YYYY-MM-DD' → 'YYYYMMDD'."""
    return date_str.replace("-", "")


def _hyphen(yyyymmdd: str) -> str:
    """'YYYYMMDD' → 'YYYY-MM-DD'."""
    return f"{yyyymmdd[:4]}-{yyyymmdd[4:6]}-{yyyymmdd[6:8]}"


# ── 파일 I/O ──────────────────────────────────────────────────────────

def _load_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    records = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    records.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
    return records


def _append_jsonl(path: Path, record: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


# ── KIS API 래퍼 ─────────────────────────────────────────────────────

def _fetch_all_exits(code: str, dec_date: str, today: str) -> dict[int, tuple[str, float]]:
    """종목 일봉 한 번 조회 → {holding_day: (exit_date_yyyymmdd, close_price)}.

    미도래(데이터 부족) holding_day는 결과에 포함되지 않음.
    """
    try:
        # env_dv는 tr_id 분기에 실질 영향 없음(real/demo 동일 tr_id) — 실제 라우팅은
        # ka.auth(svr='vps')로 설정된 인증 도메인을 따른다. 이 스크립트는 항상 VPS로
        # 인증하므로(trader.py/seller.py/screener_vps.py와 동일 관례) "demo"로 명시.
        _, df2 = inquire_daily_itemchartprice(
            env_dv                 = "demo",
            fid_cond_mrkt_div_code = "J",
            fid_input_iscd         = code,
            fid_input_date_1       = _yyyymmdd(dec_date),
            fid_input_date_2       = _yyyymmdd(today),
            fid_period_div_code    = "D",
            fid_org_adj_prc        = "0",
        )
        if df2 is None or df2.empty or "stck_bsop_date" not in df2.columns:
            return {}
        df2 = df2.copy()
        df2["_d"] = df2["stck_bsop_date"].astype(str).str.strip()
        df2 = df2.sort_values("_d").reset_index(drop=True)
        after = df2[df2["_d"] > _yyyymmdd(dec_date)].reset_index(drop=True)
        result: dict[int, tuple[str, float]] = {}
        for hd in HOLDING_DAYS:
            if len(after) >= hd:
                row = after.iloc[hd - 1]
                result[hd] = (str(row["_d"]), float(row["stck_clpr"]))
        return result
    except Exception as e:
        logger.warning("종가 조회 실패 (%s %s): %s", code, dec_date, e)
        return {}


def _fetch_kosdaq_range(dec_date: str, today: str) -> tuple[float | None, dict[int, float]]:
    """코스닥 일봉 한 번 조회 → (판단일 종가, {holding_day: exit_close}).

    판단일이 비영업일이면 직전 영업일 종가를 사용.
    """
    dec_yyyymmdd = _yyyymmdd(dec_date)
    try:
        _, df2 = inquire_daily_indexchartprice(
            fid_cond_mrkt_div_code = "U",
            fid_input_iscd         = KOSDAQ_CODE,
            fid_input_date_1       = dec_yyyymmdd,
            fid_input_date_2       = _yyyymmdd(today),
            fid_period_div_code    = "D",
            env_dv                 = "demo",   # trader.py와 동일 관례 (실질 라우팅 영향 없음, 표기 통일)
            max_depth              = 1,
        )
        if df2 is None or df2.empty or "stck_bsop_date" not in df2.columns:
            return None, {}
        df2 = df2.copy()
        df2["_d"] = df2["stck_bsop_date"].astype(str).str.strip()
        df2 = df2.sort_values("_d").reset_index(drop=True)

        # 판단일 종가: 당일 or 직전 영업일 (비영업일 대비)
        dec_rows  = df2[df2["_d"] <= dec_yyyymmdd]
        price_dec = float(dec_rows.iloc[-1]["bstp_nmix_prpr"]) if not dec_rows.empty else None

        after = df2[df2["_d"] > dec_yyyymmdd].reset_index(drop=True)
        exits: dict[int, float] = {}
        for hd in HOLDING_DAYS:
            if len(after) >= hd:
                exits[hd] = float(after.iloc[hd - 1]["bstp_nmix_prpr"])
        return price_dec, exits
    except Exception as e:
        logger.warning("코스닥 지수 조회 실패 (%s): %s", dec_date, e)
        return None, {}


# ── 적중 판정 ─────────────────────────────────────────────────────────

def _is_correct(direction: str, excess_return: float,
                raw_return: float, atr_pct: float | None) -> bool:
    """방향 예측 적중 여부 (excess_return 기준).

    long   → excess_return > 0
    avoid  → excess_return < 0
    neutral → |raw_return| < 0.5 × atr_pct  (atr_pct 없으면 2% 고정)
    """
    if direction == "long":
        return excess_return > 0
    if direction == "avoid":
        return excess_return < 0
    if direction == "neutral":
        thr = 0.5 * atr_pct if (atr_pct and atr_pct > 0) else 0.02
        return abs(raw_return) < thr
    return False


# ── 채점 메인 ─────────────────────────────────────────────────────────

def run_outcome_check() -> dict:
    """최근 SCORING_WINDOW 캘린더일치 판단 파일을 스캔해 미채점 일차를 채점.

    각 종목당 API 호출 1회(전 holding_day 한 번에). KOSDAQ도 판단일당 1회.

    Returns:
        {"checked": int, "pending": int, "skipped_done": int}
    """
    today     = datetime.now()
    today_str = today.strftime("%Y-%m-%d")
    cutoff    = (today - timedelta(days=SCORING_WINDOW)).strftime("%Y-%m-%d")

    # 대상 파일: cutoff ≤ date < today
    target_dates: list[str] = []
    if _DEC_DIR.exists():
        for path in sorted(_DEC_DIR.glob("*.jsonl")):
            ds = path.stem
            if cutoff <= ds < today_str:
                target_dates.append(ds)

    if not target_dates:
        logger.info("채점 대상 파일 없음 (window: %s ~ %s)", cutoff, today_str)
        return {"checked": 0, "pending": 0, "skipped_done": 0}

    stats = {"checked": 0, "pending": 0, "skipped_done": 0}

    for dec_date in target_dates:
        decisions = _load_jsonl(_DEC_DIR / f"{dec_date}.jsonl")
        if not decisions:
            continue

        existing = _load_jsonl(_OUT_DIR / f"{dec_date}.jsonl")
        scored_keys: set[tuple] = {
            (o["decision_id"], o["holding_day"])
            for o in existing
            if "decision_id" in o and "holding_day" in o
        }

        pending = [
            d for d in decisions
            if not all((d.get("decision_id", ""), hd) in scored_keys for hd in HOLDING_DAYS)
        ]
        if not pending:
            stats["skipped_done"] += len(decisions)
            logger.debug("  %s: 전체 완료 — 스킵", dec_date)
            continue

        logger.info("채점 시작: %s (%d건 pending / %d건 전체)", dec_date, len(pending), len(decisions))

        # 코스닥 한 번 조회 (판단일당)
        kq_dec_price, kq_exits = _fetch_kosdaq_range(dec_date, today_str)
        if kq_dec_price is None:
            logger.warning("  코스닥 지수 없음 (%s) — raw_return fallback", dec_date)
        time.sleep(API_DELAY)

        for dec in pending:
            dec_id    = dec.get("decision_id", "")
            code      = dec.get("code", "")
            direction = dec.get("direction", "")
            price_dec = dec.get("price_at_decision")
            atr_pct   = dec.get("atr_pct")
            baseline  = dec.get("baseline_pick", False)
            llm_pick  = dec.get("llm_pick", False)

            if not code or not price_dec:
                continue
            price_dec = float(price_dec)

            # 종가 한 번 조회 (holding_day 전체)
            exit_map = _fetch_all_exits(code, dec_date, today_str)
            time.sleep(API_DELAY)

            for hd in HOLDING_DAYS:
                if (dec_id, hd) in scored_keys:
                    continue
                if hd not in exit_map:
                    stats["pending"] += 1
                    continue

                exit_yyyymmdd, exit_price = exit_map[hd]
                raw_return = (exit_price - price_dec) / price_dec

                kq_exit = kq_exits.get(hd)
                if kq_dec_price and kq_exit and kq_dec_price > 0:
                    kosdaq_return = (kq_exit - kq_dec_price) / kq_dec_price
                    excess_return = raw_return - kosdaq_return
                else:
                    kosdaq_return = None
                    excess_return = raw_return   # 벤치마크 없으면 raw 사용

                correct = _is_correct(direction, excess_return, raw_return, atr_pct)

                record = {
                    "decision_id":              dec_id,
                    "date":                     dec_date,
                    "code":                     code,
                    "name":                     dec.get("name", ""),
                    "direction":                direction,
                    "score":                    dec.get("score"),
                    "price_at_decision":        price_dec,
                    "atr_pct":                  atr_pct,
                    "baseline_pick":            baseline,
                    "llm_pick":                 llm_pick,
                    "holding_day":              hd,
                    "exit_date":                _hyphen(exit_yyyymmdd),
                    "exit_price":               exit_price,
                    "raw_return":               round(raw_return, 6),
                    "kosdaq_price_at_decision": kq_dec_price,
                    "kosdaq_price_at_exit":     kq_exit,
                    "kosdaq_return":            round(kosdaq_return, 6) if kosdaq_return is not None else None,
                    "excess_return":            round(excess_return, 6),
                    "correct":                  correct,
                    "scored_at":                datetime.now().isoformat(timespec="seconds"),
                }
                _append_jsonl(_OUT_DIR / f"{dec_date}.jsonl", record)
                scored_keys.add((dec_id, hd))
                stats["checked"] += 1
                logger.info(
                    "  %s(%s) d%d: exit=%.0f  raw=%+.2f%%  excess=%+.2f%%  correct=%s",
                    code, dec.get("name", ""), hd, exit_price,
                    raw_return * 100, excess_return * 100, correct,
                )

    logger.info("채점 완료 — checked=%d  pending=%d  skipped_done=%d",
                stats["checked"], stats["pending"], stats["skipped_done"])
    return stats


# ── A-B 집계 ──────────────────────────────────────────────────────────

def _group_stats(records: list[dict]) -> dict:
    out: dict = {}
    for hd in HOLDING_DAYS:
        sub      = [r for r in records if r.get("holding_day") == hd]
        excesses = [r["excess_return"] for r in sub if r.get("excess_return") is not None]
        corrects = [r["correct"]       for r in sub if r.get("correct")       is not None]
        out[f"d{hd}"] = {
            "avg_excess_return": round(sum(excesses) / len(excesses), 6) if excesses else None,
            "win_rate":          round(sum(corrects) / len(corrects), 4)  if corrects else None,
            "n":                 len(sub),
        }
    return out


def summarize_ab() -> dict:
    """전체 outcomes에서 LLM vs 베이스라인 비교 집계.

    Returns:
        {
          "computed_at": ...,
          "total_outcomes": int,
          "llm":      {"d1": {avg_excess_return, win_rate, n}, ...},
          "baseline": {...},
        }
    """
    all_records: list[dict] = []
    if _OUT_DIR.exists():
        for path in sorted(_OUT_DIR.glob("*.jsonl")):
            all_records.extend(_load_jsonl(path))

    if not all_records:
        logger.info("채점 데이터 없음 — A-B 집계 불가")
        return {}

    llm_grp  = [r for r in all_records if r.get("llm_pick")]
    base_grp = [r for r in all_records if r.get("baseline_pick")]

    summary = {
        "computed_at":    datetime.now().isoformat(timespec="seconds"),
        "total_outcomes": len(all_records),
        "llm":            _group_stats(llm_grp),
        "baseline":       _group_stats(base_grp),
    }

    _print_ab(summary)

    out_path = _BASE / "logs" / "ab_summary.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=2)
    logger.info("A-B 요약 저장: %s", out_path)

    return summary


def _print_ab(s: dict) -> None:
    def _pct(v):  return f"{v*100:+.2f}%" if v is not None else "  N/A"
    def _wr(v):   return f"{v*100:.1f}%"  if v is not None else "  N/A"

    print(f"\n{'='*64}")
    print("  A-B 비교 요약 — LLM 판단 vs 스크리너 단순 상위 N개 (베이스라인)")
    print(f"{'='*64}")
    print(f"  전체 채점 건수: {s.get('total_outcomes', 0)}")

    l_data = s.get("llm", {})
    b_data = s.get("baseline", {})

    for hd in HOLDING_DAYS:
        key  = f"d{hd}"
        l    = l_data.get(key, {})
        b    = b_data.get(key, {})
        le   = l.get("avg_excess_return")
        be   = b.get("avg_excess_return")
        diff = (le - be) if (le is not None and be is not None) else None

        print(f"\n  [{hd}영업일 후]")
        print(f"  {'그룹':<10}  {'초과수익률':>10}  {'승률':>8}  {'n':>5}")
        print(f"  {'─'*42}")
        print(f"  {'LLM':<10}  {_pct(le):>10}  {_wr(l.get('win_rate')):>8}  {l.get('n',0):>5}")
        print(f"  {'베이스라인':<10}  {_pct(be):>10}  {_wr(b.get('win_rate')):>8}  {b.get('n',0):>5}")
        if diff is not None:
            sign  = "+" if diff >= 0 else ""
            emoji = "✅" if diff > 0 else "❌"
            print(f"  → LLM 초과: {sign}{diff*100:.2f}%p  {emoji} {'LLM 우위' if diff > 0 else '베이스라인 우위'}")

    print(f"\n{'='*64}\n")


# ── 자체 검증 ─────────────────────────────────────────────────────────

def _run_tests() -> None:
    """채점 로직 + A-B 집계 검증. 실제 KIS API 호출 포함."""
    import shutil, tempfile

    print(f"\n{'='*64}\n  outcome_checker.py 검증\n{'='*64}")

    # ── [1] _is_correct 판정 로직 (API 없음) ─────────────────────
    print("\n─"*32)
    print("  [1] _is_correct 판정 (가짜 데이터)")
    cases = [
        ("long",    +0.02, +0.02, 0.05, True,  "long  + excess>0"),
        ("long",    -0.01, +0.01, 0.05, False, "long  + excess<0"),
        ("avoid",   -0.02, -0.02, 0.05, True,  "avoid + excess<0"),
        ("avoid",   +0.01, +0.01, 0.05, False, "avoid + excess>0"),
        ("neutral",  0.00, +0.01, 0.05, True,  "neutral + |raw|<0.5×atr"),
        ("neutral",  0.00, +0.04, 0.05, False, "neutral + |raw|>0.5×atr"),
    ]
    all_ok = True
    for direction, exc, raw, atr, expected, label in cases:
        result = _is_correct(direction, exc, raw, atr)
        ok = result == expected
        if not ok:
            all_ok = False
        print(f"  {'✅' if ok else '❌'}  {label}")
    print(f"  → {'모두 통과' if all_ok else '일부 실패'}")

    # ── [2] excess_return 계산 + A-B 집계 (가짜 데이터) ─────────
    print()
    print("─"*32)
    print("  [2] excess_return 계산 + A-B 집계 (가짜 outcomes)")

    fake = [
        {"holding_day": 1, "llm_pick": True,  "baseline_pick": True,  "excess_return": +0.030, "correct": True},
        {"holding_day": 1, "llm_pick": True,  "baseline_pick": True,  "excess_return": -0.010, "correct": False},
        {"holding_day": 1, "llm_pick": True,  "baseline_pick": False, "excess_return": +0.050, "correct": True},
        {"holding_day": 1, "llm_pick": False, "baseline_pick": True,  "excess_return": -0.020, "correct": False},
        {"holding_day": 3, "llm_pick": True,  "baseline_pick": True,  "excess_return": +0.020, "correct": True},
    ]
    llm_d1  = [r for r in fake if r["llm_pick"]      and r["holding_day"] == 1]
    base_d1 = [r for r in fake if r["baseline_pick"] and r["holding_day"] == 1]
    l_exc   = sum(r["excess_return"] for r in llm_d1) / len(llm_d1)
    b_exc   = sum(r["excess_return"] for r in base_d1) / len(base_d1)
    l_wr    = sum(r["correct"] for r in llm_d1) / len(llm_d1)
    b_wr    = sum(r["correct"] for r in base_d1) / len(base_d1)

    ok_l_exc = abs(l_exc - (0.030 - 0.010 + 0.050) / 3) < 1e-9
    ok_b_exc = abs(b_exc - (0.030 - 0.010 - 0.020) / 3) < 1e-9
    ok_l_wr  = abs(l_wr - 2/3) < 1e-9
    ok_b_wr  = abs(b_wr - 1/3) < 1e-9
    print(f"  LLM d1 avg excess:  {'✅' if ok_l_exc else '❌'}  {l_exc*100:+.2f}%  "
          f"(기대: {(0.030-0.010+0.050)/3*100:+.2f}%)")
    print(f"  베이스 d1 avg excess:{'✅' if ok_b_exc else '❌'}  {b_exc*100:+.2f}%  "
          f"(기대: {(0.030-0.010-0.020)/3*100:+.2f}%)")
    print(f"  LLM d1 승률:        {'✅' if ok_l_wr else '❌'}  {l_wr*100:.1f}%  (기대: 66.7%)")
    print(f"  베이스 d1 승률:      {'✅' if ok_b_wr else '❌'}  {b_wr*100:.1f}%  (기대: 33.3%)")

    # ── [3] 실제 KIS API — 종가 + 코스닥 조회 ───────────────────
    print()
    print("─"*32)
    print("  [3] 실제 KIS API — 종가 + 코스닥 조회")

    from dotenv import load_dotenv
    load_dotenv(Path(__file__).parent / ".env")
    ka.auth(svr="vps")

    # 5 영업일 전 날짜 (주말 제외)
    d = datetime.now()
    cnt = 0
    while cnt < 5:
        d -= timedelta(days=1)
        if d.weekday() < 5:
            cnt += 1
    test_dec_date = d.strftime("%Y-%m-%d")
    today_str     = datetime.now().strftime("%Y-%m-%d")
    print(f"  테스트 판단일: {test_dec_date}  (오늘: {today_str})")

    exits_005930 = _fetch_all_exits("005930", test_dec_date, today_str)
    time.sleep(API_DELAY)
    ok_stock = bool(exits_005930)
    print(f"  삼성전자(005930) exits: {exits_005930}")
    print(f"  종가 조회: {'✅' if ok_stock else '⚠️ 데이터 없음'}")

    kq_dec, kq_exits = _fetch_kosdaq_range(test_dec_date, today_str)
    time.sleep(API_DELAY)
    ok_kq = kq_dec is not None
    print(f"  코스닥 판단일 종가: {kq_dec}  exits: {kq_exits}")
    print(f"  코스닥 조회: {'✅' if ok_kq else '⚠️ 실패 — raw_return fallback 사용'}")

    # excess_return 계산 확인 (삼성전자 d1 기준)
    if ok_stock and 1 in exits_005930:
        fake_entry = exits_005930[1][1] * 0.98   # 가짜 진입가
        _, exit_p  = exits_005930[1]
        raw_r      = (exit_p - fake_entry) / fake_entry
        kq_r       = ((kq_exits.get(1, 0) - kq_dec) / kq_dec) if (ok_kq and 1 in kq_exits) else None
        exc_r      = (raw_r - kq_r) if kq_r is not None else raw_r
        print(f"  삼성전자 d1: raw={raw_r*100:+.2f}%  "
              f"kosdaq={kq_r*100:+.2f}%" if kq_r else f"  삼성전자 d1: raw={raw_r*100:+.2f}%", end="")
        print(f"  excess={exc_r*100:+.2f}%  correct={_is_correct('long', exc_r, raw_r, 0.05)}")

    # ── [4] 전체 파이프라인 (임시 디렉터리) ─────────────────────
    print()
    print("─"*32)
    print("  [4] 전체 파이프라인 — 가짜 decisions → outcomes → A-B 집계")

    if not ok_stock:
        print("  ⚠️  종가 데이터 없음 — 파이프라인 테스트 스킵")
    else:
        global _DEC_DIR, _OUT_DIR
        tmpdir   = Path(tempfile.mkdtemp())
        orig_dec = _DEC_DIR
        orig_out = _OUT_DIR
        try:
            _DEC_DIR = tmpdir / "decisions"
            _OUT_DIR = tmpdir / "outcomes"
            _DEC_DIR.mkdir()

            # 판단일 종가로 진입가 역산 (d1보다 2% 낮은 척)
            _, d1_exit = exits_005930[1]
            fake_entry = round(d1_exit * 0.98)

            fake_decisions = [
                {
                    "decision_id":       f"{test_dec_date}_005930_test",
                    "date":              test_dec_date,
                    "code":              "005930",
                    "name":              "삼성전자",
                    "direction":         "long",
                    "score":             75,
                    "price_at_decision": fake_entry,
                    "atr_pct":           0.05,
                    "baseline_pick":     True,
                    "llm_pick":          True,
                },
                {
                    "decision_id":       f"{test_dec_date}_035420_test",
                    "date":              test_dec_date,
                    "code":              "035420",
                    "name":              "NAVER",
                    "direction":         "neutral",
                    "score":             50,
                    "price_at_decision": 200000,
                    "atr_pct":           0.04,
                    "baseline_pick":     True,
                    "llm_pick":          False,
                },
                {
                    "decision_id":       f"{test_dec_date}_035720_test",
                    "date":              test_dec_date,
                    "code":              "035720",
                    "name":              "카카오",
                    "direction":         "avoid",
                    "score":             35,
                    "price_at_decision": 50000,
                    "atr_pct":           0.06,
                    "baseline_pick":     False,
                    "llm_pick":          True,
                },
            ]

            dec_path = _DEC_DIR / f"{test_dec_date}.jsonl"
            with dec_path.open("w", encoding="utf-8") as fh:
                for dec in fake_decisions:
                    fh.write(json.dumps(dec, ensure_ascii=False) + "\n")

            print(f"  가짜 decisions: {dec_path.name} ({len(fake_decisions)}건)")

            result = run_outcome_check()
            print(f"  채점 결과: checked={result['checked']}  pending={result['pending']}")

            outcomes = _load_jsonl(_OUT_DIR / f"{test_dec_date}.jsonl")
            print(f"  outcomes 저장: {len(outcomes)}건")
            for o in outcomes[:3]:
                print(f"    {o['code']}({o['name']}) d{o['holding_day']}: "
                      f"raw={o['raw_return']*100:+.2f}%  "
                      f"excess={o['excess_return']*100:+.2f}%  "
                      f"correct={o['correct']}")

            ok_pipe = result["checked"] > 0
            print(f"  채점 파이프라인: {'✅' if ok_pipe else '⚠️ 채점 없음'}")

            ab = summarize_ab()
            ok_ab = "llm" in ab and "baseline" in ab
            print(f"  A-B 집계: {'✅' if ok_ab else '❌'}")

        finally:
            _DEC_DIR = orig_dec
            _OUT_DIR = orig_out
            shutil.rmtree(tmpdir, ignore_errors=True)

    print()
    print("="*64)


# ── 직접 실행 ─────────────────────────────────────────────────────────
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s - %(message)s")

    if len(sys.argv) > 1 and sys.argv[1] == "test":
        _run_tests()
        raise SystemExit(0)

    if len(sys.argv) > 1 and sys.argv[1] == "summary":
        from dotenv import load_dotenv
        load_dotenv(Path(__file__).parent / ".env")
        ka.auth(svr="vps")
        summarize_ab()
        raise SystemExit(0)

    # 기본: 채점 + A-B 집계
    from dotenv import load_dotenv
    load_dotenv(Path(__file__).parent / ".env")
    ka.auth(svr="vps")

    _stats = run_outcome_check()
    print(f"\n채점: checked={_stats['checked']}  pending={_stats['pending']}")

    summarize_ab()
