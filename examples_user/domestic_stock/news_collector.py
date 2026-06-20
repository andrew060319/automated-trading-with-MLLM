"""
네이버 금융 종목별 뉴스 헤드라인 수집기
=========================================
URL: https://finance.naver.com/item/news_news.naver?code={code}&page={page}&clusterId=
구조: table.type5 > tr > td.title / td.info / td.date
"""

import logging
import time
from datetime import datetime, timedelta

import requests
from bs4 import BeautifulSoup

logger = logging.getLogger(__name__)

_BASE       = "https://finance.naver.com"
_NEWS_PATH  = "/item/news_news.naver"
_HEADERS    = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/120.0.0.0 Safari/537.36"
    ),
}
# 제목 말미에 붙는 기사 유형 태그 제거 대상
_TITLE_SUFFIXES = ("동영상기사", "포토기사")


def _parse_date(raw: str) -> datetime | None:
    """'2026.06.21 02:21' → datetime, 파싱 실패 시 None"""
    try:
        return datetime.strptime(raw.strip(), "%Y.%m.%d %H:%M")
    except ValueError:
        return None


def _fetch_page(stock_code: str, page: int) -> list[dict] | None:
    """
    한 페이지 뉴스 파싱.
    네트워크/파싱 오류 → None (상위에서 중단 판단)
    빈 페이지 → []
    """
    try:
        r = requests.get(
            _BASE + _NEWS_PATH,
            params={"code": stock_code, "page": page, "clusterId": ""},
            headers={
                **_HEADERS,
                "Referer": f"{_BASE}/item/news.naver?code={stock_code}",
            },
            timeout=10,
        )
        r.encoding = "euc-kr"
        r.raise_for_status()
    except requests.RequestException as exc:
        logger.warning("뉴스 요청 실패 (%s p%d): %s", stock_code, page, exc)
        return None

    try:
        soup  = BeautifulSoup(r.text, "html.parser")
        table = soup.find("table", class_="type5")
        if not table:
            return []

        items = []
        for row in table.find_all("tr"):
            title_td = row.find("td", class_="title")
            info_td  = row.find("td", class_="info")
            date_td  = row.find("td", class_="date")
            if not (title_td and info_td and date_td):
                continue

            a = title_td.find("a")
            if not a:
                continue

            title = a.get_text(strip=True)
            for suffix in _TITLE_SUFFIXES:
                if title.endswith(suffix):
                    title = title[: -len(suffix)].strip()

            href = a.get("href", "")
            items.append({
                "title":    title,
                "_raw_date": date_td.get_text(strip=True),
                "source":   info_td.get_text(strip=True),
                "url":      _BASE + href if href.startswith("/") else href,
            })
        return items

    except Exception as exc:
        logger.warning("뉴스 파싱 실패 (%s p%d): %s", stock_code, page, exc)
        return None


def get_stock_news(
    stock_code: str,
    max_items: int = 8,
    days: int = 3,
) -> list[dict]:
    """
    네이버 금융에서 종목 뉴스 헤드라인을 수집한다.

    Args:
        stock_code: 종목코드 (예: "000660")
        max_items:  최대 수집 건수
        days:       최근 N일 이내 기사만 수집

    Returns:
        최신순 정렬된 뉴스 dict 리스트.
        각 항목: {"title", "date" (YYYY-MM-DD HH:MM), "source", "url"}
        수집 불가 시 빈 리스트 [] 반환 (예외 없음)
    """
    cutoff      = datetime.now() - timedelta(days=days)
    results: list[dict] = []
    seen_titles: set[str] = set()

    for page in range(1, 21):  # 최대 20페이지
        items = _fetch_page(stock_code, page)

        if items is None:   # 네트워크/파싱 오류
            break
        if not items:       # 빈 페이지 → 더 이상 없음
            break

        reached_cutoff = False
        for item in items:
            dt = _parse_date(item["_raw_date"])
            if dt is None:
                logger.debug("날짜 파싱 실패: %s", item["_raw_date"])
                continue
            if dt < cutoff:
                reached_cutoff = True
                break   # 이 페이지 이후는 더 오래된 기사만 있음
            if item["title"] in seen_titles:
                continue
            seen_titles.add(item["title"])
            results.append({
                "title":  item["title"],
                "date":   dt.strftime("%Y-%m-%d %H:%M"),
                "source": item["source"],
                "url":    item["url"],
            })
            if len(results) >= max_items:
                return results

        if reached_cutoff:
            break

        time.sleep(0.5)

    return results


# ────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import unicodedata

    logging.basicConfig(level=logging.INFO, format="%(levelname)s - %(message)s")

    def _wlen(s: str) -> int:
        return sum(2 if unicodedata.east_asian_width(c) in ("W", "F") else 1 for c in s)

    def _wljust(s: str, w: int) -> str:
        return s + " " * max(0, w - _wlen(s))

    targets = [
        ("000660", "SK하이닉스"),
        ("005930", "삼성전자"),
        ("298040", "효성중공업"),
    ]

    for code, name in targets:
        print(f"\n{'='*80}")
        print(f"  {name} ({code})  —  최근 3일 뉴스 최대 8건")
        print(f"{'='*80}")
        news = get_stock_news(code, max_items=8, days=3)
        if not news:
            print("  수집된 뉴스 없음")
            continue
        print(f"  수집: {len(news)}건\n")
        for i, item in enumerate(news, 1):
            title_col = _wljust(item["title"], 46)
            print(f"  {i:>2}. {title_col}  {item['date']}  {item['source']}")
        print()
