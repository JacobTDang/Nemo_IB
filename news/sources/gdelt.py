"""GDELT 2.0 DOC API: global coverage of four topics that move index futures and gold.

Four fixed queries, one request each, five seconds apart (GDELT asks for no more
than one request in five seconds). `daemons/gdelt_poller.py` returns `[]` when a
call fails, so an outage looks like a quiet quarter hour. Here a failed query
raises. The other queries still run, and their articles are kept: the poll
raises `PartialFetch` after all four have been asked.

GDELT answers a rate-limit refusal with a 200 and plain text, so a body that is
not JSON is a failed query. A query with no matches answers `{}`, which is zero
articles and not an error.
"""
from __future__ import annotations

import json
import math
import time
from datetime import datetime
from typing import Any, Callable, Dict, List, Tuple

from news.sources import PartialFetch, RawItem, Source, SourceError, collect
from news.sources import http
from news.store import utc_now

NAME = "gdelt"
INTERVAL_S = 900
URL = "https://api.gdeltproject.org/api/v2/doc/doc"
SPACING_S = 5.0
MAXRECORDS = 100
QUERIES = (
    '"Federal Reserve" OR FOMC',
    "tariff OR tariffs",
    '"gold price"',
    '"stock market" (selloff OR rally OR crash)',
)


def _timespan(since: datetime, now: datetime) -> str:
    """How far back to ask: the time since the last poll, plus a margin."""
    minutes = max(15, math.ceil((now - since).total_seconds() / 60)) + 5
    return f"{minutes}min" if minutes <= 120 else f"{math.ceil(minutes / 60)}h"


def _article(entry: Any) -> RawItem:
    if not isinstance(entry, dict):
        raise TypeError("an article is not an object")
    title = entry.get("title")
    if not isinstance(title, str) or not title.strip():
        raise ValueError("an article has no title")
    url = entry.get("url")
    if not isinstance(url, str) or not url:
        raise ValueError(f"the article {title[:40]!r} has no url")
    return RawItem(source=NAME, headline=title.strip(), url=url,
                   published_raw=entry.get("seendate") or None)


def _ask(query: str, timespan: str, get: Callable[..., bytes]) -> List[RawItem]:
    body = get(URL, params={"query": query, "mode": "ArtList", "format": "json",
                            "timespan": timespan, "maxrecords": str(MAXRECORDS),
                            "sort": "DateDesc"},
               headers=http.headers())
    try:
        data = json.loads(body)
    except ValueError:
        raise SourceError("the response is not JSON") from None
    if not isinstance(data, dict):
        raise SourceError(f"expected an object, got {type(data).__name__}")
    articles = data.get("articles", [])
    if not isinstance(articles, list):
        raise SourceError("`articles` is not a list")
    return collect(articles, _article, what=NAME)


def fetch(since: datetime, *, get: Callable[..., bytes] = http.get,
          sleep: Callable[[float], None] = time.sleep,
          now: Callable[[], datetime] = utc_now) -> List[RawItem]:
    timespan = _timespan(since, now())
    seen: Dict[Tuple[str, str], RawItem] = {}
    failures: List[str] = []
    for number, query in enumerate(QUERIES):
        if number:
            sleep(SPACING_S)
        try:
            found = _ask(query, timespan, get)
        except PartialFetch as exc:
            found = exc.items
            failures.append(f"{query}: {exc}")
        except SourceError as exc:
            found = []
            failures.append(f"{query}: {exc}")
        for item in found:
            seen.setdefault((item.url, item.headline), item)
    items = list(seen.values())
    if failures:
        raise PartialFetch(
            items, f"{NAME}: {len(failures)} of {len(QUERIES)} queries failed; "
                   + " | ".join(failures))
    return items


SOURCES = (Source(NAME, INTERVAL_S, fetch, http.identity),)
