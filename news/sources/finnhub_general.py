"""Finnhub's general market news, every minute.

`GET /news?category=general` returns about a hundred recent items from many
outlets. The key travels in the `X-Finnhub-Token` header, so it is never in a
URL, an error or a log line.
"""
from __future__ import annotations

import json
from datetime import datetime
from typing import Any, Callable, List

from news.sources import RawItem, Source, SourceError, collect
from news.sources import http
from tools.news_agregator.finnhub_utils import get_api_key

NAME = "finnhub_general"
INTERVAL_S = 60
URL = "https://finnhub.io/api/v1/news"


def _parse(entry: Any) -> RawItem:
    if not isinstance(entry, dict):
        raise TypeError("an item is not an object")
    headline = entry.get("headline")
    if not isinstance(headline, str) or not headline.strip():
        raise ValueError("an item has no headline")
    if entry.get("id") in (None, ""):
        raise ValueError(f"item {headline[:40]!r} has no id")
    published = entry.get("datetime")
    if published is not None and (isinstance(published, bool)
                                  or not isinstance(published, (int, float))):
        raise ValueError(f"item {entry['id']} has a datetime that is not a number")
    related = str(entry.get("related") or "")
    return RawItem(
        source=NAME,
        source_id=str(entry["id"]),
        headline=headline.strip(),
        url=str(entry.get("url") or ""),
        body=(entry.get("summary") or None),
        tickers=[t.strip() for t in related.split(",") if t.strip()],
        published_raw=None if published is None else str(int(published)),
    )


def fetch(since: datetime, *,
          get: Callable[..., bytes] = http.get) -> List[RawItem]:
    """The latest general news. `since` is unused: the endpoint has no cursor."""
    key = get_api_key().reveal()
    body = get(URL, params={"category": "general"},
               headers={"X-Finnhub-Token": key,
                        "User-Agent": "Nemo news-recorder"})
    try:
        entries = json.loads(body)
    except ValueError:
        raise SourceError(f"{NAME}: the response is not JSON") from None
    if not isinstance(entries, list):
        raise SourceError(
            f"{NAME}: expected a list of items, got {type(entries).__name__}")
    return collect(entries, _parse, what=NAME)


def check() -> None:
    get_api_key()


SOURCES = (Source(NAME, INTERVAL_S, fetch, check, retry=True),)
