"""GDELT 2.0 DOC API: global coverage of four topics that move index futures and gold.

Four fixed queries, one request each, five seconds apart (GDELT asks for no more
than one request in five seconds). `daemons/gdelt_poller.py` returns `[]` when a
call fails, so an outage looks like a quiet quarter hour. Here a failed query
raises. The other queries still run, and their articles are kept: the poll
raises `PartialFetch` after all four have been asked.

GDELT answers a rate-limit refusal with a 200 and plain text, so a body that is
not JSON is a failed query. A query with no matches answers `{}`, which is zero
articles and not an error.

GDELT can also answer HTTP 429 to every request from one address, for hours. A
poll in which no query got an answer and at least one got 429 raises
`RateLimited`: a single time-out or 5xx among the refusals does not hide it.
`Backoff` then skips the polls that follow, so the recorder stops asking while it is refused: the wait
between requests is 15 minutes, then 30, 60, 120 and 240, and stays at 240. Each
skipped poll raises `SourceError`, so the recorder logs it as a failed poll.
GDELT is an optional source: a reader does not need it.
"""
from __future__ import annotations

import json
import math
import time
from datetime import datetime
from typing import Any, Callable, Dict, List, Tuple

from news.sources import (HttpStatusError, PartialFetch, RawItem, Source, SourceError,
                          collect)
from news.sources import http
from news.store import utc_now

NAME = "gdelt"
INTERVAL_S = 900
URL = "https://api.gdeltproject.org/api/v2/doc/doc"
SPACING_S = 5.0
MAXRECORDS = 100
BACKOFF_MAX_S = 4 * 3600
TOO_MANY_REQUESTS = 429
QUERIES = (
    '"Federal Reserve" OR FOMC',
    "tariff OR tariffs",
    '"gold price"',
    '"stock market" (selloff OR rally OR crash)',
)


class RateLimited(PartialFetch):
    """No query of a poll got an answer, and at least one got HTTP 429.

    The poll holds no items. A query that returned articles, none, or entries
    that were partly malformed was answered, so GDELT was not refusing it.
    """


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
    refusals = answered = 0
    for number, query in enumerate(QUERIES):
        if number:
            sleep(SPACING_S)
        try:
            found = _ask(query, timespan, get)
            answered += 1
        except PartialFetch as exc:
            found = exc.items
            failures.append(f"{query}: {exc}")
            answered += 1
        except SourceError as exc:
            found = []
            failures.append(f"{query}: {exc}")
            if isinstance(exc, HttpStatusError) and exc.status == TOO_MANY_REQUESTS:
                refusals += 1
        for item in found:
            seen.setdefault((item.url, item.headline), item)
    items = list(seen.values())
    if failures:
        raised = RateLimited if refusals and not answered else PartialFetch
        raise raised(
            items, f"{NAME}: {len(failures)} of {len(QUERIES)} queries failed; "
                   + " | ".join(failures))
    return items


class Backoff:
    """Wraps `fetch`: after a poll that `RateLimited`, skip some polls.

    The wait before the next request is `INTERVAL_S` after the first such poll,
    then double for each one that follows, up to `BACKOFF_MAX_S`. The recorder
    polls every `INTERVAL_S`, so the wait is a number of polls to skip, and no
    clock is read. A skipped poll makes no request and raises `SourceError`.

    Any poll that is not `RateLimited` ends the wait: a success, and also a
    failure of another kind, because GDELT then answered a query or did not
    answer with 429. A bug in the wrapped fetch propagates and leaves the count
    as it was.
    """

    def __init__(self, fetch: Callable[[datetime], List[RawItem]]):
        self._fetch = fetch
        self._refusals = 0
        self._skip = 0

    def __call__(self, since: datetime) -> List[RawItem]:
        if self._skip:
            minutes = self._skip * INTERVAL_S // 60
            self._skip -= 1
            raise SourceError(
                f"{NAME}: poll skipped, backing off after HTTP 429; "
                f"next request in {minutes} min")
        try:
            items = self._fetch(since)
        except RateLimited:
            self._refusals += 1
            wait_s = min(BACKOFF_MAX_S, INTERVAL_S * 2 ** min(self._refusals - 1, 16))
            self._skip = wait_s // INTERVAL_S - 1
            raise
        except SourceError:
            self._refusals = 0
            raise
        self._refusals = 0
        return items


SOURCES = (Source(NAME, INTERVAL_S, Backoff(fetch), optional=True),)
