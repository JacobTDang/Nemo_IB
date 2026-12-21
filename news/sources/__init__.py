"""Source adapters: one module per source, one interface.

`fetch(since)` returns the items a source shows now, and raises on any HTTP or
parse failure. It never returns `[]` for a failed call: an empty list is "the
source said nothing", and the record must be able to tell that from "the source
could not be read".

A fetch that read the response but found some entries malformed raises
`PartialFetch`. It carries the entries that were fine, so the recorder keeps
them and still logs the poll as failed.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Any, Callable, FrozenSet, Iterable, List, Sequence

from news.store import RawItem

__all__ = ["RawItem", "Source", "SourceError", "HttpStatusError", "PartialFetch",
           "collect", "all_sources", "optional_names"]


class SourceError(RuntimeError):
    """A source could not be read. The message names the source, not a secret."""


class HttpStatusError(SourceError):
    """A server answered with a status other than 200. `status` holds it."""

    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status


class PartialFetch(SourceError):
    """Some entries parsed and some did not. `items` holds the ones that did."""

    def __init__(self, items: Sequence[RawItem], message: str):
        super().__init__(message)
        self.items: List[RawItem] = list(items)


@dataclass(frozen=True)
class Source:
    """A named source polled every `interval_s` seconds.

    `check` raises when a credential the source needs is missing, so the
    recorder refuses to start instead of failing every poll.

    An `optional` source is one a reader can do without. While only optional
    sources are stale, `/health` and the recorder's `--health` check stay
    healthy and say "degraded". A stale source that is not optional is a fault.

    `retry` lets the recorder ask once more, a few seconds later in the same
    poll, when a request fails. It is for a `fetch` that is one request and
    returns what the source shows now, so asking twice is the same as asking late.
    """

    name: str
    interval_s: int
    fetch: Callable[[datetime], List[RawItem]]
    check: Callable[[], None] = lambda: None
    optional: bool = False
    retry: bool = False


def collect(entries: Iterable[Any], parse: Callable[[Any], RawItem], *,
            what: str) -> List[RawItem]:
    """Parse each entry. Raise `PartialFetch` if any entry is malformed.

    `parse` signals a bad entry with `ValueError`, `KeyError` or `TypeError`.
    Any other exception is a bug and propagates.
    """
    entries = list(entries)
    items: List[RawItem] = []
    errors: List[str] = []
    for number, entry in enumerate(entries, start=1):
        try:
            items.append(parse(entry))
        except (ValueError, KeyError, TypeError) as exc:
            errors.append(f"entry {number}: {type(exc).__name__}: {exc}")
    if errors:
        raise PartialFetch(
            items,
            f"{len(errors)} of {len(entries)} {what} entries are malformed; "
            f"first: {errors[0]}")
    return items


def all_sources() -> List[Source]:
    """Every source the recorder polls."""
    from news.sources import edgar_8k, finnhub_general, gdelt, rss

    return [*finnhub_general.SOURCES, *rss.SOURCES, *edgar_8k.SOURCES,
            *gdelt.SOURCES]


def optional_names() -> FrozenSet[str]:
    """The names of the sources that are optional."""
    return frozenset(s.name for s in all_sources() if s.optional)
