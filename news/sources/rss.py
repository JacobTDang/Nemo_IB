"""RSS and Atom feeds that move index futures: the Federal Reserve and the White House.

Each feed is its own source, `rss:<slug>`, with its own run log and coverage, so
a dead feed fails only itself.

The list is a Python module, not YAML: the image has no YAML parser. Feeds were
checked with one GET each on 2026-12-15:

- Federal Reserve press releases, from `daemons/rss_feeds.yaml`: answers.
- Treasury press releases, from `daemons/rss_feeds.yaml`: `home.treasury.gov/rss/press`
  answers 404 and the site has no feed link, so it is not here.
- White House: the old `/briefing-room/feed/` answers 404; the briefings and
  statements feed answers.

The SEC 8-K feed is `edgar_8k`, and company investor-relations feeds are not
market-wide news.

Bodies are parsed from bytes with `lxml`, with entities and network access off.
"""
from __future__ import annotations

import functools
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Callable, List, Optional

from lxml import etree

from news.sources import RawItem, Source, SourceError, collect
from news.sources import http

INTERVAL_S = 60
MAX_BODY_CHARS = 20000
ATOM = "{http://www.w3.org/2005/Atom}"


@dataclass(frozen=True)
class Feed:
    slug: str
    url: str

    @property
    def name(self) -> str:
        return f"rss:{self.slug}"


FEEDS = (
    Feed("fed-press", "https://www.federalreserve.gov/feeds/press_all.xml"),
    Feed("whitehouse-briefing", "https://www.whitehouse.gov/briefings-statements/feed/"),
)


def _parser() -> "etree.XMLParser":
    return etree.XMLParser(resolve_entities=False, no_network=True,
                           load_dtd=False, huge_tree=False, recover=False)


def _text(element: Any, tag: str) -> Optional[str]:
    child = element.find(tag)
    if child is None or child.text is None:
        return None
    return child.text.strip() or None


def _entry(name: str, element: Any) -> RawItem:
    atom = element.tag == f"{ATOM}entry"
    p = ATOM if atom else ""
    headline = _text(element, f"{p}title")
    if not headline:
        raise ValueError("an entry has no title")
    if atom:
        url = ""
        for link in element.findall(f"{ATOM}link"):
            if link.get("rel", "alternate") == "alternate" and link.get("href"):
                url = link.get("href")
                break
        source_id = _text(element, f"{ATOM}id")
        published = _text(element, f"{ATOM}published") or _text(element, f"{ATOM}updated")
        body = _text(element, f"{ATOM}summary")
    else:
        url = _text(element, "link") or ""
        source_id = _text(element, "guid") or url or None
        published = _text(element, "pubDate")
        body = _text(element, "description")
    return RawItem(source=name, source_id=source_id, headline=headline, url=url,
                   body=body[:MAX_BODY_CHARS] if body else None,
                   published_raw=published)


def parse(name: str, body: bytes) -> List[RawItem]:
    try:
        root = etree.fromstring(body, _parser())
    except etree.XMLSyntaxError as exc:
        raise SourceError(f"{name}: the response is not XML ({exc.msg})") from None
    if root.tag == "rss":
        entries = root.findall("./channel/item")
    elif root.tag == f"{ATOM}feed":
        entries = root.findall(f"{ATOM}entry")
    else:
        raise SourceError(f"{name}: the response is not an RSS or Atom feed "
                          f"(root element {root.tag!r})")
    return collect(entries, functools.partial(_entry, name), what=name)


def fetch(since: datetime, *, feed: Feed,
          get: Callable[..., bytes] = http.get) -> List[RawItem]:
    """The feed's current entries. `since` is unused: a feed has no cursor."""
    return parse(feed.name, get(feed.url, headers=http.headers()))


SOURCES = tuple(
    Source(feed.name, INTERVAL_S, functools.partial(fetch, feed=feed), retry=True)
    for feed in FEEDS)
