"""EDGAR's current 8-K filings, every minute.

The Atom feed lists the newest filings across the whole market. `count=100` is
the most the endpoint serves; at about a hundred 8-Ks in a minute some would
fall between two polls, which a busy earnings morning can do. Each entry carries
a CIK and no ticker, so `tickers` stays empty and the CIK is in the headline.

A filing made by several companies is listed once for each of them, all under
one accession number. The id of an item is therefore the accession number and
the CIK. With the accession number alone the store would read each company as an
edit of the one before it, and write them all again on every poll.

SEC fair access needs a real contact address in the User-Agent, so a missing
`SEC_EMAIL` stops the source and names the variable.
"""
from __future__ import annotations

import re
from datetime import datetime
from typing import Any, Callable, List

from lxml import etree

from news.sources import RawItem, Source, SourceError, collect
from news.sources import http

NAME = "edgar_8k"
INTERVAL_S = 60
URL = "https://www.sec.gov/cgi-bin/browse-edgar"
PARAMS = {"action": "getcurrent", "type": "8-K", "owner": "include",
          "count": "100", "output": "atom"}
ATOM = "{http://www.w3.org/2005/Atom}"
# "8-K - COMPANY NAME (0001234567) (Filer)"
_TITLE = re.compile(r"^(?P<form>\S+) - (?P<company>.+?) \((?P<cik>\d{4,10})\)")


def _text(element: Any, tag: str) -> str:
    child = element.find(f"{ATOM}{tag}")
    return (child.text or "").strip() if child is not None else ""


def _entry(element: Any) -> RawItem:
    title = _text(element, "title")
    match = _TITLE.match(title)
    if not match:
        raise ValueError(f"the title {title[:60]!r} is not 'FORM - COMPANY (CIK)'")
    if not match["form"].startswith("8-K"):
        raise ValueError(f"the form {match['form']!r} is not an 8-K")
    source_id = _text(element, "id")
    if not source_id:
        raise ValueError(f"the entry {title[:60]!r} has no id")
    url = ""
    for link in element.findall(f"{ATOM}link"):
        if link.get("rel", "alternate") == "alternate" and link.get("href"):
            url = link.get("href")
            break
    return RawItem(source=NAME, source_id=f"{source_id}:cik={match['cik']}",
                   headline=title, url=url,
                   body=_text(element, "summary") or None,
                   published_raw=_text(element, "updated") or None)


def fetch(since: datetime, *,
          get: Callable[..., bytes] = http.get) -> List[RawItem]:
    """The newest 8-K filings. `since` is unused: the feed has no cursor."""
    body = get(URL, params=PARAMS, headers=http.sec_headers())
    parser = etree.XMLParser(resolve_entities=False, no_network=True,
                             load_dtd=False, huge_tree=False, recover=False)
    try:
        root = etree.fromstring(body, parser)
    except etree.XMLSyntaxError as exc:
        raise SourceError(f"{NAME}: the response is not XML ({exc.msg})") from None
    if root.tag != f"{ATOM}feed":
        raise SourceError(f"{NAME}: the response is not an Atom feed "
                          f"(root element {root.tag!r})")
    return collect(root.findall(f"{ATOM}entry"), _entry, what=NAME)


def check() -> None:
    http.identity()


SOURCES = (Source(NAME, INTERVAL_S, fetch, check, retry=True),)
