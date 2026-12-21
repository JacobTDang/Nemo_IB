"""The source interface: one fetch call that raises on any failure.

A daemon that swallows a failed fetch and returns [] makes an outage look like
a quiet hour. These adapters raise instead, and a poll that saw only some of
its entries raises `PartialFetch`, which carries the good ones so they are kept.
"""
from __future__ import annotations

import httpx
import pytest

from news.sources import (HttpStatusError, PartialFetch, SourceError, all_sources,
                          collect, optional_names)
from news.sources import http
from news.store import RawItem


def transport(handler):
    return httpx.MockTransport(handler)


def test_get_returns_the_body_of_a_200():
    seen = {}

    def handler(request):
        seen["url"] = str(request.url)
        seen["agent"] = request.headers.get("user-agent")
        return httpx.Response(200, content=b"<rss/>")

    body = http.get("https://example.com/feed.xml", params={"a": "b"},
                    headers={"User-Agent": "Nemo test"},
                    transport=transport(handler))
    assert body == b"<rss/>"
    assert seen["url"] == "https://example.com/feed.xml?a=b"
    assert seen["agent"] == "Nemo test"


@pytest.mark.parametrize("status", [301 + 99, 403, 429, 500, 503])
def test_a_status_other_than_200_raises_and_names_it(status):
    with pytest.raises(SourceError, match=f"HTTP {status}") as raised:
        http.get("https://example.com/feed.xml?token=SECRET",
                 transport=transport(lambda r: httpx.Response(status)))
    assert "example.com/feed.xml" in str(raised.value)
    assert "SECRET" not in str(raised.value), "a query string can hold a key"


@pytest.mark.parametrize("status", [403, 429, 500])
def test_a_refusal_carries_its_status_code(status):
    with pytest.raises(HttpStatusError) as raised:
        http.get("https://example.com/feed.xml",
                 transport=transport(lambda r: httpx.Response(status)))
    assert raised.value.status == status
    assert isinstance(raised.value, SourceError)


def test_a_transport_error_raises_without_the_exception_text():
    def handler(request):
        raise httpx.ConnectError("could not connect to https://x/?token=SECRET")

    with pytest.raises(SourceError, match="ConnectError") as raised:
        http.get("https://example.com/feed.xml", transport=transport(handler))
    assert "SECRET" not in str(raised.value)


def test_a_timeout_raises():
    def handler(request):
        raise httpx.ReadTimeout("slow")

    with pytest.raises(SourceError, match="ReadTimeout"):
        http.get("https://example.com/feed.xml", transport=transport(handler))


def test_a_redirect_is_followed():
    def handler(request):
        if request.url.path == "/old":
            return httpx.Response(302, headers={"location": "https://example.com/new"})
        return httpx.Response(200, content=b"ok")

    assert http.get("https://example.com/old", transport=transport(handler)) == b"ok"


def entry_parser(entry):
    if "title" not in entry:
        raise ValueError("no title")
    return RawItem(source="s", headline=entry["title"])


def test_collect_returns_every_parsed_entry():
    items = collect([{"title": "a"}, {"title": "b"}], entry_parser, what="test")
    assert [i.headline for i in items] == ["a", "b"]


def test_collect_raises_partialfetch_and_keeps_the_good_entries():
    with pytest.raises(PartialFetch) as raised:
        collect([{"title": "a"}, {}, {"title": "c"}, {}], entry_parser, what="test")
    assert [i.headline for i in raised.value.items] == ["a", "c"]
    assert "2 of 4" in str(raised.value)
    assert "no title" in str(raised.value)
    assert isinstance(raised.value, SourceError)


def test_collect_does_not_hide_a_programming_error():
    def broken(entry):
        raise AttributeError("a typo in the parser")

    with pytest.raises(AttributeError):
        collect([{"title": "a"}], broken, what="test")


# ------------------------------------------------------------------- optional

def test_a_source_is_required_unless_it_says_otherwise():
    from news.sources import Source

    assert Source("a", 60, lambda since: []).optional is False


def test_only_gdelt_is_optional():
    """The trading reader requires the other four and never GDELT."""
    assert {s.name for s in all_sources() if s.optional} == {"gdelt"}
    assert optional_names() == frozenset({"gdelt"})


# ---------------------------------------------------------------------- retry

def test_a_source_is_asked_once_a_poll_unless_it_says_otherwise():
    from news.sources import Source

    assert Source("a", 60, lambda since: []).retry is False


def test_every_source_but_gdelt_is_asked_again():
    """GDELT asks for one request in five seconds and has its own backoff."""
    assert {s.name for s in all_sources() if not s.retry} == {"gdelt"}
