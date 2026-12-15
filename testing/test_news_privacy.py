"""Only the SEC feed may carry the SEC contact identity.

SEC fair access asks for a name and an address in the User-Agent. That is for
the SEC. A feed from the Federal Reserve, the White House, GDELT or Finnhub
has no need of it, and a third-party host keeps what a request tells it.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone

import httpx
import pytest

from news.sources import edgar_8k, finnhub_general, gdelt, http, rss

SINCE = datetime(2026, 12, 15, 14, 0, tzinfo=timezone.utc)
EMAIL = "canary.owner@example.org"
NAME = "Canary Owner"
GENERIC = "Nemo news-recorder"

RSS_BODY = (b'<rss version="2.0"><channel><item><title>Fed holds</title>'
            b'<link>https://example.gov/a</link><guid>a</guid></item></channel></rss>')
ATOM_BODY = (b'<feed xmlns="http://www.w3.org/2005/Atom"><entry>'
             b'<title>8-K - Example Corp (0001234567) (Filer)</title>'
             b'<link rel="alternate" href="https://www.sec.gov/x"/>'
             b'<id>urn:tag:sec.gov,2008:accession-number=0001234567-26-000123</id>'
             b'</entry></feed>')


@pytest.fixture(autouse=True)
def environment(monkeypatch):
    monkeypatch.setenv("SEC_EMAIL", EMAIL)
    monkeypatch.setenv("NAME", NAME)
    monkeypatch.setenv("FINNHUB_API_KEY", "test-key-123")
    monkeypatch.setattr("tools.news_agregator.finnhub_utils._DOTENV_PATH",
                        "/nonexistent/.env")


class Wire:
    """Every request that reaches the transport, as the host would see it."""

    def __init__(self, body):
        self.body = body
        self.requests = []

    def handler(self, request):
        self.requests.append(request)
        return httpx.Response(200, content=self.body)

    def get(self, url, **kwargs):
        return http.get(url, transport=httpx.MockTransport(self.handler), **kwargs)

    def everything(self):
        return " ".join(f"{r.url} {dict(r.headers)}" for r in self.requests)


def poll_rss(feed):
    wire = Wire(RSS_BODY)
    rss.fetch(SINCE, feed=feed, get=wire.get)
    return wire


def poll_gdelt():
    wire = Wire(json.dumps({"articles": []}).encode())
    gdelt.fetch(SINCE, get=wire.get, sleep=lambda s: None,
                now=lambda: datetime(2026, 12, 15, 14, 15, tzinfo=timezone.utc))
    return wire


def poll_finnhub():
    wire = Wire(b"[]")
    finnhub_general.fetch(SINCE, get=wire.get)
    return wire


POLLS = [pytest.param(lambda: poll_rss(feed), id=feed.name) for feed in rss.FEEDS]
POLLS += [pytest.param(poll_gdelt, id="gdelt"), pytest.param(poll_finnhub, id="finnhub")]


@pytest.mark.parametrize("poll", POLLS)
def test_a_request_to_a_third_party_carries_no_name_and_no_email(poll):
    wire = poll()
    assert wire.requests, "the source made a request"
    seen = wire.everything()
    assert EMAIL not in seen and NAME not in seen
    assert {r.headers["user-agent"] for r in wire.requests} == {GENERIC}


@pytest.mark.parametrize("source", [*rss.SOURCES, *gdelt.SOURCES],
                         ids=lambda s: s.name)
def test_a_feed_that_is_not_the_sec_needs_no_sec_email(monkeypatch, source):
    monkeypatch.delenv("SEC_EMAIL")
    monkeypatch.delenv("NAME")
    source.check()
    body = (json.dumps({"articles": []}).encode() if source.name == "gdelt"
            else RSS_BODY)
    wire = Wire(body)
    if source.name == "gdelt":
        gdelt.fetch(SINCE, get=wire.get, sleep=lambda s: None)
    else:
        feed = next(f for f in rss.FEEDS if f.name == source.name)
        rss.fetch(SINCE, feed=feed, get=wire.get)
    assert wire.requests


def test_the_sec_feed_carries_the_identity_the_sec_asks_for():
    wire = Wire(ATOM_BODY)
    edgar_8k.fetch(SINCE, get=wire.get)
    agent = wire.requests[0].headers["user-agent"]
    assert EMAIL in agent and NAME in agent


def test_the_sec_feed_still_refuses_to_start_without_an_email(monkeypatch):
    monkeypatch.delenv("SEC_EMAIL")
    with pytest.raises(ValueError, match="SEC_EMAIL"):
        edgar_8k.SOURCES[0].check()


def test_the_generic_headers_never_read_the_identity(monkeypatch):
    monkeypatch.delenv("SEC_EMAIL")
    assert http.headers() == {"User-Agent": GENERIC}


def test_the_sec_headers_hold_the_identity():
    assert EMAIL in http.sec_headers()["User-Agent"]
