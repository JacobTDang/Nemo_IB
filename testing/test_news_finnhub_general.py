"""Finnhub's general market news, parsed from a recorded response."""
from __future__ import annotations

import json
from datetime import datetime, timezone

import pytest

from news.sources import PartialFetch, SourceError
from news.sources import finnhub_general as fg

SINCE = datetime(2026, 12, 15, 14, 0, tzinfo=timezone.utc)

RESPONSE = [
    {"category": "general", "datetime": 1797343200, "headline": "Fed holds rates steady",
     "id": 7001, "image": "", "related": "", "source": "Reuters",
     "summary": "The Federal Reserve left rates unchanged.",
     "url": "https://example.com/fed"},
    {"category": "general", "datetime": 1797343260, "headline": "Chip stocks rally",
     "id": 7002, "image": "", "related": "NVDA,AMD", "source": "CNBC",
     "summary": "", "url": "https://example.com/chips"},
]


@pytest.fixture(autouse=True)
def key(monkeypatch):
    monkeypatch.setenv("FINNHUB_API_KEY", "test-key-123")
    monkeypatch.setattr("tools.news_agregator.finnhub_utils._DOTENV_PATH",
                        "/nonexistent/.env")


def fake_get(payload, calls=None):
    def get(url, **kwargs):
        if calls is not None:
            calls.append((url, kwargs))
        return payload if isinstance(payload, bytes) else json.dumps(payload).encode()
    return get


def test_the_source_is_named_and_polled_every_minute():
    source, = fg.SOURCES
    assert (source.name, source.interval_s) == ("finnhub_general", 60)


def test_items_map_to_raw_items():
    items = fg.fetch(SINCE, get=fake_get(RESPONSE))
    assert [i.source for i in items] == ["finnhub_general"] * 2
    first, second = items
    assert first.source_id == "7001"
    assert first.headline == "Fed holds rates steady"
    assert first.url == "https://example.com/fed"
    assert first.body == "The Federal Reserve left rates unchanged."
    assert first.published_raw == "1797343200"
    assert list(first.tickers) == []
    assert list(second.tickers) == ["NVDA", "AMD"]
    assert second.body is None, "an empty summary is no body"


def test_the_key_goes_in_a_header_and_never_in_the_url():
    calls = []
    fg.fetch(SINCE, get=fake_get(RESPONSE, calls))
    url, kwargs = calls[0]
    assert url == "https://finnhub.io/api/v1/news"
    assert kwargs["params"] == {"category": "general"}
    assert kwargs["headers"]["X-Finnhub-Token"] == "test-key-123"
    assert "test-key-123" not in url


def test_an_empty_list_is_zero_items_not_an_error():
    assert fg.fetch(SINCE, get=fake_get([])) == []


@pytest.mark.parametrize("payload", [b"not json", b"{}", b'{"error": "limit"}', b"null"])
def test_a_response_that_is_not_a_list_raises(payload):
    with pytest.raises(SourceError, match="finnhub_general"):
        fg.fetch(SINCE, get=fake_get(payload))


def test_a_malformed_item_raises_and_keeps_the_good_ones():
    bad = [{**RESPONSE[0]}, {"id": 7003, "datetime": 1, "url": "u"},
           {**RESPONSE[1]}]
    with pytest.raises(PartialFetch) as raised:
        fg.fetch(SINCE, get=fake_get(bad))
    assert [i.source_id for i in raised.value.items] == ["7001", "7002"]
    assert "headline" in str(raised.value)


def test_an_item_without_an_id_raises():
    with pytest.raises(PartialFetch, match="id"):
        fg.fetch(SINCE, get=fake_get([{"headline": "x", "datetime": 1}]))


def test_a_datetime_that_is_not_a_number_raises():
    bad = [{**RESPONSE[0], "datetime": "yesterday"}]
    with pytest.raises(PartialFetch, match="datetime"):
        fg.fetch(SINCE, get=fake_get(bad))


def test_a_missing_key_raises_naming_it(monkeypatch):
    monkeypatch.delenv("FINNHUB_API_KEY")
    with pytest.raises(RuntimeError, match="FINNHUB_API_KEY"):
        fg.fetch(SINCE, get=fake_get(RESPONSE))
    with pytest.raises(RuntimeError, match="FINNHUB_API_KEY"):
        fg.SOURCES[0].check()


def test_a_failed_request_propagates():
    def get(url, **kwargs):
        raise SourceError("finnhub.io/api/v1/news: HTTP 429")

    with pytest.raises(SourceError, match="429"):
        fg.fetch(SINCE, get=get)
