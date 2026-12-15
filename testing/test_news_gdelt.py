"""GDELT 2.0 DOC API: four fixed queries, spaced, and loud when one fails."""
from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone

import pytest

from news.sources import PartialFetch, SourceError, gdelt

NOW = datetime(2026, 12, 15, 14, 15, tzinfo=timezone.utc)
SINCE = NOW - timedelta(minutes=15)


@pytest.fixture(autouse=True)
def identity(monkeypatch):
    monkeypatch.setattr("news.sources.http.identity",
                        lambda: "Test Tester test@example.com")


def article(title, url, seen="20261215T140500Z"):
    return {"url": url, "url_mobile": "", "title": title, "seendate": seen,
            "socialimage": "", "domain": "example.com", "language": "English",
            "sourcecountry": "United States"}


class Fake:
    """Answers each query from a table. A value that is an Exception is raised."""

    def __init__(self, answers):
        self.answers = answers
        self.calls = []
        self.slept = []

    def get(self, url, *, params=None, headers=None, **kwargs):
        self.calls.append((url, params, headers))
        answer = self.answers[params["query"]]
        if isinstance(answer, Exception):
            raise answer
        return answer if isinstance(answer, bytes) else json.dumps(answer).encode()

    def sleep(self, seconds):
        self.slept.append(seconds)

    def fetch(self, since=SINCE):
        return gdelt.fetch(since, get=self.get, sleep=self.sleep, now=lambda: NOW)


def answers(**override):
    base = {q: {"articles": []} for q in gdelt.QUERIES}
    base.update(override)
    return base


def test_the_source_is_polled_every_fifteen_minutes():
    source, = gdelt.SOURCES
    assert (source.name, source.interval_s) == ("gdelt", 900)


def test_the_four_fixed_queries():
    assert gdelt.QUERIES == (
        '"Federal Reserve" OR FOMC',
        "tariff OR tariffs",
        '"gold price"',
        '"stock market" (selloff OR rally OR crash)')


def test_each_query_is_asked_once_with_a_five_second_gap():
    fake = Fake(answers())
    assert fake.fetch() == []
    assert [p["query"] for _, p, _ in fake.calls] == list(gdelt.QUERIES)
    assert fake.slept == [5.0, 5.0, 5.0]
    _, params, headers = fake.calls[0]
    assert params["mode"] == "ArtList" and params["format"] == "json"
    assert params["sort"] == "DateDesc"
    assert "test@example.com" in headers["User-Agent"]


def test_articles_map_to_raw_items():
    fake = Fake(answers(**{"tariff OR tariffs": {"articles": [
        article("Tariffs rise on steel", "https://example.com/a")]}}))
    item, = fake.fetch()
    assert item.source == "gdelt"
    assert item.headline == "Tariffs rise on steel"
    assert item.url == "https://example.com/a"
    assert item.source_id is None, "GDELT has no id; the store hashes url + headline"
    assert item.published_raw == "20261215T140500Z"


def test_an_article_returned_by_two_queries_is_one_item():
    same = article("Fed signals pause as gold climbs", "https://example.com/b")
    fake = Fake(answers(**{'"Federal Reserve" OR FOMC': {"articles": [same]},
                           '"gold price"': {"articles": [same]}}))
    assert len(fake.fetch()) == 1


def test_an_empty_object_is_zero_articles_not_an_error():
    """GDELT answers `{}` for a query with no matches."""
    fake = Fake(answers(**{"tariff OR tariffs": {}}))
    assert fake.fetch() == []


@pytest.mark.parametrize("body", [b"Please limit requests to one every 5 seconds.",
                                  b"", b"<html>error</html>"])
def test_a_body_that_is_not_json_is_a_failed_query(body):
    fake = Fake(answers(**{"tariff OR tariffs": body}))
    with pytest.raises(PartialFetch, match="not JSON"):
        fake.fetch()


def test_a_failed_query_raises_and_keeps_the_other_queries_items():
    fake = Fake(answers(**{
        '"gold price"': {"articles": [article("Gold hits a record", "https://example.com/g")]},
        "tariff OR tariffs": SourceError("api.gdeltproject.org/api/v2/doc/doc: HTTP 429")}))
    with pytest.raises(PartialFetch) as raised:
        fake.fetch()
    assert [i.headline for i in raised.value.items] == ["Gold hits a record"]
    assert "tariff OR tariffs" in str(raised.value)
    assert "429" in str(raised.value)
    assert len(fake.calls) == 4, "one failure does not stop the other queries"


def test_every_query_failing_still_raises():
    boom = SourceError("api.gdeltproject.org/api/v2/doc/doc: HTTP 500")
    fake = Fake({q: boom for q in gdelt.QUERIES})
    with pytest.raises(PartialFetch) as raised:
        fake.fetch()
    assert raised.value.items == []


def test_a_malformed_article_raises_and_keeps_the_good_ones():
    fake = Fake(answers(**{"tariff OR tariffs": {"articles": [
        article("Good", "https://example.com/1"),
        {"url": "https://example.com/2", "seendate": "20261215T140000Z"}]}}))
    with pytest.raises(PartialFetch) as raised:
        fake.fetch()
    assert [i.headline for i in raised.value.items] == ["Good"]


def test_articles_must_be_a_list():
    fake = Fake(answers(**{"tariff OR tariffs": {"articles": "none"}}))
    with pytest.raises(PartialFetch, match="articles"):
        fake.fetch()


@pytest.mark.parametrize("minutes, timespan", [(15, "20min"), (1, "20min"),
                                               (60, "65min"), (600, "11h"),
                                               (3000, "51h")])
def test_the_timespan_grows_with_the_time_since_the_last_poll(minutes, timespan):
    fake = Fake(answers())
    fake.fetch(NOW - timedelta(minutes=minutes))
    assert fake.calls[0][1]["timespan"] == timespan
