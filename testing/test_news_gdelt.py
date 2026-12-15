"""GDELT 2.0 DOC API: four fixed queries, spaced, and loud when one fails."""
from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone

import pytest

from news.sources import HttpStatusError, PartialFetch, SourceError, gdelt

NOW = datetime(2026, 12, 15, 14, 15, tzinfo=timezone.utc)
SINCE = NOW - timedelta(minutes=15)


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


def test_gdelt_is_an_optional_source():
    source, = gdelt.SOURCES
    assert source.optional is True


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
    assert headers == {"User-Agent": "Nemo news-recorder"}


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


# ------------------------------------------------------------ a 429 on every query

URL = "api.gdeltproject.org/api/v2/doc/doc"


def refused(status):
    return HttpStatusError(status, f"{URL}: HTTP {status}")


def test_a_429_on_every_query_is_a_rate_limit():
    fake = Fake({q: refused(429) for q in gdelt.QUERIES})
    with pytest.raises(gdelt.RateLimited) as raised:
        fake.fetch()
    assert isinstance(raised.value, PartialFetch) and raised.value.items == []
    assert "429" in str(raised.value)
    assert len(fake.calls) == 4, "every query is still asked"


@pytest.mark.parametrize("other", [
    refused(500),
    SourceError("api.gdeltproject.org/api/v2/doc/doc: ReadTimeout")])
def test_a_429_with_a_failure_of_another_kind_and_no_answer_is_a_rate_limit(other):
    """A single time-out or 5xx among the refusals must not defeat the backoff."""
    fake = Fake({**{q: refused(429) for q in gdelt.QUERIES}, gdelt.QUERIES[1]: other})
    with pytest.raises(gdelt.RateLimited):
        fake.fetch()


@pytest.mark.parametrize("answered", [
    {"articles": []},
    {"articles": [article("Gold hits a record", "https://example.com/g")]},
    {"articles": [{"url": "https://example.com/2"}]},     # read, with a bad entry
], ids=["empty", "articles", "partly malformed"])
def test_a_query_that_got_an_answer_means_it_is_not_a_rate_limit(answered):
    """GDELT answered one query, so it is not refusing every request."""
    fake = Fake(answers(**{q: refused(429) for q in gdelt.QUERIES[:3]},
                        **{gdelt.QUERIES[3]: answered}))
    with pytest.raises(PartialFetch) as raised:
        fake.fetch()
    assert not isinstance(raised.value, gdelt.RateLimited)


def test_failures_with_no_429_are_not_a_rate_limit():
    with pytest.raises(PartialFetch) as raised:
        Fake({q: refused(500) for q in gdelt.QUERIES}).fetch()
    assert not isinstance(raised.value, gdelt.RateLimited)


class Source429:
    """The GDELT fetch with a scripted answer per poll: `refused`, or an answer table."""

    def __init__(self, script):
        self.script = iter(script)
        self.requests = 0

    def get(self, url, *, params=None, headers=None, **kwargs):
        self.requests += 1
        answer = self.current[params["query"]]
        if isinstance(answer, Exception):
            raise answer
        return json.dumps(answer).encode()

    def __call__(self, since):
        self.current = next(self.script)
        return gdelt.fetch(since, get=self.get, sleep=lambda s: None, now=lambda: NOW)


ALL_429 = {q: refused(429) for q in gdelt.QUERIES}
ALL_500 = {q: refused(500) for q in gdelt.QUERIES}
ONE_ANSWER = {**ALL_429, gdelt.QUERIES[3]: {"articles": []}}
OK = {q: {"articles": []} for q in gdelt.QUERIES}


def poll(backoff):
    """One poll: what it returned or the exception it raised."""
    try:
        return backoff(SINCE)
    except SourceError as exc:
        return exc


def test_the_wait_doubles_from_fifteen_minutes_to_four_hours():
    """Requests go out at polls 0, 1, 3, 7, 15, 31, 47: gaps of 1, 2, 4, 8 and
    then 16 polls (15 min, 30, 60, 120, 240), and 240 minutes is the cap."""
    inner = Source429([ALL_429] * 7)
    backoff = gdelt.Backoff(inner)
    asked = []
    for number in range(48):
        before = inner.requests
        poll(backoff)
        if inner.requests > before:
            asked.append(number)
    assert asked == [0, 1, 3, 7, 15, 31, 47]
    assert inner.requests == 7 * 4


def test_a_skipped_poll_raises_and_makes_no_request():
    inner = Source429([ALL_429, ALL_429])
    backoff = gdelt.Backoff(inner)
    poll(backoff), poll(backoff)
    before = inner.requests
    skipped = poll(backoff)
    assert type(skipped) is SourceError, "not a PartialFetch: it holds no items"
    assert inner.requests == before
    assert "gdelt" in str(skipped) and "skipped" in str(skipped)
    assert "HTTP 429" in str(skipped)


def test_a_skipped_poll_says_when_the_next_request_goes_out():
    backoff = gdelt.Backoff(Source429([ALL_429] * 4))
    refused_polls = 0
    for _ in range(6):                     # polls 0, 1 and 3 are asked; 2 is skipped
        refused_polls += isinstance(poll(backoff), gdelt.RateLimited)
        if refused_polls == 3:
            break
    assert refused_polls == 3
    for minutes in (45, 30, 15):           # the third refusal: wait 60 minutes
        assert f"next request in {minutes} min" in str(poll(backoff))
    assert isinstance(poll(backoff), gdelt.RateLimited), "then it asks again"


def test_a_success_ends_the_wait():
    inner = Source429([ALL_429, ALL_429, OK, ALL_429, ALL_429])
    backoff = gdelt.Backoff(inner)
    poll(backoff), poll(backoff)          # polls 0 and 1: both refused
    assert type(poll(backoff)) is SourceError   # poll 2: skipped
    assert poll(backoff) == []                  # poll 3: asked again, answered
    before = inner.requests
    assert isinstance(poll(backoff), gdelt.RateLimited)   # poll 4: one refusal
    assert inner.requests == before + 4
    assert isinstance(poll(backoff), gdelt.RateLimited), \
        "after a success the first refusal waits one poll, not four"


@pytest.mark.parametrize("ended_by", [ALL_500, ONE_ANSWER], ids=["only 500s", "one answered"])
def test_a_poll_that_is_not_a_refusal_ends_the_wait(ended_by):
    """A failure of another kind ends the wait too: GDELT did not refuse the poll."""
    inner = Source429([ALL_429, ALL_429, ended_by, ALL_429, ALL_429])
    backoff = gdelt.Backoff(inner)
    poll(backoff), poll(backoff)                # polls 0 and 1: both refused
    assert type(poll(backoff)) is SourceError   # poll 2: skipped
    got = poll(backoff)                         # poll 3: asked again, not refused
    assert isinstance(got, PartialFetch) and not isinstance(got, gdelt.RateLimited)
    before = inner.requests
    assert isinstance(poll(backoff), gdelt.RateLimited)   # poll 4: one refusal
    assert isinstance(poll(backoff), gdelt.RateLimited), \
        "after the reset the first refusal waits one poll, not four"
    assert inner.requests == before + 8


@pytest.mark.parametrize("refused_with", [
    {**ALL_429, gdelt.QUERIES[1]: refused(500)},
    {**ALL_429, gdelt.QUERIES[2]: SourceError("api.gdeltproject.org: ReadTimeout")}],
    ids=["a 5xx", "a time-out"])
def test_one_failure_among_the_429s_does_not_defeat_the_backoff(refused_with):
    inner = Source429([refused_with] * 2)
    backoff = gdelt.Backoff(inner)
    assert isinstance(poll(backoff), gdelt.RateLimited)
    assert isinstance(poll(backoff), gdelt.RateLimited)
    skipped = poll(backoff)
    assert type(skipped) is SourceError and "skipped" in str(skipped)
    assert inner.requests == 8


def test_an_error_that_is_not_a_source_error_is_a_bug_and_propagates():
    def broken(since):
        raise KeyError("typo")

    with pytest.raises(KeyError):
        gdelt.Backoff(broken)(SINCE)


def test_each_backoff_keeps_its_own_count():
    first, second = Source429([ALL_429] * 2), Source429([ALL_429] * 2)
    a, b = gdelt.Backoff(first), gdelt.Backoff(second)
    poll(a), poll(a)
    poll(b)
    assert type(poll(a)) is SourceError
    assert isinstance(poll(b), gdelt.RateLimited), "b is on its first refusal"


def test_the_registered_source_backs_off():
    source, = gdelt.SOURCES
    assert isinstance(source.fetch, gdelt.Backoff)
