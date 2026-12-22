"""The recorder loop: poll, log, and tell #ops when a source stays down."""
from __future__ import annotations

import itertools
import json
from datetime import datetime, timedelta, timezone

import pytest

from news import recorder
from news.sources import HttpStatusError, PartialFetch, Source, SourceError, gdelt
from news.store import NewsStore, RawItem, iso_utc
from research import discord_post

T0 = datetime(2026, 12, 15, 14, 0, tzinfo=timezone.utc)
WEBHOOK = "https://discord.com/api/webhooks/123456789/secret-token-abc"


@pytest.fixture
def store(tmp_path):
    s = NewsStore(str(tmp_path / "news.db"))
    s.init_schema()
    return s


class Clock:
    """Each call moves one second on, so `started_at < ended_at`."""

    def __init__(self, start=T0):
        self.now = start

    def __call__(self):
        self.now += timedelta(seconds=1)
        return self.now


def item(n, source="finnhub_general"):
    return RawItem(source=source, source_id=str(n), headline=f"Headline {n}",
                   url=f"https://e.com/{n}")


class FakeSource:
    """What the recorder needs from a `Source`, and a record of each `since`."""

    retry = False

    def __init__(self, name, interval_s, result):
        self.name, self.interval_s, self.result = name, interval_s, result
        self.calls = []

    def fetch(self, since):
        self.calls.append(since)
        if isinstance(self.result, BaseException):
            raise self.result
        return list(self.result)


class ScriptedSource(FakeSource):
    """A source that may be asked again, and answers one scripted result per call."""

    retry = True

    def __init__(self, *results, name="rss:fed-press"):
        super().__init__(name, 60, None)
        self.results = list(results)

    def fetch(self, since):
        self.result = self.results.pop(0)
        return super().fetch(since)


def source_returning(result, *, name="finnhub_general", interval=60):
    return FakeSource(name, interval, result)


# ------------------------------------------------------------------ poll_once

def test_a_good_poll_records_the_items_and_logs_one_row(store):
    src = source_returning([item(1), item(2)])
    error = recorder.poll_once(store, src, now=Clock())
    assert error is None
    got = store.items(T0, T0 + timedelta(hours=1), T0 + timedelta(hours=1), require={})
    assert [i["headline"] for i in got] == ["Headline 1", "Headline 2"]
    last = store.last_success("finnhub_general")
    assert last["items"] == 2 and last["error"] is None


def test_the_recorded_at_stamp_is_taken_once_the_write_lock_is_held(store):
    """The clock is read three times in a poll. Only the stamp on the rows may
    be read under the lock: a stamp read before it can be older than a row that
    another source committed while this poll waited."""
    import sqlite3

    clock, held = Clock(), []

    def now():
        other = sqlite3.connect(store.path, timeout=0, isolation_level=None)
        try:
            other.execute("BEGIN IMMEDIATE")
            other.execute("ROLLBACK")
            held.append(False)
        except sqlite3.OperationalError:
            held.append(True)
        finally:
            other.close()
        return clock()

    recorder.poll_once(store, source_returning([item(1)]), now=now)
    assert held == [False, True, False], "started, the stamp on the rows, ended"


def test_the_log_counts_new_rows_not_returned_rows(store):
    src = source_returning([item(1), item(2)])
    recorder.poll_once(store, src, now=Clock())
    recorder.poll_once(store, src, now=Clock())
    assert store.last_success("finnhub_general")["items"] == 0, "both were already recorded"


def test_a_failed_fetch_is_logged_as_an_error_and_returns_it(store, capsys):
    src = source_returning(SourceError("finnhub.io/api/v1/news: HTTP 429"))
    error = recorder.poll_once(store, src, now=Clock())
    assert "HTTP 429" in error
    assert store.last_success("finnhub_general") is None
    assert store.trailing_failures("finnhub_general") == 1
    err = capsys.readouterr().err
    assert "finnhub_general" in err and "HTTP 429" in err
    assert "Traceback" not in err, "a named failure needs no stack"


def test_an_unexpected_exception_is_logged_with_its_type_and_not_swallowed_silently(store, capsys):
    src = source_returning(KeyError("typo"))
    error = recorder.poll_once(store, src, now=Clock())
    assert error.startswith("KeyError")
    assert store.trailing_failures("finnhub_general") == 1
    err = capsys.readouterr().err
    assert "Traceback" in err, "a bug in an adapter shows its stack"


def test_a_partial_fetch_records_the_good_items_and_logs_the_error(store):
    src = source_returning(PartialFetch([item(1)], "1 of 2 entries are malformed"))
    error = recorder.poll_once(store, src, now=Clock())
    assert "malformed" in error
    got = store.items(T0, T0 + timedelta(hours=1), T0 + timedelta(hours=1), require={})
    assert [i["headline"] for i in got] == ["Headline 1"]
    assert store.trailing_failures("finnhub_general") == 1, "the poll still counts as failed"


def test_a_store_failure_propagates(store):
    class Broken(NewsStore):
        def record(self, items, **kwargs):
            raise RuntimeError("disk full")

    broken = Broken(store.path)
    with pytest.raises(RuntimeError, match="disk full"):
        recorder.poll_once(broken, source_returning([item(1)]), now=Clock())


def test_since_is_the_start_of_the_last_success(store):
    src = source_returning([])
    clock = Clock()
    recorder.poll_once(store, src, now=clock)
    first_start = store.last_success("finnhub_general")["started_at"]
    recorder.poll_once(store, src, now=clock)
    assert src.calls[1] == datetime.fromisoformat(first_start)


def test_with_no_success_since_is_one_interval_back(store):
    src = source_returning(SourceError("down"), interval=900)
    clock = Clock()
    recorder.poll_once(store, src, now=clock)
    recorder.poll_once(store, src, now=clock)
    assert src.calls[0] == T0 + timedelta(seconds=1) - timedelta(seconds=900)
    assert src.calls[1] == T0 + timedelta(seconds=3) - timedelta(seconds=900)


def test_a_failure_does_not_move_since(store):
    """After a failure the next poll still asks from the last success."""
    clock = Clock()
    ok = source_returning([])
    recorder.poll_once(store, ok, now=clock)
    start = store.last_success("finnhub_general")["started_at"]
    bad = source_returning(SourceError("down"))
    recorder.poll_once(store, bad, now=clock)
    recorder.poll_once(store, bad, now=clock)
    assert bad.calls == [datetime.fromisoformat(start)] * 2


# ---------------------------------------------------------------- the retry

NOT_FOUND = HttpStatusError(404, "www.federalreserve.gov/feeds/press_all.xml: HTTP 404")


def poll(store, src, *, clock=None):
    waits = []
    error = recorder.poll_once(store, src, now=clock or Clock(), wait=waits.append)
    return error, waits


@pytest.mark.parametrize("failure", [
    NOT_FOUND,
    HttpStatusError(503, "e.com/feed: HTTP 503"),
    SourceError("finnhub.io/api/v1/news: ReadTimeout"),
])
def test_a_failed_read_is_asked_again_once_after_a_short_wait(store, capsys, failure):
    src = ScriptedSource(failure, [item(1, "rss:fed-press")])
    error, waits = poll(store, src)
    assert error is None
    assert waits == [recorder.RETRY_WAIT_S] and len(src.calls) == 2
    last = store.last_success("rss:fed-press")
    assert last["items"] == 1 and last["error"] is None
    err = capsys.readouterr().err
    assert "rss:fed-press" in err and str(failure) in err, "the first failure is printed"


def test_a_retry_that_fails_too_is_one_failed_poll(store):
    src = ScriptedSource(NOT_FOUND, SourceError("e.com/feed: ConnectError"))
    error, _ = poll(store, src)
    assert "ConnectError" in error
    assert len(src.calls) == 2, "asked again once, not until it works"
    assert store.last_success("rss:fed-press") is None
    assert store.trailing_failures("rss:fed-press") == 1


def test_a_retried_poll_starts_at_its_first_request(store):
    """`since` of the next poll is this start, so nothing published in the wait is skipped."""
    poll(store, ScriptedSource(NOT_FOUND, []))
    assert store.last_success("rss:fed-press")["started_at"] == iso_utc(T0 + timedelta(seconds=1))


@pytest.mark.parametrize("status", [401, 403, 429])
def test_a_refusal_is_not_asked_again(store, status):
    src = ScriptedSource(HttpStatusError(status, f"e.com/feed: HTTP {status}"))
    error, waits = poll(store, src)
    assert f"HTTP {status}" in error and waits == [] and len(src.calls) == 1


@pytest.mark.parametrize("failure", [PartialFetch([], "1 of 2 entries are malformed"),
                                     KeyError("typo")])
def test_a_response_that_was_read_and_a_bug_are_not_asked_again(store, failure):
    src = ScriptedSource(failure)
    error, waits = poll(store, src)
    assert error is not None and waits == [] and len(src.calls) == 1


def test_a_source_without_retry_is_asked_once(store):
    src = source_returning(NOT_FOUND)
    error, waits = poll(store, src)
    assert "HTTP 404" in error and waits == [] and len(src.calls) == 1


def run_until_answered(store, src, latencies):
    """Run the loop on a simulated clock until every scripted answer is used.

    `latencies` holds the seconds each request takes. The coverage is that of
    the span from the first answer to the last."""
    sim = {"now": T0}
    latencies = iter(latencies)
    fetch = src.fetch

    def slow_fetch(since):
        sim["now"] += timedelta(seconds=next(latencies))
        return fetch(since)

    src.fetch = slow_fetch

    class Stop:
        def is_set(self):
            return not src.results

        def wait(self, seconds):
            sim["now"] += timedelta(seconds=seconds)
            return self.is_set()

    recorder.run_source(store, src, Poster(), Stop(), now=lambda: sim["now"],
                        monotonic=lambda: (sim["now"] - T0).total_seconds())
    return store.coverage(src.name, T0 + timedelta(seconds=1), sim["now"], interval_s=60)


def test_one_transient_404_leaves_no_gap_in_the_coverage(store):
    """The second request makes it a good poll, so no poll is missed at all."""
    src = ScriptedSource([], NOT_FOUND, [], [])
    cover = run_until_answered(store, src, [0.080, 0.104, 0.094, 0.094])
    assert cover.covered, cover.gaps
    assert longest_unobserved(store, src) < 70


def longest_unobserved(store, src):
    """The most seconds between the ends of two good polls in a row."""
    import sqlite3

    with sqlite3.connect(store.path) as conn:
        ends = [datetime.fromisoformat(row[0]) for row in conn.execute(
            "SELECT ended_at FROM run_log WHERE source = ? AND error IS NULL "
            "ORDER BY ended_at", (src.name,))]
    return max((b - a).total_seconds() for a, b in zip(ends, ends[1:]))


TIME_OUT = SourceError("www.federalreserve.gov/feeds/press_all.xml: ReadTimeout")
MISSED = [NOT_FOUND, NOT_FOUND]   # a poll and its second request both fail


@pytest.mark.parametrize("after, latencies, unobserved, covered", [
    # 18:53:40.635 to 18:55:40.651 on 2026-12-21, from the host.
    pytest.param([[]], [0.095], 120.015, True, id="the-next-poll-is-fast"),
    # 01:58:22 to 02:00:33 on 2026-12-22, from the host.
    pytest.param([[]], [11.08], 131.0, True, id="the-next-poll-takes-11s"),
    pytest.param([TIME_OUT, []], [20.0, 0.08], 145.0, True,
                 id="the-next-poll-times-out-once"),
    pytest.param([TIME_OUT, []], [20.0, 20.08], 165.0, False,
                 id="the-next-poll-times-out-and-its-retry-takes-20s"),
])
def test_one_missed_poll_is_a_gap_only_past_150_seconds(
        store, after, latencies, unobserved, covered):
    src = ScriptedSource([], *MISSED, *after)
    cover = run_until_answered(store, src, [0.08, 0.1, 0.1, *latencies])
    assert store.trailing_failures(src.name) == 0
    assert longest_unobserved(store, src) == pytest.approx(unobserved, abs=0.001)
    assert cover.covered is covered, cover.gaps


def test_two_missed_polls_in_a_row_are_a_gap(store):
    src = ScriptedSource([], *MISSED, *MISSED, [])
    cover = run_until_answered(store, src, [0.1] * 6)
    assert longest_unobserved(store, src) == pytest.approx(180.0)
    assert not cover.covered


def test_two_missed_polls_after_a_slow_good_poll_are_deliberately_not_a_gap(store):
    """The rule bounds the unobserved time, not the number of missed polls. A good
    poll that took 45 s ended late, so only 135 s went unobserved after it."""
    src = ScriptedSource(TIME_OUT, [], *MISSED, *MISSED, [])
    cover = run_until_answered(store, src, [20.0, 20.0, 0.1, 0.1, 0.1, 0.1, 0.1])
    assert longest_unobserved(store, src) == pytest.approx(135.1)
    assert cover.covered, cover.gaps


def test_a_source_that_stays_down_still_leaves_a_gap(store):
    src = ScriptedSource([], *[NOT_FOUND] * 4, [], [])
    cover = run_until_answered(store, src, [0.1] * 7)
    assert not cover.covered


def test_a_stop_during_the_wait_ends_the_poll_without_another_request(store):
    src = ScriptedSource(NOT_FOUND, [])
    error = recorder.poll_once(store, src, now=Clock(), wait=lambda seconds: True)
    assert "HTTP 404" in error and len(src.calls) == 1


# ---------------------------------------------------------------- FailureWatch

class Poster:
    def __init__(self, fail=0):
        self.cards = []
        self.fail = fail

    def __call__(self, payload):
        if self.fail:
            self.fail -= 1
            raise discord_post.DiscordError(f"Discord post failed: HTTP 500 for {WEBHOOK}")
        self.cards.append(json.dumps(payload))


def watch(post, failures=0, source="finnhub_general"):
    return recorder.FailureWatch(source, post, failures=failures)


def test_no_card_for_one_or_two_failures():
    post = Poster()
    w = watch(post)
    w.observe("boom")
    w.observe("boom")
    assert post.cards == []


def test_one_down_card_at_the_third_failure_in_a_row():
    post = Poster()
    w = watch(post)
    for _ in range(3):
        w.observe("HTTP 503")
    assert len(post.cards) == 1
    card = post.cards[0]
    assert "finnhub_general" in card and "HTTP 503" in card
    assert "3" in card


def test_no_second_down_card_at_the_fourth_failure():
    post = Poster()
    w = watch(post)
    for _ in range(6):
        w.observe("boom")
    assert len(post.cards) == 1


def test_a_success_between_failures_resets_the_count():
    post = Poster()
    w = watch(post)
    for error in ["boom", "boom", None, "boom", "boom"]:
        w.observe(error)
    assert post.cards == []


def test_one_recovered_card_on_the_first_success_after_down():
    post = Poster()
    w = watch(post)
    for _ in range(3):
        w.observe("boom")
    w.observe(None)
    w.observe(None)
    assert len(post.cards) == 2
    assert "polling again" in post.cards[1]
    assert "finnhub_general" in post.cards[1]


def test_no_recovered_card_when_it_never_went_down():
    post = Poster()
    w = watch(post)
    w.observe("boom")
    w.observe("boom")
    w.observe(None)
    assert post.cards == []


def test_a_failed_post_leaves_the_card_armed_and_the_next_failure_retries(capsys):
    post = Poster(fail=1)
    w = watch(post)
    for _ in range(3):
        w.observe("boom")
    assert post.cards == []
    w.observe("boom")
    assert len(post.cards) == 1
    assert "4" in post.cards[0], "the retry reports the current count"
    err = capsys.readouterr().err
    assert "finnhub_general" in err
    assert WEBHOOK not in err and "secret-token-abc" not in err, "the webhook is redacted"


def test_a_failed_recovered_post_is_retried_on_the_next_success():
    post = Poster()
    w = watch(post)
    for _ in range(3):
        w.observe("boom")
    post.fail = 1
    w.observe(None)
    assert len(post.cards) == 1
    w.observe(None)
    assert len(post.cards) == 2
    w.observe(None)
    assert len(post.cards) == 2


def test_state_starts_from_the_run_log(store):
    """A restart in the middle of an outage does not post a second down card."""
    clock = Clock()
    for _ in range(4):
        store.log_poll("gdelt", clock(), clock(), 0, "HTTP 500")
    post = Poster()
    w = recorder.watch_from_log(store, "gdelt", post)
    w.observe("HTTP 500")
    assert post.cards == []
    w.observe(None)
    assert len(post.cards) == 1 and "polling again" in post.cards[0]


def test_a_restart_with_two_failures_posts_at_the_next_one(store):
    clock = Clock()
    for _ in range(2):
        store.log_poll("gdelt", clock(), clock(), 0, "HTTP 500")
    post = Poster()
    w = recorder.watch_from_log(store, "gdelt", post)
    w.observe("HTTP 500")
    assert len(post.cards) == 1


def test_a_card_never_holds_a_webhook_url():
    post = Poster()
    w = watch(post)
    for _ in range(3):
        w.observe(f"could not post to {WEBHOOK}")
    assert "secret-token-abc" not in post.cards[0]


# ------------------------------------------------------------------ run / main

class FakeStop:
    """An Event that lets `wait` run `loops` times and records the delays."""

    def __init__(self, loops):
        self.loops = loops
        self.delays = []
        self._set = False

    def is_set(self):
        return self._set

    def set(self):
        self._set = True

    def wait(self, timeout=None):
        if timeout is not None:
            self.delays.append(timeout)
            self.loops -= 1
            if self.loops <= 0:
                self._set = True
        return self._set


def test_run_source_polls_until_stopped_and_waits_out_the_interval(store):
    src = source_returning([item(1)])
    stop = FakeStop(loops=3)
    ticks = iter(range(0, 1000, 10))
    recorder.run_source(store, src, Poster(), stop, now=Clock(),
                        monotonic=lambda: next(ticks))
    assert len(src.calls) == 3
    assert stop.delays == [50.0, 50.0, 50.0], "60 s interval minus 10 s of polling"


def test_a_poll_longer_than_the_interval_does_not_wait_a_negative_time(store):
    src = source_returning([], interval=60)
    stop = FakeStop(loops=1)
    ticks = iter([0, 500])
    recorder.run_source(store, src, Poster(), stop, now=Clock(),
                        monotonic=lambda: next(ticks))
    assert stop.delays == [0.0]


def test_the_loop_waits_five_seconds_on_the_stop_event_before_a_retry(store):
    """The wait is on `stop`, so a SIGTERM ends it. Five seconds outlasts the
    second or so that the Fed feed's CDN keeps a 404."""
    src = ScriptedSource(NOT_FOUND, [])
    stop = FakeStop(loops=2)
    recorder.run_source(store, src, Poster(), stop, now=Clock(), monotonic=lambda: 0.0)
    assert stop.delays == [5.0, 60.0], "the retry's wait, then the interval"
    assert len(src.calls) == 2


def test_a_down_source_posts_its_card_through_the_loop(store):
    src = source_returning(SourceError("HTTP 500"))
    post = Poster()
    stop = FakeStop(loops=3)
    recorder.run_source(store, src, post, stop, now=Clock(), monotonic=lambda: 0.0)
    assert len(post.cards) == 1 and "HTTP 500" in post.cards[0]


def test_a_dying_worker_stops_the_process_with_a_failure(store, capsys):
    class Broken(NewsStore):
        def log_poll(self, *args, **kwargs):
            raise RuntimeError("database is locked")

    sources = [source_returning([item(1)], name="a"), source_returning([], name="b")]
    code = recorder.run(Broken(store.path), sources, Poster(), stop=FakeStop(loops=10 ** 6),
                        now=Clock())
    assert code == 1
    err = capsys.readouterr().err
    assert "database is locked" in err and "RuntimeError" in err


def test_run_returns_zero_after_a_clean_stop(store):
    sources = [source_returning([item(1)], name="a")]
    stop = FakeStop(loops=2)
    assert recorder.run(store, sources, Poster(), stop=stop, now=Clock()) == 0


@pytest.fixture
def env(monkeypatch, tmp_path):
    monkeypatch.delenv("NEWS_CLASSIFIER", raising=False)
    monkeypatch.setenv("NEMO_NEWS_DB", str(tmp_path / "news.db"))
    monkeypatch.setenv("SEC_EMAIL", "test@example.com")
    monkeypatch.setenv("NAME", "Test Tester")
    monkeypatch.setenv("FINNHUB_API_KEY", "test-key-123")
    monkeypatch.setenv("GROQ_API_KEY", "gsk_test_key_1234567890")
    monkeypatch.setenv("NEMO_DISCORD_OPS_WEBHOOK_URL", WEBHOOK)
    monkeypatch.setattr("tools.news_agregator.finnhub_utils._DOTENV_PATH", "/nonexistent/.env")


@pytest.mark.parametrize("name", ["SEC_EMAIL", "FINNHUB_API_KEY", "GROQ_API_KEY",
                                  "NEMO_DISCORD_OPS_WEBHOOK_URL"])
def test_main_refuses_to_start_without_a_setting_and_names_it(env, monkeypatch, capsys, name):
    monkeypatch.delenv(name)
    monkeypatch.setattr(recorder, "run", lambda *a, **k: pytest.fail("it started"))
    assert recorder.main([]) == 2
    assert name in capsys.readouterr().err


def test_main_creates_the_database_and_runs_every_source(env, monkeypatch, tmp_path):
    seen = {}

    def fake_run(store, sources, post, **kwargs):
        seen["names"] = [s.name for s in sources]
        seen["path"] = store.path
        seen["classifier"] = kwargs["classifier"].name
        return 0

    monkeypatch.setattr(recorder, "run", fake_run)
    assert recorder.main([]) == 0
    assert seen["names"] == ["finnhub_general", "rss:fed-press",
                             "rss:whitehouse-briefing", "edgar_8k", "gdelt"]
    assert seen["path"] == str(tmp_path / "news.db")
    assert seen["classifier"].startswith("groq:")
    assert (tmp_path / "news.db").exists()


# ------------------------------------------------------------------ classifier

from news import classifier as clf  # noqa: E402


class StubClassifier:
    """What `label_item` needs from a classifier: a name, a version, `classify`.

    `answer` is a Classification, an exception to raise, or a function of the
    call number that returns either. `on_call` runs first, with the call number.
    """

    name, version = "groq:stub", "v-test"
    requests_per_day = backlog_per_day = None

    def __init__(self, answer=None, on_call=None):
        self.answer = answer or clf.Classification("high", ["MNQ"])
        self.on_call = on_call
        self.seen = []

    def classify(self, headline):
        self.seen.append(headline)
        if self.on_call:
            self.on_call(len(self.seen))
        answer = self.answer(len(self.seen)) if callable(self.answer) else self.answer
        if isinstance(answer, BaseException):
            raise answer
        return answer


def label_rows(store):
    import sqlite3

    conn = sqlite3.connect(store.path)
    try:
        return conn.execute("SELECT item_id, impact FROM news_label ORDER BY id").fetchall()
    finally:
        conn.close()


def test_unlabelled_returns_items_with_no_label_oldest_first(store):
    store.record([item(n) for n in (1, 2, 3)], recorded_at=T0)
    ids = [i["id"] for i in store.items(T0, T0, T0 + timedelta(hours=1), require={})]
    store.label(ids[1], impact="low", markets=[], classifier="groq:m",
                classifier_version="v", labelled_at=T0)
    assert [i["headline"] for i in store.unlabelled(10)] == ["Headline 1", "Headline 3"]
    assert [i["headline"] for i in store.unlabelled(1)] == ["Headline 1"]


def test_unlabelled_starts_after_the_id_it_is_given(store):
    store.record([item(n) for n in (1, 2, 3)], recorded_at=T0)
    ids = [i["id"] for i in store.items(T0, T0, T0 + timedelta(hours=1), require={})]
    assert [i["id"] for i in store.unlabelled(10, after_id=ids[0])] == ids[1:]
    assert store.unlabelled(10, after_id=ids[-1]) == []


def test_unlabelled_walks_the_primary_key_and_probes_the_label_index(store):
    """Not a scan of every item on each call: the walk starts at `after_id`, and
    each item is checked against the label index."""
    import sqlite3

    conn = sqlite3.connect(store.path)
    try:
        plan = " | ".join(row[3] for row in conn.execute(
            "EXPLAIN QUERY PLAN " + NewsStore.UNLABELLED_SQL, (5, 1)))
    finally:
        conn.close()
    assert "SEARCH i USING INTEGER PRIMARY KEY (rowid>?)" in plan, plan
    assert "SCAN i" not in plan, plan
    assert "idx_news_label_item" in plan, plan


def test_unlabelled_carries_only_what_the_queue_needs(store):
    store.record([RawItem(source="finnhub_general", source_id="1", headline="Fed holds",
                          url="https://e.com/1", body="x" * 5000, tickers=["SPY"])],
                 recorded_at=T0)
    [row] = store.unlabelled(5)
    assert set(row) == {"id", "source", "headline", "recorded_at"}, row
    assert (row["source"], row["headline"]) == ("finnhub_general", "Fed holds")


def test_the_unlabelled_query_never_reads_the_body_or_the_other_columns(store):
    """A GDELT burst is thousands of items with bodies. The queue holds them in
    memory, so a column the classifier does not use must not be read at all."""
    import sqlite3

    store.record([item(1)], recorded_at=T0)
    read = set()

    def authorizer(action, table, column, *_):
        if action == sqlite3.SQLITE_READ and table == "news_item":
            read.add(column)
        return sqlite3.SQLITE_OK

    conn = sqlite3.connect(store.path)
    try:
        conn.set_authorizer(authorizer)
        conn.execute(NewsStore.UNLABELLED_SQL, (0, 5)).fetchall()
    finally:
        conn.close()
    assert read == {"id", "source", "headline", "recorded_at"}, read


def test_an_item_labelled_unlabelled_is_not_picked_again(store):
    store.record([item(1)], recorded_at=T0)
    only = store.unlabelled(1)[0]
    store.label(only["id"], impact="unlabelled", markets=[], classifier="groq:m",
                classifier_version="v", error="not JSON", labelled_at=T0)
    assert store.unlabelled(5) == []


class Sim:
    """A clock the test moves by hand."""

    def __init__(self, start):
        self.t = start

    def __call__(self):
        return self.t

    def advance(self, seconds):
        self.t += timedelta(seconds=seconds)


LABEL_S = 60 / clf.RPM   # one label every 2.4 s at 25 requests a minute
LATE = T0 + timedelta(minutes=11)   # past the ten-minute live window for items at T0


def classify_loop(store, stub, stop, post, **kwargs):
    """Run the loop at LATE by default, so items recorded at T0 are a backlog."""
    kwargs.setdefault("now", Clock(LATE))
    kwargs.setdefault("idle_s", 5.0)
    return recorder.run_classifier(store, stub, stop, post, **kwargs)


def test_a_backlog_is_labelled_oldest_first_one_label_each(store):
    store.record([item(n) for n in (1, 2, 3)], recorded_at=T0)
    stub, stop = StubClassifier(), FakeStop(loops=1)
    classify_loop(store, stub, stop, Poster())
    assert stub.seen == ["Headline 1", "Headline 2", "Headline 3"]
    assert store.unlabelled(5) == []
    assert stop.delays == [5.0], "it waits when nothing is left to label"


def test_items_inside_the_live_window_are_labelled_newest_first(store):
    store.record([item(n) for n in (1, 2, 3)], recorded_at=T0)
    stub = StubClassifier()
    classify_loop(store, stub, FakeStop(loops=1), Poster(),
                  now=Clock(T0 + timedelta(seconds=30)))
    assert stub.seen == ["Headline 3", "Headline 2", "Headline 1"]


def test_a_fresh_headline_behind_a_gdelt_burst_is_labelled_next_and_is_live(store):
    """400 GDELT items are 16 minutes of work at 25 a minute. A Finnhub headline
    that lands in the middle must not wait behind the rest: its label has to
    come inside ten minutes, or `live_only` hides it from the agent."""
    sim = Sim(T0 + timedelta(seconds=5))
    store.record([RawItem(source="gdelt", headline=f"Burst {n}",
                          url=f"https://g.example/{n}") for n in range(400)],
                 recorded_at=T0)

    def on_call(call):
        sim.advance(LABEL_S)
        if call == 10:
            store.record([item(9001)], recorded_at=sim.t)

    stub = StubClassifier(on_call=on_call)
    classify_loop(store, stub, FakeStop(loops=1), Poster(), now=sim)
    assert stub.seen[10] == "Headline 9001", "the very next label"
    rows = store.items(T0, T0 + timedelta(hours=1), T0 + timedelta(hours=1),
                       require={}, live_only=False)
    by_headline = {r["headline"]: r["label"] for r in rows}
    assert by_headline["Headline 9001"]["live"] is True
    assert len(rows) == 401 and all(r["label"] for r in rows), "the burst is labelled too"
    live_burst = sum(1 for h, lab in by_headline.items()
                     if h.startswith("Burst") and lab["live"])
    assert live_burst >= 200, "inside the window the burst is labelled live as well"


def test_fresh_items_always_go_before_the_backlog(store):
    """A label on an old item is not live, so it can wait for a quiet moment."""
    sim = Sim(LATE)
    store.record([item(n) for n in (1, 2)], recorded_at=T0)
    store.record([item(n) for n in range(100, 110)], recorded_at=LATE)
    stub = StubClassifier(on_call=lambda call: sim.advance(LABEL_S))
    classify_loop(store, stub, FakeStop(loops=1), Poster(), now=sim)
    assert stub.seen == [f"Headline {n}" for n in range(109, 99, -1)] + [
        "Headline 1", "Headline 2"], "fresh newest first, then the backlog oldest first"


class SimStop(FakeStop):
    """A stop event on a clock: `wait` moves it, and the end of the span sets it."""

    def __init__(self, sim, hours, on_wait=lambda: None):
        super().__init__(loops=10 ** 9)
        self.sim, self.end, self.on_wait = sim, sim.t + timedelta(hours=hours), on_wait

    def is_set(self):
        return self._set or self.sim.t >= self.end

    def wait(self, timeout=None):
        self.sim.advance(timeout)
        self.on_wait()
        return self.is_set()


class FreshEveryMinute:
    """One fresh headline a minute, recorded when the clock passes its minute."""

    def __init__(self, store, sim):
        self.store, self.sim, self.next, self.n = store, sim, sim.t, 0

    def __call__(self):
        while self.next <= self.sim.t:
            self.n += 1
            self.store.record([RawItem(source="finnhub_general", source_id=f"f{self.n}",
                                       headline=f"Fresh {self.n}", url="u")],
                              recorded_at=self.next)
            self.next += timedelta(minutes=1)


def six_hours(store, answer_for):
    """The review's simulation: 50 old items, one fresh one a minute, 6 hours.
    `answer_for(headline)` is a Classification or an exception."""
    sim = Sim(LATE)
    store.record([item(n) for n in range(1, 51)], recorded_at=T0)
    arrive = FreshEveryMinute(store, sim)
    arrive()

    class Stub(StubClassifier):
        def classify(self, headline):
            sim.advance(LABEL_S)
            arrive()
            self.seen.append(headline)
            answer = answer_for(headline)
            if isinstance(answer, BaseException):
                raise answer
            return answer

    stub, post = Stub(), Poster()
    classify_loop(store, stub, SimStop(sim, 6, arrive), post, now=sim)
    rows = store.items(T0, sim.t, sim.t, require={}, live_only=False)
    fresh = [r for r in rows if r["headline"].startswith("Fresh")]
    live = sum(1 for r in fresh if r["label"] and r["label"]["live"])
    by_headline = {r["headline"]: r["label"] for r in rows}
    return stub, live, len(fresh), by_headline, post


def test_one_old_item_that_always_fails_does_not_starve_the_fresh_ones(store):
    """It was asked for again and again, and 5 of 361 fresh items got a label."""
    low = clf.Classification("low", [])
    stub, live, fresh, labels, _ = six_hours(store, lambda h: clf.ProviderError(
        "HTTP 502", suspect_item=True) if h == "Headline 1" else low)
    assert fresh >= 360 and live >= fresh - 1
    assert recorder.GIVE_UP_AFTER == 4 <= stub.seen.count("Headline 1") < 25
    assert labels["Headline 1"]["impact"] == "unlabelled"
    assert "HTTP 502" in labels["Headline 1"]["error"]
    assert all(labels[f"Headline {n}"]["impact"] == "low" for n in range(2, 51))


def test_a_fresh_item_that_always_fails_does_not_hold_back_the_other_fresh_ones(store):
    store.record([item(n) for n in (1, 2, 3)], recorded_at=T0)
    stub = StubClassifier()
    stub.answer = lambda call: (clf.ProviderError("HTTP 502", suspect_item=True)
                                if stub.seen[-1] == "Headline 3"
                                else clf.Classification("low", []))
    classify_loop(store, stub, FakeStop(loops=2), Poster(),
                  now=Clock(T0 + timedelta(seconds=30)))
    assert stub.seen == ["Headline 3", "Headline 2", "Headline 1", "Headline 3"]


def test_a_fresh_item_that_failed_once_is_asked_for_again_before_the_backlog(store):
    """Behind the backlog it would wait out its ten minutes. With one request in
    five failing, that cost a day 77 of its 420 live labels."""
    store.record([item(n) for n in (1, 2, 3)], recorded_at=T0)
    store.record([item(9)], recorded_at=LATE)
    stub = StubClassifier(lambda call: clf.ProviderError("HTTP 502", suspect_item=True)
                          if call == 1 else clf.Classification("low", []))
    classify_loop(store, stub, FakeStop(loops=2), Poster())
    assert stub.seen == ["Headline 9", "Headline 9", "Headline 1", "Headline 2",
                         "Headline 3"]


def test_an_outage_never_gives_an_item_up_however_long_it_is(store):
    """No other item was answered in between, so nothing says it is the item."""
    store.record([item(1), item(2)], recorded_at=T0)
    stub = StubClassifier(clf.ProviderError("HTTP 502", suspect_item=True))
    classify_loop(store, stub, FakeStop(loops=60), Poster())
    assert len(stub.seen) == 60 and label_rows(store) == []


def test_an_outage_after_one_failure_of_the_item_does_not_give_it_up(store):
    """The service answered between its first failure and its second, and never
    after that: this is one strike more, however often the outage fails it."""
    store.record([item(1), item(2)], recorded_at=T0)
    stub = StubClassifier(lambda call: clf.Classification("low", []) if call == 2
                          else clf.ProviderError("HTTP 502", suspect_item=True))
    classify_loop(store, stub, FakeStop(loops=40), Poster())
    assert stub.seen.count("Headline 1") == 40
    assert [i["headline"] for i in store.unlabelled(9)] == ["Headline 1"]


def test_a_quota_or_a_key_is_never_blamed_on_an_item(store):
    """A free model that is busy answers 429 now and then, between good answers."""
    low = clf.Classification("low", [])
    stub, live, fresh, labels, _ = six_hours(store, lambda h: clf.ProviderError(
        "HTTP 429") if h == "Headline 1" else low)
    assert stub.seen.count("Headline 1") > recorder.GIVE_UP_AFTER
    assert labels["Headline 1"] is None and live >= fresh - 1


def test_a_refused_item_does_not_hold_back_a_fresh_one(store):
    sim = Sim(LATE)
    store.record([item(1)], recorded_at=T0)

    def on_call(call):
        sim.advance(LABEL_S)
        if call == 2:
            store.record([item(9)], recorded_at=sim.t)

    stub = StubClassifier(
        lambda call: clf.ProviderError("Groq answered HTTP 429") if call <= 2
        else clf.Classification("low", []), on_call=on_call)
    classify_loop(store, stub, FakeStop(loops=3), Poster(), now=sim)
    assert stub.seen == ["Headline 1", "Headline 1", "Headline 9", "Headline 1"]


def test_the_loop_reads_only_what_it_has_not_loaded_yet(store):
    """Every query after the first starts past the items already in memory, so
    the cost of an iteration does not grow with the history."""
    store.record([item(n) for n in (1, 2, 3)], recorded_at=T0)
    ids = [i["id"] for i in store.items(T0, T0, T0 + timedelta(hours=1), require={})]
    starts = []

    class Spy(NewsStore):
        def unlabelled(self, limit=1, *, after_id=0):
            starts.append(after_id)
            return super().unlabelled(limit, after_id=after_id)

    classify_loop(Spy(store.path), StubClassifier(), FakeStop(loops=1), Poster())
    assert starts[0] == 0 and set(starts[1:]) == {ids[-1]}, starts
    assert len(starts) == 4, "one cheap query per iteration"


def burst(*numbers):
    """Items of `gdelt`, the optional source."""
    return [RawItem(source="gdelt", source_id=f"g{n}", headline=f"Burst {n}", url="u")
            for n in numbers]


def test_a_fresh_item_goes_before_a_newer_one_of_an_optional_source(store):
    store.record([item(1), item(2)], recorded_at=LATE)
    store.record(burst(1, 2), recorded_at=LATE + timedelta(minutes=1))
    stub = StubClassifier()
    classify_loop(store, stub, FakeStop(loops=1), Poster(),
                  now=Clock(LATE + timedelta(minutes=2)))
    assert stub.seen == ["Headline 2", "Headline 1", "Burst 2", "Burst 1"]


def test_a_fresh_item_of_an_optional_source_goes_before_the_backlog(store):
    store.record([item(1)], recorded_at=T0)
    store.record(burst(1, 2), recorded_at=LATE)
    stub = StubClassifier()
    classify_loop(store, stub, FakeStop(loops=1), Poster())
    assert stub.seen == ["Burst 2", "Burst 1", "Headline 1"]


def test_the_backlog_goes_oldest_first_whatever_the_source(store):
    for n in (1, 2):
        store.record([item(n)], recorded_at=T0)
        store.record(burst(n), recorded_at=T0)
    stub = StubClassifier()
    classify_loop(store, stub, FakeStop(loops=1), Poster())
    assert stub.seen == ["Headline 1", "Burst 1", "Headline 2", "Burst 2"]


def test_a_fresh_item_that_failed_once_goes_before_an_optional_source(store):
    store.record([item(1)], recorded_at=LATE)
    store.record(burst(1), recorded_at=LATE)
    stub = StubClassifier(lambda call: clf.ProviderError("HTTP 502", suspect_item=True)
                          if call == 1 else clf.Classification("low", []))
    classify_loop(store, stub, FakeStop(loops=2), Poster())
    assert stub.seen == ["Headline 1", "Headline 1", "Burst 1"]


def test_an_optional_item_that_failed_once_is_asked_for_again_before_the_backlog(store):
    store.record([item(1), item(2)], recorded_at=T0)
    store.record(burst(1), recorded_at=LATE)
    stub = StubClassifier(lambda call: clf.ProviderError("HTTP 502", suspect_item=True)
                          if call == 1 else clf.Classification("low", []))
    classify_loop(store, stub, FakeStop(loops=2), Poster())
    assert stub.seen == ["Burst 1", "Burst 1", "Headline 1", "Headline 2"]


class Mono:
    """A monotonic clock the test moves by hand."""

    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t

    def advance(self, seconds):
        self.t += seconds


def depths(capsys):
    import re

    return [int(n) for n in re.findall(r"queue depth (\d+)", capsys.readouterr().err)]


def test_the_queue_depth_is_logged_once_a_minute(store, capsys):
    store.record([item(n) for n in range(1, 11)], recorded_at=T0)
    mono = Mono()
    stub = StubClassifier(on_call=lambda call: mono.advance(20.0))
    classify_loop(store, stub, FakeStop(loops=1), Poster(), monotonic=mono)
    assert depths(capsys) == [10, 7, 4, 1], "at the start, then every 60 s"


def test_an_empty_queue_is_logged_too_so_a_quiet_minute_shows_the_thread_is_alive(
        store, capsys):
    mono = Mono()

    class Ticking(FakeStop):
        def wait(self, timeout=None):
            mono.advance(timeout)
            return super().wait(timeout)

    classify_loop(store, StubClassifier(), Ticking(loops=25), Poster(), monotonic=mono)
    assert depths(capsys) == [0, 0, 0]


def test_the_queue_depth_line_names_the_classifier(store, capsys):
    store.record([item(1)], recorded_at=T0)
    classify_loop(store, StubClassifier(), FakeStop(loops=1), Poster(), monotonic=Mono())
    assert "news-recorder: classifier: queue depth 1" in capsys.readouterr().err


def queue_of(store, **kw):
    q = recorder.LabelQueue(store, optional=frozenset({"gdelt"}), **kw)
    q.refill()
    return q


def test_the_queue_is_empty_before_anything_is_recorded(store):
    assert queue_of(store).pick(LATE) is None


def test_the_queue_never_holds_a_body(store):
    store.record([RawItem(source="gdelt", headline="Burst", url="https://g.example/1",
                          body="x" * 5000)], recorded_at=T0)
    assert set(queue_of(store).pick(LATE)) == {"id", "source", "headline", "recorded_at"}


def test_done_takes_only_the_item_that_pick_returned(store):
    store.record([item(1), item(2)], recorded_at=T0)
    q = queue_of(store)
    picked = q.pick(LATE)
    other = next(i for i in store.unlabelled(5) if i["id"] != picked["id"])
    with pytest.raises(ValueError, match="pick"):
        q.done(other)
    q.done(picked)


def test_an_item_picked_and_not_done_is_picked_again(store):
    """A refusal leaves it queued, and nothing about the order changes."""
    store.record([item(1), item(2)], recorded_at=T0)
    q = queue_of(store)
    assert q.pick(LATE)["headline"] == q.pick(LATE)["headline"] == "Headline 1"


def test_the_window_edge_is_ten_minutes_after_the_item_was_recorded(store):
    store.record([item(1)], recorded_at=T0)
    store.record([item(2)], recorded_at=T0 + timedelta(minutes=5))
    q = queue_of(store)
    assert q.pick(T0 + timedelta(minutes=9, seconds=59))["headline"] == "Headline 2", \
        "both are inside the window: newest first"
    assert q.pick(T0 + timedelta(minutes=11))["headline"] == "Headline 2", \
        "item 1 has left the window and item 2 has not: the fresh one first"
    assert q.pick(T0 + timedelta(minutes=15, seconds=1))["headline"] == "Headline 1", \
        "both have left it: the backlog, oldest first"


def test_refill_reads_in_chunks_and_loses_nothing(store):
    store.record([item(n) for n in range(1, 8)], recorded_at=T0)
    q = queue_of(store, chunk=3)
    seen = []
    while (picked := q.pick(LATE)) is not None:
        seen.append(picked["headline"])
        q.done(picked)
    assert seen == [f"Headline {n}" for n in range(1, 8)]


def test_the_classifier_loop_labels_a_bad_reply_unlabelled_after_two_attempts(store):
    store.record([item(1), item(2)], recorded_at=T0)
    stub = StubClassifier(clf.ClassifierError("the model's output is not JSON"))
    post = Poster()
    classify_loop(store, stub, FakeStop(loops=1), post)
    assert [impact for _, impact in label_rows(store)] == ["unlabelled", "unlabelled"]
    assert len(stub.seen) == 4, "two attempts per item"
    assert post.cards == [], "a bad reply is about one item; it is not an outage"


def test_a_store_failure_in_the_classifier_loop_propagates(store):
    store.record([item(1)], recorded_at=T0)

    class Broken(NewsStore):
        def label(self, *a, **k):
            raise RuntimeError("disk full")

    with pytest.raises(RuntimeError, match="disk full"):
        classify_loop(Broken(store.path), StubClassifier(), FakeStop(loops=1), Poster())


def test_the_classifier_loop_stops_when_told_to(store):
    stop = FakeStop(loops=0)
    stop.set()
    stub = StubClassifier()
    store.record([item(1)], recorded_at=T0)
    classify_loop(store, stub, stop, Poster())
    assert stub.seen == []


# ------------------------------------------------- the service is down, not the item

def test_every_call_refused_with_401_writes_no_label_and_posts_one_card(store):
    store.record([item(1), item(2)], recorded_at=T0)
    stub = StubClassifier(clf.ProviderError("Groq answered HTTP 401: Invalid API Key"))
    post, stop = Poster(), FakeStop(loops=6)
    classify_loop(store, stub, stop, post)
    assert label_rows(store) == [], "no row for an outage, so nothing is lost for good"
    assert len(post.cards) == 1, "one card when it starts, not one per attempt"
    assert "cannot label" in post.cards[0] and "401" in post.cards[0]
    assert [i["headline"] for i in store.unlabelled(5)] == ["Headline 1", "Headline 2"]
    assert stub.seen == ["Headline 1", "Headline 2"] * 3, "in turn, and none is given up"


def test_the_card_comes_with_the_third_refusal_in_a_row_not_before(store):
    store.record([item(1)], recorded_at=T0)
    stub = StubClassifier(clf.ProviderError("Groq answered HTTP 429"))
    two, three = Poster(), Poster()
    classify_loop(store, stub, FakeStop(loops=2), two)
    classify_loop(store, stub, FakeStop(loops=3), three)
    assert two.cards == [], "one or two refusals are a blip"
    assert len(three.cards) == 1


def test_the_backoff_doubles_from_five_seconds_and_stops_at_five_minutes(store):
    store.record([item(1)], recorded_at=T0)
    stub = StubClassifier(clf.ProviderError("Groq answered HTTP 429"))
    stop = FakeStop(loops=10)
    classify_loop(store, stub, stop, Poster())
    assert stop.delays == [5.0, 10.0, 20.0, 40.0, 80.0, 160.0, 300.0, 300.0, 300.0, 300.0]


def test_a_recovery_posts_one_card_and_the_queue_is_then_labelled(store):
    store.record([item(1), item(2)], recorded_at=T0)
    stub = StubClassifier(lambda call: clf.ProviderError("Groq answered HTTP 429")
                          if call <= 3 else clf.Classification("medium", []))
    post, stop = Poster(), FakeStop(loops=4)
    classify_loop(store, stub, stop, post)
    assert stop.delays == [5.0, 10.0, 20.0, 5.0], "three refusals, then it idles"
    assert [impact for _, impact in label_rows(store)] == ["medium", "medium"]
    assert len(post.cards) == 2
    assert "cannot label" in post.cards[0] and "labelling again" in post.cards[1]


def test_a_blip_of_two_refusals_posts_no_card_at_all_not_even_a_recovery(store):
    store.record([item(1)], recorded_at=T0)
    stub = StubClassifier(lambda call: clf.ProviderError("Groq answered HTTP 429")
                          if call <= 2 else clf.Classification("low", []))
    post, stop = Poster(), FakeStop(loops=3)
    classify_loop(store, stub, stop, post)
    assert [impact for _, impact in label_rows(store)] == ["low"]
    assert post.cards == []


def test_no_recovery_card_when_the_outage_card_never_went_out(store, capsys):
    store.record([item(1)], recorded_at=T0)
    stub = StubClassifier(lambda call: clf.ProviderError("Groq answered HTTP 429")
                          if call <= 3 else clf.Classification("low", []))
    post, stop = Poster(fail=1), FakeStop(loops=4)
    classify_loop(store, stub, stop, post)
    assert post.cards == [], "the red card failed, so there is nothing to turn green"
    assert "was not posted" in capsys.readouterr().err


def test_the_count_and_the_backoff_start_over_after_a_recovery(store):
    store.record([item(1), item(2)], recorded_at=T0)
    refused = clf.ProviderError("HTTP 429")
    answers = {n: refused for n in (1, 2, 3, 5, 6, 7)}
    stub = StubClassifier(lambda call: answers.get(call, clf.Classification("low", [])))
    post, stop = Poster(), FakeStop(loops=7)
    classify_loop(store, stub, stop, post)
    assert stop.delays == [5.0, 10.0, 20.0, 5.0, 10.0, 20.0, 5.0]
    assert len(post.cards) == 4, "down, up, down, up"


def test_a_card_that_cannot_be_posted_is_retried_at_the_next_failure(store, capsys):
    store.record([item(1)], recorded_at=T0)
    stub = StubClassifier(clf.ProviderError("Groq answered HTTP 403"))
    post = Poster(fail=1)
    classify_loop(store, stub, FakeStop(loops=4), post)
    assert len(post.cards) == 1, "the fourth refusal posted what the third could not"
    assert "was not posted" in capsys.readouterr().err


def test_the_outage_is_printed_with_the_wait(store, capsys):
    store.record([item(1)], recorded_at=T0)
    classify_loop(store, StubClassifier(clf.ProviderError("Groq answered HTTP 401")),
                  FakeStop(loops=1), Poster())
    err = capsys.readouterr().err
    assert "HTTP 401" in err and "5" in err


class OpenLimiter:
    def acquire(self):
        pass


def groq_answering(*statuses, message="The model `llama-3.1-8b-instant` has been decommissioned"):
    """A real GroqClassifier over a stub transport. Each request takes the next
    status from `statuses`; the last one repeats. A 200 is a good label."""
    import httpx

    hits, answers = [], list(statuses)

    def handler(request):
        hits.append(request)
        status = answers.pop(0) if len(answers) > 1 else answers[0]
        if status == 200:
            content = json.dumps({"impact": "medium", "markets": ["MNQ"]})
            return httpx.Response(200, json={"choices": [{"message": {"content": content}}]})
        return httpx.Response(status, json={"error": {"message": message}})

    groq = clf.GroqClassifier(clf.Secret("gsk_test_key_0123456789"), limiter=OpenLimiter(),
                              transport=httpx.MockTransport(handler))
    return groq, hits


def test_a_model_groq_no_longer_serves_stops_the_queue_after_two_unlabelled_rows(store):
    """A removed model answers 404 to every item. Read as a fault of each item,
    that turns the whole queue into permanent `unlabelled` rows. After five
    rejections in a row it is an outage: backoff, and a card."""
    store.record([item(n) for n in range(1, 7)], recorded_at=T0)
    groq, hits = groq_answering(404)
    post, stop = Poster(), FakeStop(loops=3)
    classify_loop(store, groq, stop, post)
    assert [impact for _, impact in label_rows(store)] == ["unlabelled", "unlabelled"]
    assert len(hits) == 7, "two attempts for each of two items, then one a wait"
    assert len(store.unlabelled(10)) == 4, "the rest stay queued for when it works again"
    assert stop.delays == [5.0, 10.0, 20.0]
    assert len(post.cards) == 1
    assert "404" in post.cards[0] and "decommissioned" in post.cards[0]


def test_the_queue_is_labelled_again_when_groq_accepts_requests_again(store):
    store.record([item(n) for n in range(1, 7)], recorded_at=T0)
    groq, hits = groq_answering(*([404] * 7), 200)
    post, stop = Poster(), FakeStop(loops=4)
    classify_loop(store, groq, stop, post)
    assert [impact for _, impact in label_rows(store)] == \
        ["unlabelled", "unlabelled", "medium", "medium", "medium", "medium"]
    assert store.unlabelled(10) == []
    assert stop.delays == [5.0, 10.0, 20.0, 5.0]
    assert len(post.cards) == 2 and "labelling again" in post.cards[1]


def openrouter_failing(error, fails):
    """A real OpenRouterClassifier over a stub transport that raises `error` for
    each headline that `fails` picks, and labels the others."""
    import httpx

    asked = []

    def handler(request):
        content = json.loads(request.content)["messages"][1]["content"]
        headline = content.removeprefix("HEADLINE: ").split("\n")[0]
        asked.append(headline)
        if fails(headline):
            raise error
        label = json.dumps({"impact": "low", "markets": []})
        return httpx.Response(200, json={"choices": [{"message": {"content": label}}]})

    client = clf.OpenRouterClassifier(
        clf.Secret("sk-or-v1-test-key"), model="vendor/model:free",
        limiter=OpenLimiter(), transport=httpx.MockTransport(handler))
    return client, asked


def connection_errors():
    import httpx

    return [httpx.RemoteProtocolError("Server disconnected without sending a response."),
            httpx.ReadError("reset"), httpx.ReadTimeout("slow")]


@pytest.mark.parametrize("error", connection_errors(), ids=lambda e: type(e).__name__)
def test_an_old_item_that_always_drops_the_connection_or_times_out_is_ended(store, error):
    """It was never ended: 250 requests and 98 cards in one simulated day."""
    store.record([item(n) for n in range(1, 10)], recorded_at=T0)
    client, asked = openrouter_failing(error, lambda h: h == "Headline 1")
    sim = Sim(LATE)
    arrive = FreshEveryMinute(store, sim)
    classify_loop(store, client, SimStop(sim, 2, arrive), Poster(), now=sim)
    assert recorder.GIVE_UP_AFTER <= asked.count("Headline 1") < 25
    rows = store.items(T0, sim.t, sim.t, require={}, live_only=False)
    [ended] = [r["label"] for r in rows if r["label"]
               and r["label"]["impact"] == "unlabelled"]
    assert type(error).__name__ in ended["error"]
    assert [r["label"] for r in rows if r["headline"] == "Headline 1"] == [ended]


@pytest.mark.parametrize("error", connection_errors(), ids=lambda e: type(e).__name__)
def test_an_outage_that_drops_every_connection_ends_no_item(store, error):
    store.record([item(1), item(2)], recorded_at=T0)
    client, asked = openrouter_failing(error, lambda h: True)
    classify_loop(store, client, FakeStop(loops=60), Poster())
    assert len(asked) == 60 and label_rows(store) == []


# ------------------------------------------------------ a service with a daily quota

def test_a_refusal_that_names_a_longer_wait_is_waited_out(store):
    store.record([item(1)], recorded_at=T0)
    stub = StubClassifier(clf.ProviderError("HTTP 429", wait_s=60.0))
    stop = FakeStop(loops=6)
    classify_loop(store, stub, stop, Poster())
    assert stop.delays == [60.0, 60.0, 60.0, 60.0, 80.0, 160.0], "the longer of the two"


def test_no_service_can_ask_for_more_than_five_minutes(store):
    """The daily quota resets hours later. The loop still asks every five minutes."""
    store.record([item(1)], recorded_at=T0)
    stub = StubClassifier(clf.ProviderError("HTTP 429", wait_s=40_000.0))
    stop = FakeStop(loops=2)
    classify_loop(store, stub, stop, Poster())
    assert stop.delays == [300.0, 300.0]


class Budgeted(StubClassifier):
    requests_per_day, backlog_per_day = 100, 4


def test_the_backlog_stops_at_its_daily_share_and_fresh_items_still_go(store, capsys):
    """21,000 old items would spend the whole daily quota on labels that no
    reader sees, and every fresh headline after that would get none."""
    sim = Sim(LATE)
    store.record([item(n) for n in range(1, 8)], recorded_at=T0)

    def on_call(call):
        sim.advance(LABEL_S)
        if call == 3:
            store.record([item(n) for n in range(100, 107)], recorded_at=sim.t)

    stub = Budgeted(on_call=on_call)
    classify_loop(store, stub, FakeStop(loops=3), Poster(), now=sim)
    assert stub.seen[:3] == ["Headline 1", "Headline 2", "Headline 3"], \
        "a fourth could need two requests, and one is left"
    assert stub.seen[3:] == [f"Headline {n}" for n in range(106, 99, -1)], \
        "a spent share does not stop one fresh item, or seven"
    assert [i["headline"] for i in store.unlabelled(9)] == [
        f"Headline {n}" for n in range(4, 8)], "held, not dropped"
    said = [line for line in capsys.readouterr().err.splitlines() if "held" in line]
    assert len(said) == 1, "once, and not at every idle turn"
    assert "4 items" in said[0] and "00:00 UTC" in said[0]


def test_the_backlog_goes_on_when_the_utc_day_changes(store):
    sim = Sim(LATE)
    store.record([item(n) for n in range(1, 6)], recorded_at=T0)

    class Overnight(FakeStop):
        def wait(self, timeout=None):
            sim.t += timedelta(days=1)
            return super().wait(timeout)

    stub = Budgeted()
    classify_loop(store, stub, Overnight(loops=2), Poster(), now=sim)
    assert stub.seen == [f"Headline {n}" for n in range(1, 6)]


def test_a_restart_does_not_give_the_backlog_a_second_share(store):
    store.record([item(n) for n in range(1, 8)], recorded_at=T0)
    first, second = Budgeted(), Budgeted()
    classify_loop(store, first, FakeStop(loops=1), Poster(), now=Sim(LATE))
    classify_loop(store, second, FakeStop(loops=1), Poster(), now=Sim(LATE))
    assert len(first.seen) == 3 and second.seen == []


def test_the_requests_of_fresh_items_do_not_use_up_the_backlogs_share(store):
    store.record([item(n) for n in range(1, 4)], recorded_at=T0)
    store.record([item(n) for n in range(100, 110)], recorded_at=LATE)
    first, second = Budgeted(), Budgeted()
    classify_loop(store, first, FakeStop(loops=1), Poster(), now=Sim(LATE))
    assert len(first.seen) == 13
    assert store.requests_on("2026-12-15") == (13, 3)


def test_a_day_of_bad_replies_stays_inside_the_request_budget(store):
    """The review's day: 420 fresh items and 1,000 old ones, and no reply is
    usable. It made 1,440 requests when only labels were counted."""
    midnight = datetime(2026, 12, 16, tzinfo=timezone.utc)
    sim = Sim(midnight)
    store.record([RawItem(source="gdelt", source_id=f"o{n}", headline=f"Old {n}", url="u")
                  for n in range(1000)], recorded_at=T0)
    fresh = iter(range(420))

    def arrive():
        while (n := arrive.n) < 420 and midnight + timedelta(seconds=200 * n) <= sim.t:
            arrive.n = next(fresh) + 1
            store.record([RawItem(source="edgar_8k", source_id=f"n{n}",
                                  headline=f"New {n}", url="u")], recorded_at=sim.t)

    arrive.n = 0
    arrive()

    class Bad(StubClassifier):
        requests_per_day = clf.OpenRouterClassifier.requests_per_day
        backlog_per_day = clf.OpenRouterClassifier.backlog_per_day

    stub = Bad(clf.ClassifierError("empty"), on_call=lambda call: (sim.advance(4), arrive()))
    post = Poster()
    classify_loop(store, stub, SimStop(sim, 23.9, arrive), post, now=sim, idle_s=120.0)
    assert arrive.n == 420
    assert len(stub.seen) == 850, "every request counts, a second attempt too"
    assert sum(h.startswith("Old") for h in stub.seen) == 300
    assert len(post.cards) == 1 and "850" in post.cards[0] and "00:00 UTC" in post.cards[0]


def test_a_fresh_item_of_an_optional_source_uses_the_backlogs_share(store, capsys):
    sim = Sim(LATE)
    store.record(burst(*range(10)), recorded_at=LATE)

    def on_call(call):
        if call == 3:
            store.record([item(n) for n in range(5)], recorded_at=sim.t)

    stub = Budgeted(on_call=on_call)
    classify_loop(store, stub, FakeStop(loops=2), Poster(), now=sim)
    assert stub.seen == ["Burst 9", "Burst 8", "Burst 7"] + [
        f"Headline {n}" for n in range(4, -1, -1)]
    assert store.requests_on("2026-12-15") == (8, 3)
    [said] = [line for line in capsys.readouterr().err.splitlines() if "held" in line]
    assert "7 items" in said and "optional" in said


def test_an_item_of_an_optional_source_that_failed_still_uses_the_backlogs_share(store):
    store.record(burst(1), recorded_at=LATE)
    stub = Budgeted(clf.ProviderError("HTTP 502", suspect_item=True))
    classify_loop(store, stub, FakeStop(loops=6), Poster(), now=Sim(LATE))
    assert store.requests_on("2026-12-15") == (3, 3)


def test_the_busiest_gdelt_day_costs_the_other_sources_no_live_label(store):
    """Every GDELT poll of the day returns the most it can, all of it new: 38,400
    items. The other sources bring their busiest weekday, 420 items, 19 of them
    in the second of a GDELT poll, and 130 need a second attempt."""
    midnight = datetime(2026, 12, 16, tzinfo=timezone.utc)
    sim = Sim(midnight)
    store.record([item(f"old {n}") for n in range(1000)], recorded_at=T0)
    per_poll = len(gdelt.QUERIES) * gdelt.MAXRECORDS
    polls = 86_400 // gdelt.INTERVAL_S
    assert (per_poll, polls) == (400, 96)
    due = [(gdelt.INTERVAL_S * p, burst(*range(p * per_poll, (p + 1) * per_poll)))
           for p in range(polls)]
    due += [(200 * n + 7, [item(n)]) for n in range(401)]
    due += [(54_000, [item(n) for n in range(401, 420)])]
    due.sort(key=lambda d: d[0], reverse=True)

    def arrive():
        while due and midnight + timedelta(seconds=due[-1][0]) <= sim.t:
            seconds, items = due.pop()
            store.record(items, recorded_at=midnight + timedelta(seconds=seconds))

    arrive()

    class OpenRouterLike(StubClassifier):
        requests_per_day = clf.OpenRouterClassifier.requests_per_day
        backlog_per_day = clf.OpenRouterClassifier.backlog_per_day
        limiter = clf.RateLimiter(clf.OpenRouterClassifier.rpm, sleep=sim.advance,
                                  clock=lambda: (sim.t - midnight).total_seconds())
        bad = {f"Headline {n}" for n in range(0, 390, 3)}

        def classify(self, headline):
            self.limiter.acquire()
            sim.advance(2)
            arrive()
            self.seen.append(headline)
            if headline in self.bad:
                self.bad.remove(headline)
                raise clf.ClassifierError("empty")
            return clf.Classification("low", [])

    stub = OpenRouterLike()
    assert len(stub.bad) == 130
    classify_loop(store, stub, SimStop(sim, 23.99, arrive), Poster(), now=sim, idle_s=240.0)
    assert not due
    rows = store.items(midnight, sim.t, sim.t, require={}, live_only=False)
    others = [r for r in rows if r["source"] != "gdelt"]
    assert (len(rows) - len(others), len(others)) == (38_400, 420)
    assert all(r["label"] and r["label"]["live"] for r in others)
    total, share = store.requests_on("2026-12-16")
    assert share <= 300 and total - share == 550


def test_a_spent_budget_stops_loudly_drops_nothing_and_resumes_after_midnight(store, capsys):
    class Tiny(StubClassifier):
        requests_per_day, backlog_per_day = 4, 4

    sim = Sim(datetime(2026, 12, 15, 23, 50, tzinfo=timezone.utc))
    store.record([item(n) for n in range(1, 6)], recorded_at=sim.t)
    stub, post = Tiny(), Poster()
    classify_loop(store, stub, SimStop(sim, 9 / 60), post, now=sim)
    assert len(stub.seen) == 3 and len(store.unlabelled(9)) == 2
    assert len(post.cards) == 1 and "00:00 UTC" in post.cards[0]
    assert "4 requests" in capsys.readouterr().err

    again = Tiny()
    classify_loop(store, again, SimStop(sim, 1), post, now=sim)
    assert sorted(stub.seen + again.seen) == [f"Headline {n}" for n in range(1, 6)]
    assert "labelling again" in post.cards[-1]


def test_a_refused_request_is_counted_too(store):
    store.record([item(1)], recorded_at=T0)
    stub = Budgeted(clf.ProviderError("HTTP 503"))
    classify_loop(store, stub, FakeStop(loops=2), Poster())
    assert store.requests_on("2026-12-15") == (2, 2)


def test_groq_has_no_daily_budget_and_writes_no_request_rows(store):
    assert clf.GroqClassifier.requests_per_day is clf.GroqClassifier.backlog_per_day is None
    store.record([item(1)], recorded_at=T0)
    classify_loop(store, StubClassifier(), FakeStop(loops=1), Poster())
    assert store.requests_on("2026-12-15") == (0, 0)


def test_the_openrouter_budget_leaves_room_for_the_trading_agent():
    """1,000 a day for the account. 850 here leaves 150: 100 for the agent and
    50 for a test by hand or a second program. After the
    backlog's 300, 550 are for about 420 fresh items and their second attempts."""
    c = clf.OpenRouterClassifier
    assert (c.requests_per_day, c.backlog_per_day) == (850, 300)


def test_run_starts_the_classifier_beside_the_sources(store):
    store.record([item(1)], recorded_at=T0)
    # The label ends the run. A count of turns would let the source's thread use
    # them all before the classifier's thread has started.
    stop = FakeStop(loops=10 ** 6)
    stub = StubClassifier(on_call=lambda call: stop.set())
    code = recorder.run(store, [source_returning([], name="a")], Poster(),
                        stop=stop, now=Clock(T0 + timedelta(seconds=30)),
                        classifier=stub)
    assert code == 0
    assert stub.seen == ["Headline 1"]


def test_a_dying_classifier_stops_the_process_with_a_failure(store, capsys):
    store.record([item(1)], recorded_at=T0)

    class Broken(NewsStore):
        def label(self, *a, **k):
            raise RuntimeError("database is locked")

    code = recorder.run(Broken(store.path), [source_returning([], name="a")], Poster(),
                        stop=FakeStop(loops=10 ** 6), now=Clock(),
                        classifier=StubClassifier())
    assert code == 1
    assert "classifier worker died" in capsys.readouterr().err


# ------------------------------------------------------- NEWS_CLASSIFIER switch

def test_main_starts_the_classifier_when_the_setting_says_groq(env, monkeypatch):
    monkeypatch.setenv("NEWS_CLASSIFIER", "groq")
    seen = {}
    monkeypatch.setattr(recorder, "run",
                        lambda store, sources, post, **kw: seen.update(kw) or 0)
    assert recorder.main([]) == 0
    assert seen["classifier"].name.startswith("groq:")


@pytest.fixture
def openrouter_env(env, monkeypatch):
    monkeypatch.setenv("NEWS_CLASSIFIER", "openrouter")
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-v1-test-1234567890")
    monkeypatch.setenv("NEWS_OPENROUTER_MODEL", "vendor/model-1:free")
    monkeypatch.delenv("GROQ_API_KEY")


def test_main_starts_openrouter_without_a_groq_key(openrouter_env, monkeypatch):
    seen = {}
    monkeypatch.setattr(recorder, "run",
                        lambda store, sources, post, **kw: seen.update(kw) or 0)
    assert recorder.main([]) == 0
    assert seen["classifier"].name == "openrouter:vendor/model-1:free"


def test_main_refuses_to_start_with_a_model_that_is_not_free(
        openrouter_env, monkeypatch, capsys):
    monkeypatch.setenv("NEWS_OPENROUTER_MODEL", "vendor/model-1")
    monkeypatch.setattr(recorder, "run", lambda *a, **k: pytest.fail("it started"))
    assert recorder.main([]) == 2
    err = capsys.readouterr().err
    assert "NEWS_OPENROUTER_MODEL" in err and ":free" in err


@pytest.mark.parametrize("name", ["OPENROUTER_API_KEY", "NEWS_OPENROUTER_MODEL"])
def test_main_refuses_openrouter_without_a_setting_and_never_uses_groq_instead(
        openrouter_env, monkeypatch, capsys, name):
    monkeypatch.setenv("GROQ_API_KEY", "gsk_test_key_1234567890")
    monkeypatch.delenv(name)
    monkeypatch.setattr(recorder, "run", lambda *a, **k: pytest.fail("it started"))
    assert recorder.main([]) == 2
    assert name in capsys.readouterr().err


def test_groq_without_a_key_still_refuses_to_start_when_the_setting_says_groq(
        env, monkeypatch, capsys):
    """A missing key never switches the classifier off. Only `off` does."""
    monkeypatch.setenv("NEWS_CLASSIFIER", "groq")
    monkeypatch.delenv("GROQ_API_KEY")
    monkeypatch.setattr(recorder, "run", lambda *a, **k: pytest.fail("it started"))
    assert recorder.main([]) == 2
    assert "GROQ_API_KEY" in capsys.readouterr().err


@pytest.mark.parametrize("value", ["none", "false", "no", "gorq"])
def test_main_refuses_a_classifier_setting_that_is_neither_groq_nor_off(
        env, monkeypatch, capsys, value):
    monkeypatch.setenv("NEWS_CLASSIFIER", value)
    monkeypatch.setattr(recorder, "run", lambda *a, **k: pytest.fail("it started"))
    assert recorder.main([]) == 2
    err = capsys.readouterr().err
    assert "NEWS_CLASSIFIER" in err and "groq" in err and "off" in err


@pytest.mark.parametrize("key", [None, "gsk_test_key_1234567890"])
def test_off_runs_the_recorder_with_no_classifier_and_needs_no_key(
        env, monkeypatch, capsys, key):
    monkeypatch.setenv("NEWS_CLASSIFIER", "off")
    if key is None:
        monkeypatch.delenv("GROQ_API_KEY")
    seen = {}

    def fake_run(store, sources, post, **kwargs):
        seen.update(kwargs, names=[s.name for s in sources])
        return 0

    monkeypatch.setattr(clf.GroqClassifier, "from_env",
                        classmethod(lambda cls, **kw: pytest.fail("the classifier was built")))
    monkeypatch.setattr(recorder, "run", fake_run)
    assert recorder.main([]) == 0
    assert seen["classifier"] is None
    assert seen["names"], "the sources still run"
    captured = capsys.readouterr()
    off_lines = [line for line in captured.err.splitlines() if "classifier" in line]
    assert len(off_lines) == 1, "one line says so, and no more"
    assert "off" in off_lines[0] and "NEWS_CLASSIFIER" in off_lines[0]
    assert "labelling with" not in captured.out, "the start line must not claim labels"
    assert "recording" in captured.out


def test_off_starts_no_classifier_thread_and_writes_no_label(store):
    store.record([item(1)], recorded_at=T0)
    names = []

    class Spy(FakeSource):
        def fetch(self, since):
            names.append({t.name for t in recorder.threading.enumerate()})
            return super().fetch(since)

    spy = Spy("a", 60, [])
    code = recorder.run(store, [spy], Poster(), stop=FakeStop(loops=2),
                        now=Clock(T0 + timedelta(seconds=30)), classifier=None)
    assert code == 0
    assert names and all("classifier" not in seen for seen in names)
    assert store.unlabelled(10, after_id=0), "the item is still waiting, by design"
    assert label_rows(store) == []


# --------------------------------------------------------------------- --health

def fresh_log(store, now, *, skip=()):
    from news.sources import all_sources

    for source in all_sources():
        if source.name not in skip:
            store.log_poll(source.name, now - timedelta(seconds=1), now, 1)


def test_health_exits_zero_when_every_source_polled_inside_three_intervals(
        store, monkeypatch, capsys):
    monkeypatch.setenv("NEMO_NEWS_DB", store.path)
    fresh_log(store, datetime.now(timezone.utc))
    assert recorder.main(["--health"]) == 0


def test_health_exits_one_naming_the_stale_sources(store, monkeypatch, capsys):
    monkeypatch.setenv("NEMO_NEWS_DB", store.path)
    fresh_log(store, datetime.now(timezone.utc), skip=("edgar_8k",))
    assert recorder.main(["--health"]) == 1
    err = capsys.readouterr().err
    assert "edgar_8k" in err and "finnhub_general" not in err


def test_health_exits_zero_and_says_degraded_when_only_an_optional_source_is_stale(
        store, monkeypatch, capsys):
    monkeypatch.setenv("NEMO_NEWS_DB", store.path)
    now = datetime.now(timezone.utc)
    fresh_log(store, now, skip=("gdelt",))
    store.log_poll("gdelt", now - timedelta(seconds=2), now, 0, error="HTTP 429")
    assert recorder.main(["--health"]) == 0
    err = capsys.readouterr().err
    assert "degraded" in err and "gdelt" in err and "optional" in err
    assert "finnhub_general" not in err


def test_health_exits_one_when_a_required_and_an_optional_source_are_both_stale(
        store, monkeypatch, capsys):
    monkeypatch.setenv("NEMO_NEWS_DB", store.path)
    fresh_log(store, datetime.now(timezone.utc), skip=("gdelt", "rss:fed-press"))
    assert recorder.main(["--health"]) == 1
    err = capsys.readouterr().err
    assert "gdelt" in err and "rss:fed-press" in err


def test_a_healthy_recorder_prints_nothing(store, monkeypatch, capsys):
    monkeypatch.setenv("NEMO_NEWS_DB", store.path)
    fresh_log(store, datetime.now(timezone.utc))
    assert recorder.main(["--health"]) == 0
    assert capsys.readouterr().err == ""


def test_health_needs_none_of_the_keys_the_recorder_needs_to_start(
        store, monkeypatch):
    for name in ("SEC_EMAIL", "FINNHUB_API_KEY", "GROQ_API_KEY",
                 "NEMO_DISCORD_OPS_WEBHOOK_URL"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("NEMO_NEWS_DB", store.path)
    fresh_log(store, datetime.now(timezone.utc))
    assert recorder.main(["--health"]) == 0


def test_health_on_a_missing_database_is_a_failure(monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("NEMO_NEWS_DB", str(tmp_path / "nope.db"))
    assert recorder.main(["--health"]) == 1
    assert "nope.db" in capsys.readouterr().err


def test_an_unknown_argument_is_refused(capsys):
    with pytest.raises(SystemExit) as raised:
        recorder.main(["--bogus"])
    assert raised.value.code == 2


# ----------------------------------------------- GDELT refused for ever: one card

def gdelt_source(answer):
    """The real GDELT adapter with its backoff, over a scripted HTTP answer."""
    requests = []

    def get(url, *, params=None, headers=None, **kwargs):
        requests.append(params["query"])
        result = answer()
        if isinstance(result, Exception):
            raise result
        return json.dumps(result).encode()

    inner = lambda since: gdelt.fetch(since, get=get, sleep=lambda s: None,
                                      now=lambda: T0)
    return Source("gdelt", 900, gdelt.Backoff(inner), optional=True), requests


def refused_429():
    return HttpStatusError(429, "api.gdeltproject.org/api/v2/doc/doc: HTTP 429")


def test_every_skipped_gdelt_poll_is_a_failure_in_the_run_log(store, capsys):
    source, requests = gdelt_source(refused_429)
    clock = Clock()
    for _ in range(8):
        recorder.poll_once(store, source, now=clock)
    assert store.trailing_failures("gdelt") == 8, "a skipped poll is a failed poll"
    assert store.last_success("gdelt") is None, "no skipped poll is faked as a success"
    assert len(requests) == 4 * 4, "polls 0, 1, 3 and 7 asked, the rest skipped"
    assert "skipped" in capsys.readouterr().err


def test_gdelt_refused_for_ever_posts_one_card_not_one_per_poll(store):
    source, requests = gdelt_source(refused_429)
    post = Poster()
    stop = FakeStop(loops=60)
    recorder.run_source(store, source, post, stop, now=Clock(), monotonic=lambda: 0.0)
    assert len(post.cards) == 1
    assert "gdelt failed **3** polls in a row" in post.cards[0] and "HTTP 429" in post.cards[0]
    assert store.trailing_failures("gdelt") == 60
    assert len(requests) == 4 * 7, "requests at polls 0, 1, 3, 7, 15, 31 and 47 only"


def test_gdelt_answering_again_posts_the_one_green_card(store):
    answers = itertools.chain([refused_429()] * 12, itertools.repeat({"articles": []}))
    source, _ = gdelt_source(lambda: next(answers))
    post = Poster()
    stop = FakeStop(loops=20)
    recorder.run_source(store, source, post, stop, now=Clock(), monotonic=lambda: 0.0)
    assert len(post.cards) == 2
    assert "failed **3** polls in a row" in post.cards[0]
    assert "gdelt is polling again" in post.cards[1]
    assert store.last_success("gdelt") is not None
