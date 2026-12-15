"""The recorder loop: poll, log, and tell #ops when a source stays down."""
from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone

import pytest

from news import recorder
from news.sources import PartialFetch, SourceError
from news.store import NewsStore, RawItem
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

    def __init__(self, name, interval_s, result):
        self.name, self.interval_s, self.result = name, interval_s, result
        self.calls = []

    def fetch(self, since):
        self.calls.append(since)
        if isinstance(self.result, BaseException):
            raise self.result
        return list(self.result)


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
    """What `label_item` needs from a classifier: a name, a version, `classify`."""

    name, version = "groq:stub", "v-test"

    def __init__(self, answer=None):
        self.answer = answer or clf.Classification("high", ["MNQ"])
        self.seen = []

    def classify(self, headline):
        self.seen.append(headline)
        if isinstance(self.answer, BaseException):
            raise self.answer
        return self.answer


def test_unlabelled_returns_items_with_no_label_newest_first(store):
    store.record([item(n) for n in (1, 2, 3)], recorded_at=T0)
    ids = [i["id"] for i in store.items(T0, T0, T0 + timedelta(hours=1), require={})]
    store.label(ids[1], impact="low", markets=[], classifier="groq:m",
                classifier_version="v", labelled_at=T0)
    assert [i["headline"] for i in store.unlabelled(10)] == ["Headline 3", "Headline 1"]
    assert [i["headline"] for i in store.unlabelled(1)] == ["Headline 3"]


def test_an_item_labelled_unlabelled_is_not_picked_again(store):
    store.record([item(1)], recorded_at=T0)
    only = store.unlabelled(1)[0]
    store.label(only["id"], impact="unlabelled", markets=[], classifier="groq:m",
                classifier_version="v", error="HTTP 503", labelled_at=T0)
    assert store.unlabelled(5) == []


def test_the_classifier_loop_labels_the_newest_first_one_label_each(store):
    store.record([item(n) for n in (1, 2, 3)], recorded_at=T0)
    stub = StubClassifier()
    stop = FakeStop(loops=1)
    recorder.run_classifier(store, stub, stop, now=Clock(T0 + timedelta(seconds=30)),
                            idle_s=5.0)
    assert stub.seen == ["Headline 3", "Headline 2", "Headline 1"]
    assert store.unlabelled(5) == []
    assert stop.delays == [5.0], "it waits when nothing is left to label"


def test_the_classifier_loop_survives_a_failing_classifier(store):
    store.record([item(1), item(2)], recorded_at=T0)
    stub = StubClassifier(clf.ClassifierError("Groq answered HTTP 503"))
    recorder.run_classifier(store, stub, FakeStop(loops=1), now=Clock(T0), idle_s=1.0)
    labels = [i["label"] for i in store.items(T0, T0, T0 + timedelta(hours=1),
                                             require={})]
    assert [lab["impact"] for lab in labels] == ["unlabelled", "unlabelled"]
    assert len(stub.seen) == 4, "two attempts per item"


def test_a_store_failure_in_the_classifier_loop_propagates(store):
    store.record([item(1)], recorded_at=T0)

    class Broken(NewsStore):
        def label(self, *a, **k):
            raise RuntimeError("disk full")

    with pytest.raises(RuntimeError, match="disk full"):
        recorder.run_classifier(Broken(store.path), StubClassifier(),
                                FakeStop(loops=1), now=Clock(), idle_s=1.0)


def test_the_classifier_loop_stops_when_told_to(store):
    stop = FakeStop(loops=0)
    stop.set()
    stub = StubClassifier()
    store.record([item(1)], recorded_at=T0)
    recorder.run_classifier(store, stub, stop, now=Clock(), idle_s=1.0)
    assert stub.seen == []


def test_run_starts_the_classifier_beside_the_sources(store):
    store.record([item(1)], recorded_at=T0)
    stub = StubClassifier()
    stop = FakeStop(loops=3)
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
    fresh_log(store, datetime.now(timezone.utc), skip=("gdelt",))
    assert recorder.main(["--health"]) == 1
    err = capsys.readouterr().err
    assert "gdelt" in err and "finnhub_general" not in err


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
