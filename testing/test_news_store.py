"""The news store: append-only rows, three times per item, reads as of a moment.

The rules copy `research/pit_store.py`: nothing is overwritten, a reader sees
only what was recorded by its `known_at`, and a span with no poll is an error
and never an empty answer. Every fixture here is made up.
"""
from __future__ import annotations

import sqlite3
from datetime import datetime, timedelta, timezone

import pytest

from news.store import (NewsStore, NoRecord, RawItem, iso_utc, parse_published)

T0 = datetime(2026, 12, 15, 14, 0, 0, tzinfo=timezone.utc)


def at(minutes: float = 0.0) -> datetime:
    return T0 + timedelta(minutes=minutes)


@pytest.fixture
def store(tmp_path):
    news = NewsStore(tmp_path / "news.db")
    news.init_schema()
    return news


def item(headline="Fed holds rates", *, source="finnhub_general",
         source_id="100", url="https://example.com/a", **extra):
    return RawItem(source=source, source_id=source_id, headline=headline,
                   url=url, **extra)


# ------------------------------------------------------------------- schema

def test_the_schema_has_its_tables_in_wal_mode(store):
    conn = sqlite3.connect(store.path)
    tables = {row[0] for row in conn.execute(
        "SELECT name FROM sqlite_master WHERE type = 'table'")}
    mode = conn.execute("PRAGMA journal_mode").fetchone()[0]
    conn.close()
    assert {"news_item", "news_label", "run_log", "classifier_request"} <= tables
    assert mode == "wal"


def test_init_schema_can_run_twice(store):
    store.init_schema()


@pytest.mark.parametrize("table", ["news_item", "news_label", "run_log",
                                   "classifier_request"])
@pytest.mark.parametrize("statement", ["UPDATE {t} SET id = id", "DELETE FROM {t}"])
def test_no_row_can_be_changed_or_removed(store, table, statement):
    """A row records what was seen at a moment. Update it and the store stops
    being evidence of what was known and becomes evidence of what is known."""
    store.record([item()], recorded_at=at())
    item_id = store.items(at(-1), at(1), at(1), require={})[0]["id"]
    store.label(item_id, impact="high", markets=["MNQ"], classifier="groq:m",
                classifier_version="v1", labelled_at=at(1))
    store.log_poll("finnhub_general", at(), at(0.1), 1)
    store.log_request(at(), backlog=False)
    conn = sqlite3.connect(store.path)
    with pytest.raises(sqlite3.IntegrityError, match="append-only"):
        conn.execute(statement.format(t=table))
    conn.close()


# ------------------------------------------------------------------- record

def test_record_returns_the_new_ids_and_stamps_utc(store):
    ids = store.record([item(), item("Oil jumps", source_id="101")],
                       recorded_at=at())
    assert len(ids) == 2
    rows = store.items(at(-1), at(1), at(1), require={})
    assert [r["recorded_at"] for r in rows] == ["2026-12-15T14:00:00.000000Z"] * 2


def test_an_unchanged_refetch_writes_nothing(store):
    store.record([item()], recorded_at=at())
    assert store.record([item()], recorded_at=at(1)) == []
    assert len(store.items(at(-1), at(5), at(5), require={})) == 1


def test_a_changed_headline_adds_a_row_that_supersedes_the_old_one(store):
    first, = store.record([item("Fed holds rates")], recorded_at=at())
    second, = store.record([item("Fed holds rates, signals cut")],
                           recorded_at=at(2))
    rows = {r["id"]: r for r in store.items(at(-1), at(5), at(5), require={})}
    assert set(rows) == {first, second}, "both rows stay"
    assert rows[first]["supersedes"] is None
    assert rows[second]["supersedes"] == first
    assert rows[first]["headline"] == "Fed holds rates"


def test_a_changed_url_supersedes_too(store):
    first, = store.record([item()], recorded_at=at())
    second, = store.record([item(url="https://example.com/b")], recorded_at=at(1))
    rows = {r["id"]: r for r in store.items(at(-1), at(5), at(5), require={})}
    assert rows[second]["supersedes"] == first


def test_a_second_edit_supersedes_the_latest_row(store):
    store.record([item("one")], recorded_at=at())
    second, = store.record([item("two")], recorded_at=at(1))
    third, = store.record([item("three")], recorded_at=at(2))
    rows = {r["id"]: r for r in store.items(at(-1), at(5), at(5), require={})}
    assert rows[third]["supersedes"] == second


def test_a_revert_to_an_earlier_headline_is_a_new_row_that_supersedes_the_latest(store):
    """A, then B, then A again. Skipping the last as "seen before" leaves the
    store saying B after the source went back to A."""
    first, = store.record([item("Fed holds rates")], recorded_at=at())
    second, = store.record([item("Fed holds rates, signals cut")], recorded_at=at(1))
    third, = store.record([item("Fed holds rates")], recorded_at=at(2))
    assert len({first, second, third}) == 3
    rows = {r["id"]: r for r in store.items(at(-1), at(5), at(5), require={})}
    assert rows[third]["headline"] == "Fed holds rates"
    assert rows[third]["supersedes"] == second
    seen_at_one = store.items(at(-1), at(5), at(1.5), require={})
    assert [r["id"] for r in seen_at_one] == [first, second], \
        "a reader as of before the revert does not see it"


def test_a_revert_of_the_url_is_a_new_row_too(store):
    store.record([item(url="https://example.com/a")], recorded_at=at())
    second, = store.record([item(url="https://example.com/b")], recorded_at=at(1))
    third, = store.record([item(url="https://example.com/a")], recorded_at=at(2))
    rows = {r["id"]: r for r in store.items(at(-1), at(5), at(5), require={})}
    assert rows[third]["supersedes"] == second


def test_a_repeat_of_the_latest_version_writes_nothing_after_a_revert(store):
    store.record([item("A")], recorded_at=at())
    store.record([item("B")], recorded_at=at(1))
    store.record([item("A")], recorded_at=at(2))
    assert store.record([item("A")], recorded_at=at(3)) == []
    assert len(store.items(at(-1), at(5), at(5), require={})) == 3


def test_a_revert_inside_one_batch_follows_the_batch_order(store):
    ids = store.record([item("A"), item("B"), item("A")], recorded_at=at())
    assert len(ids) == 3


def test_an_item_without_an_id_is_keyed_on_its_url_and_headline(store):
    bare = RawItem(source="gdelt", headline="Tariffs rise",
                   url="https://example.com/t")
    first, = store.record([bare], recorded_at=at())
    assert store.record([bare], recorded_at=at(1)) == []
    other = RawItem(source="gdelt", headline="Tariffs fall",
                    url="https://example.com/t")
    second, = store.record([other], recorded_at=at(2))
    rows = {r["id"]: r for r in store.items(at(-1), at(5), at(5), require={})}
    assert rows[second]["supersedes"] is None, \
        "without a source id a new headline is a new item"
    assert rows[first]["source_id"] != rows[second]["source_id"]


def test_a_duplicate_inside_one_batch_is_written_once(store):
    assert len(store.record([item(), item()], recorded_at=at())) == 1


def test_the_same_story_from_two_sources_is_two_rows(store):
    ids = store.record([item(source="finnhub_general"),
                        item(source="rss:federal_reserve")], recorded_at=at())
    assert len(ids) == 2


def test_tickers_and_body_are_kept(store):
    store.record([item(tickers=["AAPL", "MSFT"], body="text")], recorded_at=at())
    row, = store.items(at(-1), at(1), at(1), require={})
    assert row["tickers"] == ["AAPL", "MSFT"]
    assert row["body"] == "text"


def test_recorded_at_defaults_to_the_utc_clock(store):
    before = datetime.now(timezone.utc)
    store.record([item()])
    row, = store.items(before - timedelta(seconds=1),
                       datetime.now(timezone.utc) + timedelta(seconds=1),
                       datetime.now(timezone.utc) + timedelta(seconds=1),
                       require={})
    assert before.isoformat()[:16] <= row["recorded_at"][:16]
    assert row["recorded_at"].endswith("Z")


def test_a_naive_time_is_refused(store):
    with pytest.raises(ValueError, match="timezone"):
        store.record([item()], recorded_at=datetime(2026, 12, 15, 14, 0))


# ------------------------------------------------------------ published time

@pytest.mark.parametrize("raw, expected", [
    ("2026-12-15T09:00:00-05:00", "2026-12-15T14:00:00.000000Z"),
    ("2026-12-15T14:00:00Z", "2026-12-15T14:00:00.000000Z"),
    ("Tue, 15 Dec 2026 09:00:00 -0500", "2026-12-15T14:00:00.000000Z"),
    ("Tue, 15 Dec 2026 14:00:00 GMT", "2026-12-15T14:00:00.000000Z"),
    ("20261215T140000Z", "2026-12-15T14:00:00.000000Z"),
    ("1797343200", "2026-12-15T14:00:00.000000Z"),
])
def test_published_time_is_parsed_to_utc(raw, expected):
    assert parse_published(raw) == expected


@pytest.mark.parametrize("raw", [
    None, "", "yesterday", "2026-12-15T09:00:00", "Tue, 15 Dec 2026 09:00:00 -0000",
])
def test_a_time_that_does_not_parse_or_has_no_zone_is_none(raw):
    """A naive timestamp is not guessed into a zone."""
    assert parse_published(raw) is None


def test_the_raw_text_is_kept_when_it_does_not_parse(store):
    store.record([item(published_raw="yesterday")], recorded_at=at())
    row, = store.items(at(-1), at(1), at(1), require={})
    assert row["published_raw"] == "yesterday"
    assert row["published_utc"] is None


def test_the_raw_text_is_kept_when_it_parses(store):
    store.record([item(published_raw="2026-12-15T09:00:00-05:00")],
                 recorded_at=at())
    row, = store.items(at(-1), at(1), at(1), require={})
    assert row["published_raw"] == "2026-12-15T09:00:00-05:00"
    assert row["published_utc"] == "2026-12-15T14:00:00.000000Z"


def test_iso_utc_is_fixed_width():
    assert iso_utc(T0) == "2026-12-15T14:00:00.000000Z"
    assert iso_utc("2026-12-15T09:00:00-05:00") == "2026-12-15T14:00:00.000000Z"


def test_norecord_is_an_exception_type():
    assert issubclass(NoRecord, Exception)


# ------------------------------------------------------------------- as of

def test_an_item_recorded_after_known_at_is_invisible(store):
    """An item published at 09:00 and recorded at 09:20 did not exist at 09:10."""
    store.record([item(published_raw="2026-12-15T09:00:00-05:00")],
                 recorded_at=at(20))
    assert store.items(at(-60), at(60), at(10), require={}) == []
    assert len(store.items(at(-60), at(60), at(20), require={})) == 1


def test_published_time_is_never_the_filter(store):
    """Published long ago, recorded now: a read of the recent span sees it."""
    store.record([item(published_raw="2026-12-01T09:00:00-05:00")],
                 recorded_at=at())
    assert len(store.items(at(-1), at(1), at(1), require={})) == 1


def test_the_span_filters_on_recorded_at_and_is_oldest_first(store):
    store.record([item("c", source_id="3")], recorded_at=at(30))
    store.record([item("a", source_id="1")], recorded_at=at(10))
    store.record([item("b", source_id="2")], recorded_at=at(20))
    rows = store.items(at(5), at(25), at(60), require={})
    assert [r["headline"] for r in rows] == ["a", "b"]


def test_a_time_without_a_zone_is_refused_by_a_read(store):
    with pytest.raises(ValueError, match="timezone"):
        store.items(datetime(2026, 12, 15), at(1), at(1), require={})


def test_require_has_no_default(store):
    """A caller that forgets coverage must fail, not get 'no news'."""
    with pytest.raises(TypeError):
        store.items(at(), at(1), at(1))


# ------------------------------------------------------------------ labels

def label(store, item_id, *, impact="high", markets=("MNQ",), version="v1",
          minutes=1.0, error=None):
    return store.label(item_id, impact=impact, markets=list(markets),
                       classifier="groq:test", classifier_version=version,
                       labelled_at=at(minutes), error=error)


def test_a_label_written_after_known_at_is_invisible_but_its_item_is_not(store):
    item_id, = store.record([item()], recorded_at=at())
    label(store, item_id, minutes=5)
    seen = store.items(at(-1), at(60), at(3), require={})
    assert [r["id"] for r in seen] == [item_id]
    assert seen[0]["label"] is None
    assert store.items(at(-1), at(60), at(6), require={})[0]["label"]["impact"] == "high"


def test_an_item_carries_its_label_fields(store):
    item_id, = store.record([item()], recorded_at=at())
    label(store, item_id, markets=("MNQ", "MGC"))
    got = store.items(at(-1), at(60), at(60), require={})[0]["label"]
    assert got["impact"] == "high"
    assert got["markets"] == ["MNQ", "MGC"]
    assert got["classifier"] == "groq:test"
    assert got["classifier_version"] == "v1"
    assert got["labelled_at"] == "2026-12-15T14:01:00.000000Z"
    assert got["live"] is True
    assert got["error"] is None


def test_the_newest_visible_label_wins(store):
    item_id, = store.record([item()], recorded_at=at())
    label(store, item_id, impact="low", minutes=1)
    label(store, item_id, impact="high", minutes=2)
    assert store.items(at(-1), at(60), at(60), require={})[0]["label"]["impact"] == "high"
    assert store.items(at(-1), at(60), at(1.5), require={})[0]["label"]["impact"] == "low"


def test_a_label_for_an_unknown_item_is_refused(store):
    with pytest.raises(ValueError, match="no news item"):
        label(store, 999)


@pytest.mark.parametrize("bad", ["urgent", "", "HIGH"])
def test_an_unknown_impact_is_refused(store, bad):
    item_id, = store.record([item()], recorded_at=at())
    with pytest.raises(sqlite3.IntegrityError):
        label(store, item_id, impact=bad)


def test_a_label_without_a_classifier_version_is_refused(store):
    item_id, = store.record([item()], recorded_at=at())
    with pytest.raises(ValueError, match="classifier_version"):
        label(store, item_id, version="")


def test_a_label_inside_ten_minutes_is_live_and_a_later_one_is_not(store):
    """A re-label of old items by a newer classifier was made with hindsight."""
    item_id, = store.record([item()], recorded_at=at())
    label(store, item_id, minutes=10)
    label(store, item_id, minutes=10.01, version="v2")
    labels = [store.items(at(-1), at(99), at(m), require={})[0]["label"]
              for m in (10, 11)]
    assert labels[0]["live"] is True
    assert labels[1]["live"] is True, "the newest live label still wins"
    everything = store.items(at(-1), at(99), at(99), require={}, live_only=False)
    assert everything[0]["label"]["live"] is False
    assert everything[0]["label"]["classifier_version"] == "v2"


def test_live_only_is_the_default_and_hides_a_relabel(store):
    item_id, = store.record([item()], recorded_at=at())
    label(store, item_id, impact="low", minutes=1)
    label(store, item_id, impact="high", minutes=600, version="v2")
    default = store.items(at(-1), at(99), at(700), require={})[0]["label"]
    assert (default["impact"], default["classifier_version"]) == ("low", "v1")
    asked = store.items(at(-1), at(99), at(700), require={}, live_only=False)[0]
    assert asked["label"]["impact"] == "high"


def test_classifier_version_pins_the_label(store):
    item_id, = store.record([item()], recorded_at=at())
    label(store, item_id, impact="low", minutes=1, version="v1")
    label(store, item_id, impact="high", minutes=2, version="v2")
    one = store.items(at(-1), at(99), at(99), require={}, classifier_version="v1")
    assert one[0]["label"]["impact"] == "low"
    none = store.items(at(-1), at(99), at(99), require={}, classifier_version="v9")
    assert none[0]["label"] is None


def rows_for(store, **filters):
    return [r["headline"] for r in store.items(at(-1), at(99), at(99),
                                               require={}, **filters)]


@pytest.fixture
def labelled(store):
    for n, (impact, markets) in enumerate([
            ("high", ["MNQ"]), ("medium", ["MGC"]), ("low", ["MNQ"]),
            ("unlabelled", []), (None, None)], start=1):
        item_id, = store.record([item(f"h-{impact}", source_id=str(n))],
                                recorded_at=at(n * 0.1))
        if impact:
            label(store, item_id, impact=impact, markets=markets or [],
                  error="schema" if impact == "unlabelled" else None)
    return store


def test_no_filter_returns_everything_including_unlabelled(labelled):
    assert rows_for(labelled) == ["h-high", "h-medium", "h-low",
                                  "h-unlabelled", "h-None"]


def test_min_impact_keeps_at_or_above_and_keeps_unlabelled(labelled):
    """An item the classifier could not label is never read as low impact."""
    assert rows_for(labelled, min_impact="high") == ["h-high", "h-unlabelled"]
    assert rows_for(labelled, min_impact="medium") == [
        "h-high", "h-medium", "h-unlabelled"]


def test_an_item_with_no_label_is_dropped_when_a_filter_is_set(labelled):
    assert "h-None" not in rows_for(labelled, min_impact="low")
    assert "h-None" not in rows_for(labelled, markets=["MNQ"])


def test_markets_matches_the_label_and_keeps_unlabelled(labelled):
    assert rows_for(labelled, markets=["MGC"]) == ["h-medium", "h-unlabelled"]
    assert rows_for(labelled, markets=["mnq"]) == ["h-high", "h-low", "h-unlabelled"]


def test_the_unlabelled_error_is_kept(labelled):
    rows = labelled.items(at(-1), at(99), at(99), require={})
    bad = next(r for r in rows if r["headline"] == "h-unlabelled")
    assert bad["label"]["error"] == "schema"


def test_an_unknown_min_impact_is_refused(store):
    with pytest.raises(ValueError, match="min_impact"):
        store.items(at(), at(1), at(1), require={}, min_impact="urgent")


# ----------------------------------------------------------------- coverage

INTERVAL = 60.0   # seconds; over 2 x this plus 30 s with no good poll is a gap


def polls(store, source, minutes, *, error=None):
    for m in minutes:
        store.log_poll(source, at(m - 0.01), at(m), 1, error=error)


def cover(store, start, end, *, source="finnhub_general", known=None):
    return store.coverage(source, at(start), at(end), interval_s=INTERVAL,
                          known_at=at(known if known is not None else end))


def test_a_span_with_a_poll_every_interval_is_covered(store):
    polls(store, "finnhub_general", range(0, 31))
    got = cover(store, 5, 25)
    assert got.covered and got.gaps == ()
    assert got.polls == 20


def test_a_long_gap_is_a_gap_with_its_bounds(store):
    polls(store, "finnhub_general", [0, 1, 2, 3, 10, 11, 12])
    got = cover(store, 0, 12)
    assert not got.covered
    assert got.gaps == (("2026-12-15T14:03:00.000000Z", "2026-12-15T14:10:00.000000Z"),)


@pytest.mark.parametrize("source, interval, limit", [
    ("finnhub_general", 60, 150),
    ("gdelt", 900, 1830),
])
def test_the_limit_is_two_intervals_plus_thirty_seconds(store, source, interval, limit):
    """Exactly the limit is covered and a millisecond more is a gap. The grace is
    30 s for every source: it does not grow with the interval."""
    def covered(name, seconds):
        end = at() + timedelta(seconds=seconds)
        for moment in (at(), end):
            store.log_poll(name, moment - timedelta(seconds=1), moment, 1)
        return store.coverage(name, at(), end, interval_s=interval, known_at=end).covered

    assert covered(source, limit)
    assert not covered(f"{source}-late", limit + 0.001)


def test_the_limit_holds_before_the_first_poll_and_after_the_last(store):
    polls(store, "finnhub_general", [10])
    assert cover(store, 7.5, 10).covered and cover(store, 10, 12.5).covered
    assert not cover(store, 7.49, 10).covered
    assert not cover(store, 10, 12.51).covered


def test_a_failed_poll_does_not_count(store):
    polls(store, "finnhub_general", [0, 1, 4, 5])
    polls(store, "finnhub_general", [2, 3], error="HTTP 500")
    assert not cover(store, 0, 5).covered


def test_a_poll_that_ended_after_known_at_does_not_count(store):
    polls(store, "finnhub_general", [0, 1, 2, 3, 4, 5])
    got = cover(store, 0, 5, known=2)
    assert got.polls == 2
    assert got.covered, "the span is clamped to what was known"


def test_the_last_success_before_the_span_counts(store):
    polls(store, "finnhub_general", [0, 4])
    got = cover(store, 3, 4)
    assert got.covered is False, "0 to 4 is a gap of four intervals"
    polls(store, "finnhub_general", [10])
    assert cover(store, 10, 10.5).covered


def test_a_span_starting_between_two_close_polls_is_covered(store):
    polls(store, "finnhub_general", [0, 1, 2])
    assert cover(store, 1.5, 2).covered


def test_no_poll_before_the_span_and_a_late_first_poll_is_a_leading_gap(store):
    polls(store, "finnhub_general", [10, 11])
    got = cover(store, 5, 11)
    assert not got.covered
    assert got.gaps[0][0] == "2026-12-15T14:05:00.000000Z"
    assert got.gaps[0][1] == "2026-12-15T14:10:00.000000Z"


def test_no_success_at_all_is_one_gap_for_the_whole_span(store):
    got = cover(store, 0, 5)
    assert not got.covered
    assert got.gaps == (("2026-12-15T14:00:00.000000Z", "2026-12-15T14:05:00.000000Z"),)
    assert got.last_success is None


def test_a_poll_after_the_span_closes_it_and_can_show_a_gap_inside_it(store):
    """The first success at or after `to` is the other end of the last gap."""
    polls(store, "finnhub_general", [0, 3])
    got = store.coverage("finnhub_general", at(0), at(2), interval_s=INTERVAL,
                         known_at=at(10))
    assert not got.covered
    assert got.gaps == (("2026-12-15T14:00:00.000000Z", "2026-12-15T14:02:00.000000Z"),)
    again = store.coverage("finnhub_general", at(0), at(2), interval_s=INTERVAL,
                           known_at=at(2.5))
    assert again.covered, "at 14:02:30 the 14:03 poll had not happened"


def test_the_trailing_gap_runs_to_the_end_of_the_span(store):
    polls(store, "finnhub_general", [0, 1, 2])
    got = cover(store, 0, 9)
    assert not got.covered
    assert got.gaps[-1] == ("2026-12-15T14:02:00.000000Z", "2026-12-15T14:09:00.000000Z")


def test_a_zero_length_span_is_covered_by_a_recent_poll(store):
    """The live check: is this source being watched right now?"""
    polls(store, "finnhub_general", [0])
    assert cover(store, 1.5, 1.5).covered
    assert not cover(store, 3, 3).covered


def test_coverage_is_per_source(store):
    polls(store, "finnhub_general", range(0, 10))
    assert not cover(store, 0, 9, source="gdelt").covered


def test_a_source_has_its_own_interval(store):
    polls(store, "gdelt", [0, 10, 20])
    got = store.coverage("gdelt", at(0), at(20), interval_s=900, known_at=at(20))
    assert got.covered


def test_coverage_names_the_source_and_last_success(store):
    polls(store, "finnhub_general", [0, 1])
    got = cover(store, 0, 1)
    assert got.source == "finnhub_general"
    assert got.last_success == "2026-12-15T14:01:00.000000Z"
    assert got.as_dict()["gaps"] == []


# --------------------------------------------------------- NoRecord on reads

def test_a_required_source_with_a_gap_raises_norecord(store):
    polls(store, "finnhub_general", [0, 1, 8, 9])
    store.record([item()], recorded_at=at(1))
    with pytest.raises(NoRecord) as raised:
        store.items(at(0), at(9), at(9), require={"finnhub_general": INTERVAL})
    assert raised.value.source == "finnhub_general"
    assert "finnhub_general" in str(raised.value)
    assert "2026-12-15T14:01:00.000000Z" in str(raised.value)
    assert "two poll intervals plus 30 s" in str(raised.value), "it states the rule"


def test_a_source_that_was_never_polled_raises_not_an_empty_list(store):
    """The failure this exists for: 'no news' that means 'nobody looked'."""
    with pytest.raises(NoRecord):
        store.items(at(0), at(9), at(9), require={"rss:federal_reserve": INTERVAL})


@pytest.mark.parametrize("failed_polls", [[], [0, 1]], ids=["never-polled", "only-failed-polls"])
def test_a_source_with_no_good_poll_is_refused_in_those_words(store, failed_polls):
    """A span of 60 s is inside the limit, so the message must not say it was passed."""
    polls(store, "gdelt", failed_polls, error="HTTP 500")
    with pytest.raises(NoRecord) as raised:
        store.items(at(0), at(1), at(1), require={"gdelt": INTERVAL})
    assert str(raised.value) == (
        "no record: gdelt has no successful poll in or before the span "
        "2026-12-15T14:00:00.000000Z to 2026-12-15T14:01:00.000000Z (gaps for gdelt: "
        "2026-12-15T14:00:00.000000Z to 2026-12-15T14:01:00.000000Z)")


def test_the_refusal_says_which_source_had_no_good_poll_and_which_had_a_gap(store):
    polls(store, "finnhub_general", [0, 9])
    with pytest.raises(NoRecord) as raised:
        store.items(at(0), at(9), at(9), require={"finnhub_general": INTERVAL, "gdelt": 900.0})
    text = str(raised.value)
    assert "gdelt has no successful poll in or before the span" in text
    assert "finnhub_general went longer than two poll intervals plus 30 s" in text


def test_an_unrequired_source_with_a_gap_does_not_block_a_read(store):
    polls(store, "finnhub_general", range(0, 10))
    store.record([item()], recorded_at=at(1))
    got = store.items(at(0), at(9), at(9), require={"finnhub_general": INTERVAL})
    assert len(got) == 1


def test_norecord_lists_every_uncovered_source(store):
    with pytest.raises(NoRecord) as raised:
        store.items(at(0), at(9), at(9),
                    require={"gdelt": 900.0, "finnhub_general": INTERVAL})
    assert {c.source for c in raised.value.uncovered} == {"gdelt", "finnhub_general"}


def test_a_read_at_an_earlier_known_at_cannot_use_a_later_poll(store):
    polls(store, "finnhub_general", [0, 1, 2, 3, 4, 5, 6, 7, 8, 9])
    with pytest.raises(NoRecord):
        store.items(at(0), at(9), at(-1), require={"finnhub_general": INTERVAL})


# ------------------------------------------------------------ run log reads

def test_last_success_and_trailing_failures(store):
    polls(store, "gdelt", [0, 1])
    polls(store, "gdelt", [2, 3, 4], error="boom")
    assert store.trailing_failures("gdelt") == 3
    assert store.last_success("gdelt")["ended_at"] == "2026-12-15T14:01:00.000000Z"
    polls(store, "gdelt", [5])
    assert store.trailing_failures("gdelt") == 0


def test_a_source_never_polled_has_no_success_and_no_failures(store):
    assert store.last_success("gdelt") is None
    assert store.trailing_failures("gdelt") == 0


def test_last_success_respects_known_at(store):
    polls(store, "gdelt", [0, 5])
    assert store.last_success("gdelt", known_at=at(3))["ended_at"] == \
        "2026-12-15T14:00:00.000000Z"


# ------------------------------------------------------------- poll_health

SOURCES = {"finnhub_general": 60.0, "gdelt": 900.0}


def test_poll_health_reports_each_source_with_its_last_success(store):
    polls(store, "finnhub_general", [0, 1, 2])
    store.log_poll("gdelt", at(0), at(2.5), 4)
    got = store.poll_health(SOURCES, at(3))
    assert got["finnhub_general"] == {
        "interval_s": 60.0, "last_success": "2026-12-15T14:02:00.000000Z", "stale": False}
    assert got["gdelt"]["last_success"] == "2026-12-15T14:02:30.000000Z"
    assert got["gdelt"]["stale"] is False


def test_a_source_is_stale_after_exactly_more_than_three_intervals(store):
    polls(store, "finnhub_general", [0])
    assert store.poll_health({"finnhub_general": 60.0}, at(3))["finnhub_general"]["stale"] is False
    late = store.poll_health({"finnhub_general": 60.0}, at(3) + timedelta(seconds=1))
    assert late["finnhub_general"]["stale"] is True


def test_a_source_never_polled_is_stale_with_no_last_success(store):
    got = store.poll_health({"gdelt": 900.0}, at(1))
    assert got["gdelt"] == {"interval_s": 900.0, "last_success": None, "stale": True}


def test_failed_polls_do_not_keep_a_source_fresh(store):
    polls(store, "finnhub_general", [0])
    polls(store, "finnhub_general", [4, 5, 6], error="HTTP 500")
    assert store.poll_health({"finnhub_general": 60.0}, at(6))["finnhub_general"]["stale"]


def test_poll_health_ignores_polls_that_ended_after_now(store):
    polls(store, "finnhub_general", [10])
    got = store.poll_health({"finnhub_general": 60.0}, at(5))
    assert got["finnhub_general"]["last_success"] is None


# ------------------------------------------- the stamp is taken under the lock

@pytest.fixture
def lock_probe(store, monkeypatch):
    """Records, at each call of `utc_now`, whether the write lock is held.

    A stamp taken before the lock can be older than a row another writer
    committed while this one waited, and then a reader as of that older moment
    would see a row appear that it had already read past.
    """
    held = []
    real = datetime.now

    def probe():
        other = sqlite3.connect(store.path, timeout=0, isolation_level=None)
        try:
            other.execute("BEGIN IMMEDIATE")
            other.execute("ROLLBACK")
            held.append(False)
        except sqlite3.OperationalError as exc:
            assert "locked" in str(exc)
            held.append(True)
        finally:
            other.close()
        return real(timezone.utc)

    monkeypatch.setattr("news.store.utc_now", probe)
    return held


def test_record_takes_its_timestamp_inside_the_write_transaction(store, lock_probe):
    store.record([item(), item("Oil jumps", source_id="101")])
    assert lock_probe == [True], "one stamp for the batch, taken under the lock"


def test_label_takes_its_timestamp_inside_the_write_transaction(store, lock_probe):
    store.record([item()], recorded_at=at())
    lock_probe.clear()
    item_id = store.items(at(-1), at(1), at(1), require={})[0]["id"]
    store.label(item_id, impact="low", markets=[], classifier="groq:m",
                classifier_version="v1")
    assert lock_probe == [True]


def test_a_clock_the_caller_gives_is_called_under_the_lock(store):
    held = []

    def clock():
        other = sqlite3.connect(store.path, timeout=0, isolation_level=None)
        try:
            other.execute("BEGIN IMMEDIATE")
            other.execute("ROLLBACK")
            held.append(False)
        except sqlite3.OperationalError:
            held.append(True)
        finally:
            other.close()
        return at(3)

    store.record([item()], recorded_at=clock)
    assert held == [True]
    row, = store.items(at(0), at(10), at(10), require={})
    assert row["recorded_at"] == iso_utc(at(3))


def test_a_stamp_the_caller_gives_is_kept_as_given(store, lock_probe):
    store.record([item()], recorded_at=at(7))
    assert lock_probe == []
    row, = store.items(at(0), at(10), at(10), require={})
    assert row["recorded_at"] == iso_utc(at(7))


# ----------------------------------------------------- two writers at the same time

def _race(store, batches):
    """Each batch is recorded by its own thread, released together."""
    import threading

    gate = threading.Barrier(len(batches))
    results, errors = [None] * len(batches), []

    def work(n, batch):
        try:
            gate.wait(timeout=10)
            results[n] = store.record(batch)
        except BaseException as exc:
            errors.append(exc)

    threads = [threading.Thread(target=work, args=(n, b)) for n, b in enumerate(batches)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=30)
    assert not errors, errors
    return results


def _rows(store):
    conn = sqlite3.connect(store.path)
    try:
        return conn.execute("SELECT id, source_id, headline, supersedes FROM news_item "
                            "ORDER BY id").fetchall()
    finally:
        conn.close()


def test_two_threads_recording_the_same_items_write_each_once(store):
    """Dedup reads the latest row and then writes. With no UNIQUE constraint to
    catch a second writer, only the write lock keeps this to one row each."""
    for round_ in range(15):
        batch = [item(f"Round {round_} headline {n}", source_id=f"{round_}-{n}",
                      url=f"https://e.com/{round_}/{n}") for n in range(20)]
        first, second = _race(store, [list(batch), list(batch)])
        assert len(first) + len(second) == 20, "each item went to exactly one writer"
        assert not set(first) & set(second)
    rows = _rows(store)
    assert len(rows) == 15 * 20
    assert len({(r[1], r[2]) for r in rows}) == len(rows), "no duplicate"
    assert all(r[3] is None for r in rows), "and no item superseded itself"


def test_two_threads_recording_two_versions_of_one_item_leave_one_chain(store):
    for n in range(15):
        a, b = _race(store, [[item("Version A", source_id=str(n))],
                             [item("Version B", source_id=str(n))]])
        assert len(a) == len(b) == 1
    rows = _rows(store)
    by_id = {}
    for row_id, source_id, _headline, supersedes in rows:
        by_id.setdefault(source_id, []).append((row_id, supersedes))
    for source_id, chain in by_id.items():
        assert len(chain) == 2, source_id
        (first_id, first_sup), (second_id, second_sup) = chain
        assert first_sup is None and second_sup == first_id, \
            f"{source_id}: the later row supersedes the earlier one, with no fork"
