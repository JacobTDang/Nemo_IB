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

def test_the_schema_has_three_tables_in_wal_mode(store):
    conn = sqlite3.connect(store.path)
    tables = {row[0] for row in conn.execute(
        "SELECT name FROM sqlite_master WHERE type = 'table'")}
    mode = conn.execute("PRAGMA journal_mode").fetchone()[0]
    conn.close()
    assert {"news_item", "news_label", "run_log"} <= tables
    assert mode == "wal"


def test_init_schema_can_run_twice(store):
    store.init_schema()


@pytest.mark.parametrize("table", ["news_item", "news_label", "run_log"])
@pytest.mark.parametrize("statement", ["UPDATE {t} SET id = id", "DELETE FROM {t}"])
def test_no_row_can_be_changed_or_removed(store, table, statement):
    """A row records what was seen at a moment. Update it and the store stops
    being evidence of what was known and becomes evidence of what is known."""
    store.record([item()], recorded_at=at())
    item_id = store.items(at(-1), at(1), at(1), require={})[0]["id"]
    store.label(item_id, impact="high", markets=["MNQ"], classifier="groq:m",
                classifier_version="v1", labelled_at=at(1))
    store.log_poll("finnhub_general", at(), at(0.1), 1)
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
