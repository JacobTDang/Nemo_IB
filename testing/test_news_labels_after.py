"""The live feed over the store: labels after a cursor, and liveness.

The agent pages by `id > cursor`. That is only safe because the classifier is
the single writer of `news_label` and commits one label per transaction, so ids
grow in commit order: a label that commits later never has a lower id than one
the reader has already seen.
"""
from __future__ import annotations

import threading
from datetime import datetime, timedelta, timezone

import pytest

from news.store import NewsStore, NoRecord, RawItem, iso_utc

T0 = datetime(2026, 12, 15, 14, 0, 0, tzinfo=timezone.utc)
INTERVAL = 60.0
REQUIRE = {"finnhub_general": INTERVAL}


def at(minutes: float = 0.0) -> datetime:
    return T0 + timedelta(minutes=minutes)


@pytest.fixture
def store(tmp_path):
    news = NewsStore(tmp_path / "news.db")
    news.init_schema()
    return news


def polls(store, source, minutes):
    for m in minutes:
        store.log_poll(source, at(m - 0.01), at(m), 1)


def add(store, n, *, minute=0.0, impact="high", markets=("MNQ",), version="v1",
        labelled=None):
    """One item, recorded at `minute`, with one label made `labelled` (default
    one minute after it was recorded). Returns the label id."""
    store.record([RawItem(source="finnhub_general", source_id=str(n),
                          headline=f"Headline {n}", url=f"https://e.com/{n}")],
                 recorded_at=at(minute))
    item_id = store.items(at(minute), at(minute), at(minute + 1), require={})[0]["id"]
    return store.label(item_id, impact=impact, markets=list(markets),
                       classifier="groq:m", classifier_version=version,
                       labelled_at=at(minute + 1) if labelled is None else at(labelled))


@pytest.fixture
def covered(store):
    polls(store, "finnhub_general", range(0, 31))
    return store


def page(store, cursor=0, *, since=0.0, now=30.0, require=REQUIRE, **kw):
    return store.labels_after(cursor, require, since=at(since), now=at(now), **kw)


def after(store, cursor=0, **kw):
    """Just the labels of a page."""
    return page(store, cursor, **kw).labels


def test_labels_come_back_after_the_cursor_in_id_order_with_their_items(covered):
    ids = [add(covered, n, minute=n) for n in range(1, 5)]
    got = after(covered)
    assert [g["label_id"] for g in got] == ids
    assert got[0]["item"]["headline"] == "Headline 1"
    assert got[0]["label"]["impact"] == "high"
    assert got[0]["label"]["id"] == ids[0]
    assert [g["label_id"] for g in after(covered, ids[1])] == ids[2:]
    assert after(covered, ids[-1]) == []


def test_a_label_after_now_is_not_returned_and_nor_is_anything_behind_it(covered):
    """Skipping a label that is not yet knowable would let the cursor jump it."""
    first = add(covered, 1, minute=1)
    add(covered, 2, minute=2, labelled=40)
    add(covered, 3, minute=3, labelled=5)
    assert [g["label_id"] for g in after(covered, now=10)] == [first]


def test_min_impact_keeps_that_level_and_above_and_every_unlabelled(covered):
    add(covered, 1, minute=1, impact="low")
    medium = add(covered, 2, minute=2, impact="medium")
    high = add(covered, 3, minute=3, impact="high")
    failed = add(covered, 4, minute=4, impact="unlabelled", markets=())
    assert [g["label_id"] for g in after(covered, min_impact="medium")] == [
        medium, high, failed]
    assert [g["label_id"] for g in after(covered, min_impact="high")] == [high, failed]


def test_markets_keep_labels_that_name_one_and_every_unlabelled(covered):
    mnq = add(covered, 1, minute=1, markets=["MNQ"])
    add(covered, 2, minute=2, markets=["MGC"])
    both = add(covered, 3, minute=3, markets=["MGC", "MNQ"])
    failed = add(covered, 4, minute=4, impact="unlabelled", markets=())
    assert [g["label_id"] for g in after(covered, markets=["mnq"])] == [mnq, both, failed]


def test_a_relabel_of_old_items_is_hidden_unless_asked_for(covered):
    live = add(covered, 1, minute=1)
    covered.record([RawItem(source="finnhub_general", source_id="9",
                            headline="Old", url="u")], recorded_at=at(2))
    old_id = covered.items(at(2), at(2), at(3), require={})[0]["id"]
    late = covered.label(old_id, impact="high", markets=["MNQ"], classifier="groq:m",
                         classifier_version="v2", labelled_at=at(25))
    assert [g["label_id"] for g in after(covered)] == [live]
    shown = after(covered, live_only=False)
    assert [g["label_id"] for g in shown] == [live, late]
    assert shown[1]["label"]["live"] is False


def test_classifier_version_pins_the_labels(covered):
    add(covered, 1, minute=1, version="v1")
    v2 = add(covered, 2, minute=2, version="v2")
    assert [g["label_id"] for g in after(covered, classifier_version="v2")] == [v2]


def test_a_gap_in_a_required_source_between_since_and_now_raises(store):
    polls(store, "finnhub_general", [0, 1, 2, 3, 4, 5, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30])
    add(store, 1, minute=1)
    with pytest.raises(NoRecord) as raised:
        after(store, since=10, now=30)
    assert [c.source for c in raised.value.uncovered] == ["finnhub_general"]
    assert raised.value.uncovered[0].gaps


def test_a_gap_before_since_does_not_matter(store):
    polls(store, "finnhub_general", [0, 1, 2, 3, 4, 5, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30])
    add(store, 1, minute=21)
    assert len(after(store, since=21, now=30)) == 1


def test_a_gap_in_an_optional_source_does_not_block(covered):
    add(covered, 1, minute=1)
    assert len(after(covered, require={"finnhub_general": INTERVAL})) == 1


def test_require_must_be_given(covered):
    with pytest.raises(TypeError):
        covered.labels_after(0, since=at(0), now=at(1))


def test_since_after_now_is_refused(covered):
    with pytest.raises(ValueError, match="since"):
        after(covered, since=20, now=10)


def test_a_naive_time_is_refused(covered):
    with pytest.raises(ValueError, match="timezone"):
        covered.labels_after(0, REQUIRE, since=datetime(2026, 12, 15, 14, 0),
                             now=at(1))


def test_limit_returns_at_most_that_many_from_the_cursor(covered):
    ids = [add(covered, n, minute=n) for n in range(1, 6)]
    assert [g["label_id"] for g in after(covered, limit=2)] == ids[:2]


# ---------------------------------------------------------------- commit order

def test_an_uncommitted_label_is_invisible_and_a_second_writer_waits(covered):
    covered.record([RawItem(source="finnhub_general", source_id=str(n),
                            headline=f"Item {n}", url=f"u{n}") for n in (1, 2)],
                   recorded_at=at(2))
    ids = [r["id"] for r in covered.items(at(2), at(2), at(3), require={})]
    done = threading.Event()

    def write_second():
        covered.label(ids[1], impact="high", markets=["MNQ"], classifier="groq:m",
                      classifier_version="v1", labelled_at=at(4))
        done.set()

    thread = threading.Thread(target=write_second, daemon=True)
    with covered._write() as conn:
        conn.execute(
            "INSERT INTO news_label (item_id, impact, markets, classifier, "
            "classifier_version, labelled_at, live, error) "
            "VALUES (?, 'high', '[\"MNQ\"]', 'groq:m', 'v1', ?, 1, NULL)",
            (ids[0], iso_utc(at(3))))
        thread.start()
        assert after(covered) == [], "another connection cannot see an open transaction"
        assert not done.wait(0.3), "a second writer waits for the first to commit"
    thread.join(timeout=30)
    assert done.is_set()
    got = after(covered)
    assert [g["item"]["headline"] for g in got] == ["Item 1", "Item 2"]
    assert [g["label_id"] for g in got] == [1, 2], "ids follow commit order"


# ------------------------------------------------------------------- liveness

def test_liveness_is_none_for_an_empty_store(store):
    assert store.liveness(at(10)) == {"last_item_recorded_at": None,
                                      "last_labelled_at": None}


def test_liveness_is_the_newest_item_and_label_over_everything(covered):
    add(covered, 1, minute=1, impact="low", markets=["XYZ"])
    add(covered, 2, minute=5, impact="medium")
    covered.record([RawItem(source="finnhub_general", source_id="7",
                            headline="Unlabelled", url="u7")], recorded_at=at(8))
    assert covered.liveness(at(30)) == {
        "last_item_recorded_at": "2026-12-15T14:08:00.000000Z",
        "last_labelled_at": "2026-12-15T14:06:00.000000Z"}


def test_liveness_ignores_what_was_not_known_yet(covered):
    add(covered, 1, minute=1)
    add(covered, 2, minute=20)
    assert covered.liveness(at(10)) == {
        "last_item_recorded_at": "2026-12-15T14:01:00.000000Z",
        "last_labelled_at": "2026-12-15T14:02:00.000000Z"}


# ------------------------------------------------------------------ next_after

def test_next_after_is_the_last_label_returned_when_everything_matches(covered):
    ids = [add(covered, n, minute=n) for n in (1, 2, 3)]
    got = page(covered)
    assert got.next_after == ids[-1] and got.more is False


def test_next_after_passes_labels_the_filter_dropped(covered):
    """A poller that filters on impact and gets nothing back must still move on,
    or it rereads the same non-matching labels for ever."""
    ids = [add(covered, n, minute=n, impact="low") for n in (1, 2, 3)]
    got = page(covered, min_impact="high")
    assert got.labels == []
    assert got.next_after == ids[-1]


def test_next_after_counts_a_dropped_label_after_the_last_match(covered):
    high = add(covered, 1, minute=1, impact="high")
    low = add(covered, 2, minute=2, impact="low")
    got = page(covered, min_impact="high")
    assert [g["label_id"] for g in got.labels] == [high]
    assert got.next_after == low


def test_next_after_counts_labels_hidden_as_not_live_and_other_versions(covered):
    add(covered, 1, minute=1, version="v1")
    covered.record([RawItem(source="finnhub_general", source_id="9",
                            headline="Old", url="u")], recorded_at=at(2))
    old_id = covered.items(at(2), at(2), at(3), require={})[0]["id"]
    late = covered.label(old_id, impact="high", markets=["MNQ"], classifier="groq:m",
                         classifier_version="v2", labelled_at=at(25))
    got = page(covered, classifier_version="v2")
    assert got.labels == [] and got.next_after == late, \
        "a v2 label that is not live, and a v1 label, are both scanned"


def test_next_after_is_the_cursor_when_nothing_new_was_scanned(covered):
    ids = [add(covered, n, minute=n) for n in (1, 2)]
    got = page(covered, ids[-1])
    assert got.labels == [] and got.next_after == ids[-1] and got.more is False


def test_next_after_stops_before_a_label_that_is_not_yet_knowable(covered):
    """The cursor must not jump a label the reader has not seen."""
    first = add(covered, 1, minute=1)
    add(covered, 2, minute=2, labelled=40)
    got = page(covered, now=10)
    assert [g["label_id"] for g in got.labels] == [first] and got.next_after == first


def test_next_after_stops_before_a_not_yet_knowable_label_when_the_filter_drops_all(covered):
    low = add(covered, 1, minute=1, impact="low")
    add(covered, 2, minute=2, labelled=40)
    got = page(covered, now=10, min_impact="high")
    assert got.labels == [] and got.next_after == low


def test_a_page_that_hits_the_limit_ends_at_its_last_label_and_says_more(covered):
    ids = [add(covered, n, minute=n) for n in range(1, 6)]
    first = page(covered, limit=2)
    assert [g["label_id"] for g in first.labels] == ids[:2]
    assert first.next_after == ids[1] and first.more is True
    last = page(covered, ids[3], limit=2)
    assert [g["label_id"] for g in last.labels] == ids[4:]
    assert last.next_after == ids[4] and last.more is False


def test_more_is_about_matching_labels_not_about_rows_left(covered):
    """Two matches, then only labels the filter drops: there is no next page,
    and the cursor goes past the dropped ones."""
    high = [add(covered, n, minute=n, impact="high") for n in (1, 2)]
    low = add(covered, 3, minute=3, impact="low")
    got = page(covered, min_impact="high", limit=2)
    assert [g["label_id"] for g in got.labels] == high
    assert got.more is False and got.next_after == low


def test_a_filtered_poller_that_follows_next_after_sees_every_match_once(covered):
    wanted = []
    for n in range(1, 13):
        label_id = add(covered, n, minute=n * 0.5, impact="high" if n % 4 == 0 else "low")
        if n % 4 == 0:
            wanted.append(label_id)
    seen, cursor, calls = [], 0, 0
    while True:
        got = page(covered, cursor, min_impact="high", limit=2)
        calls += 1
        seen += [g["label_id"] for g in got.labels]
        if not got.more and got.next_after == cursor:
            break
        cursor = got.next_after
        assert calls < 20, "the cursor stopped moving"
    assert seen == wanted
