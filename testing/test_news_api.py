"""The news API: a read-only HTTP view of news.db.

Every response carries Nemo's own clock as `known_at`. A caller's `known_at`
is the time it reads as of, and it can never be later than that clock.
"""
from __future__ import annotations

import sqlite3
from datetime import datetime, timedelta, timezone
from urllib.parse import quote

import pytest
from starlette.testclient import TestClient

from news import api
from news.sources import all_sources
from news.store import NewsStore, RawItem, iso_utc

T0 = datetime(2026, 12, 15, 14, 0, 0, tzinfo=timezone.utc)
NOW = T0 + timedelta(minutes=30)
TOKEN = "t" * 32
AUTH = {"Authorization": f"Bearer {TOKEN}"}
SOURCES = {s.name: s.interval_s for s in all_sources()}


def at(minutes: float = 0.0) -> datetime:
    return T0 + timedelta(minutes=minutes)


def z(moment: datetime) -> str:
    return moment.strftime("%Y-%m-%dT%H:%M:%SZ")


@pytest.fixture(autouse=True)
def no_ambient_classifier_setting(monkeypatch):
    monkeypatch.delenv("NEWS_CLASSIFIER", raising=False)


@pytest.fixture
def writer(tmp_path):
    store = NewsStore(tmp_path / "news.db")
    store.init_schema()
    return store


def poll_all(store, *, skip=(), until=30.0):
    """A good poll for every source at its own interval, up to `until` minutes.

    Written in one transaction: this runs for every test, and a commit per poll
    would dominate the suite's time.
    """
    rows = []
    for name, interval in SOURCES.items():
        if name in skip:
            continue
        step = interval / 60.0
        minute = 0.0
        while minute <= until:
            rows.append((name, iso_utc(at(minute - 0.01)), iso_utc(at(minute)), 1))
            minute += step
    conn = sqlite3.connect(store.path)
    with conn:
        conn.executemany("INSERT INTO run_log (source, started_at, ended_at, items) "
                         "VALUES (?, ?, ?, ?)", rows)
    conn.close()


def add(store, n, *, minute, impact="high", markets=("MNQ",), version="v1",
        labelled=None, source="finnhub_general"):
    store.record([RawItem(source=source, source_id=str(n), headline=f"Headline {n}",
                          url=f"https://e.com/{n}")], recorded_at=at(minute))
    item_id = store.items(at(minute), at(minute), at(minute + 1), require={})[0]["id"]
    return store.label(item_id, impact=impact, markets=list(markets),
                       classifier="groq:m", classifier_version=version,
                       labelled_at=at(minute + 1 if labelled is None else labelled))


@pytest.fixture
def client(writer):
    poll_all(writer)
    reader = NewsStore(writer.path, readonly=True)
    app = api.create_app(reader, token=TOKEN, clock=lambda: NOW)
    return TestClient(app)


def span(start=0, end=30, known=30):
    return {"from": z(at(start)), "to": z(at(end)), "known_at": z(at(known))}


REQ = "finnhub_general,edgar_8k,rss:fed-press"


def news(client, **params):
    base = {**span(), "require": REQ}
    base.update(params)
    return client.get("/news", params={k: v for k, v in base.items() if v is not None},
                      headers=AUTH)


def feed(client, **params):
    base = {"after": 0, "since": z(at(0)), "require": REQ}
    base.update(params)
    return client.get("/news/labels", params={k: v for k, v in base.items() if v is not None},
                      headers=AUTH)


# ----------------------------------------------------------------------- auth

@pytest.mark.parametrize("path", ["/news", "/news/labels", "/news/coverage"])
def test_every_data_endpoint_needs_the_token(client, path):
    assert client.get(path).status_code == 401
    wrong = client.get(path, headers={"Authorization": "Bearer " + "x" * 32})
    assert wrong.status_code == 401
    assert wrong.headers["www-authenticate"] == "Bearer"


def test_health_needs_no_token(client):
    assert client.get("/health").status_code == 200


def test_the_app_refuses_a_missing_or_short_token(writer):
    store = NewsStore(writer.path, readonly=True)
    for token in (None, "", "short"):
        with pytest.raises(RuntimeError, match="NEMO_NEWS_TOKEN"):
            api.create_app(store, token=token)


def test_resolve_token_reads_the_environment(monkeypatch):
    monkeypatch.delenv("NEMO_NEWS_TOKEN", raising=False)
    with pytest.raises(RuntimeError, match="NEMO_NEWS_TOKEN is not set"):
        api.resolve_token()
    monkeypatch.setenv("NEMO_NEWS_TOKEN", "short")
    with pytest.raises(RuntimeError, match="too short"):
        api.resolve_token()
    monkeypatch.setenv("NEMO_NEWS_TOKEN", TOKEN)
    assert api.resolve_token() == TOKEN


def test_the_app_refuses_a_database_that_is_not_there(tmp_path):
    with pytest.raises(RuntimeError, match="news.db"):
        api.create_app(NewsStore(tmp_path / "missing" / "news.db", readonly=True),
                       token=TOKEN)


def test_the_app_opens_the_store_read_only(client, writer):
    app_store = client.app.state.store
    assert app_store.readonly
    with pytest.raises(PermissionError):
        app_store.record([RawItem(source="finnhub_general", headline="x")])


# ----------------------------------------------------------------- /news input

@pytest.mark.parametrize("missing", ["from", "to", "known_at", "require"])
def test_news_needs_from_to_known_at_and_require(client, missing):
    got = news(client, **{missing: None})
    assert got.status_code == 400
    assert missing in got.json()["detail"]


@pytest.mark.parametrize("name", ["from", "to", "known_at"])
@pytest.mark.parametrize("value", ["2026-12-15T14:00:00", "yesterday", "", "1797343200"])
def test_a_naive_or_bad_time_is_refused(client, name, value):
    got = news(client, **{name: value})
    assert got.status_code == 400, got.text
    assert name in got.json()["detail"]


def test_an_offset_time_is_accepted_and_read_as_utc(client):
    got = news(client, known_at="2026-12-15T09:30:00-05:00")
    assert got.status_code == 200
    assert got.json()["as_of"] == "2026-12-15T14:30:00.000000Z"


def test_known_at_later_than_nemos_clock_is_refused(client):
    got = news(client, known_at=z(NOW + timedelta(seconds=1)))
    assert got.status_code == 400
    assert "2026-12-15T14:30:00" in got.json()["detail"], "it names Nemo's clock"
    assert got.json()["known_at"] == "2026-12-15T14:30:00.000000Z"


def test_from_after_to_is_refused(client):
    assert news(client, **{"from": z(at(20)), "to": z(at(10))}).status_code == 400


@pytest.mark.parametrize("require", ["", " , ", "nosuch", "finnhub_general,nosuch"])
def test_require_must_name_known_sources(client, require):
    got = news(client, require=require)
    assert got.status_code == 400
    detail = got.json()["detail"]
    assert "require" in detail
    if "nosuch" in require:
        assert "nosuch" in detail and "finnhub_general" in detail, "it lists the known ones"


@pytest.mark.parametrize("params", [{"min_impact": "huge"}, {"live_only": "maybe"},
                                    {"min_impct": "high"}])
def test_bad_or_unknown_options_are_refused(client, params):
    got = news(client, **params)
    assert got.status_code == 400
    assert list(params)[0] in got.json()["detail"]


def test_a_repeated_parameter_is_refused(client):
    got = client.get("/news?" + "&".join(
        f"{k}={quote(v)}" for k, v in [*span().items(), ("require", REQ)])
        + "&known_at=" + quote(z(at(29))), headers=AUTH)
    assert got.status_code == 400
    assert "known_at" in got.json()["detail"]


# ----------------------------------------------------------------- /news reads

def test_news_returns_items_with_labels_oldest_first_and_both_clocks(client, writer):
    add(writer, 1, minute=3, impact="medium", markets=["MGC"])
    add(writer, 2, minute=1)
    body = news(client).json()
    assert body["known_at"] == "2026-12-15T14:30:00.000000Z"
    assert body["as_of"] == "2026-12-15T14:30:00.000000Z"
    assert [i["headline"] for i in body["items"]] == ["Headline 2", "Headline 1"]
    assert body["items"][0]["label"]["impact"] == "high"
    assert body["items"][1]["label"]["markets"] == ["MGC"]
    assert body["from"] == "2026-12-15T14:00:00.000000Z"


def test_known_at_is_stamped_by_nemo_not_taken_from_the_caller(client):
    body = news(client, known_at=z(at(10))).json()
    assert body["known_at"] == "2026-12-15T14:30:00.000000Z"
    assert body["as_of"] == "2026-12-15T14:10:00.000000Z"


def test_an_item_recorded_after_the_callers_known_at_is_invisible(client, writer):
    add(writer, 1, minute=5)
    add(writer, 2, minute=20)
    got = news(client, known_at=z(at(10))).json()
    assert [i["headline"] for i in got["items"]] == ["Headline 1"]


def test_a_label_written_after_known_at_is_invisible_while_its_item_shows(client, writer):
    add(writer, 1, minute=5, labelled=12)
    got = news(client, known_at=z(at(10))).json()["items"]
    assert [i["headline"] for i in got] == ["Headline 1"]
    assert got[0]["label"] is None
    later = news(client, known_at=z(at(25))).json()["items"]
    assert later[0]["label"]["impact"] == "high"


def test_filters_reach_the_store(client, writer):
    add(writer, 1, minute=1, impact="low", markets=["MNQ"])
    add(writer, 2, minute=2, impact="high", markets=["MGC"])
    add(writer, 3, minute=3, impact="high", markets=["MNQ"], version="v2")
    heads = lambda got: [i["headline"] for i in got.json()["items"]]  # noqa: E731
    assert heads(news(client, min_impact="high")) == ["Headline 2", "Headline 3"]
    assert heads(news(client, markets="MGC")) == ["Headline 2"]
    pinned = news(client, classifier_version="v2").json()["items"]
    assert [(i["headline"], i["label"] and i["label"]["classifier_version"])
            for i in pinned] == [("Headline 1", None), ("Headline 2", None),
                                 ("Headline 3", "v2")], "the version pins the label, not the item"


def test_a_relabel_is_hidden_unless_live_only_is_false(client, writer):
    add(writer, 1, minute=1)
    item_id = writer.items(at(1), at(1), at(2), require={})[0]["id"]
    writer.label(item_id, impact="low", markets=[], classifier="groq:m",
                 classifier_version="v2", labelled_at=at(25))
    default = news(client).json()["items"][0]["label"]
    assert default["impact"] == "high"
    asked = news(client, live_only="false", classifier_version="v2").json()["items"][0]["label"]
    assert asked["impact"] == "low" and asked["live"] is False


def test_coverage_for_every_source_is_in_the_response(client):
    cov = news(client).json()["coverage"]
    assert set(cov) == set(SOURCES)
    assert all(c["covered"] for c in cov.values())
    assert cov["gdelt"]["polls"] >= 1


# ------------------------------------------------------------------- 409 reads

@pytest.fixture
def gappy(writer):
    """edgar_8k stops polling for fifteen minutes; gdelt never polled at all."""
    poll_all(writer, skip=("edgar_8k", "gdelt"))
    for minute in (0, 1, 2, 3, 4, 5, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30):
        writer.log_poll("edgar_8k", at(minute - 0.01), at(minute), 1)
    reader = NewsStore(writer.path, readonly=True)
    return TestClient(api.create_app(reader, token=TOKEN, clock=lambda: NOW))


def test_a_gap_in_a_required_source_is_409_naming_the_source_and_span(gappy):
    got = news(gappy)
    assert got.status_code == 409
    body = got.json()
    assert body["error"] == "no_record"
    assert body["known_at"] == "2026-12-15T14:30:00.000000Z"
    [uncovered] = body["uncovered"]
    assert uncovered["source"] == "edgar_8k"
    assert uncovered["gaps"] == [{"from": "2026-12-15T14:05:00.000000Z",
                                  "to": "2026-12-15T14:20:00.000000Z"}]
    assert set(body["coverage"]) == set(SOURCES), "all sources are reported on a 409 too"


def test_a_gap_in_an_optional_source_answers_200_and_is_reported(gappy):
    got = news(gappy, require="finnhub_general,rss:fed-press")
    assert got.status_code == 200
    cov = got.json()["coverage"]
    assert cov["edgar_8k"]["covered"] is False and cov["gdelt"]["covered"] is False
    assert cov["finnhub_general"]["covered"] is True


def test_a_span_before_the_gap_is_covered(gappy):
    assert news(gappy, **span(0, 4, 30)).status_code == 200


def test_the_span_is_clamped_to_the_callers_known_at(gappy):
    """The gap is from 14:05 to 14:20. Read as of 14:04, it had not happened."""
    assert news(gappy, **span(0, 30, 4)).status_code == 200
    assert news(gappy, **span(0, 30, 30)).status_code == 409


# ---------------------------------------------------------------- /news/labels

def test_labels_need_after_since_and_require(client):
    for missing in ("after", "since", "require"):
        got = feed(client, **{missing: None})
        assert got.status_code == 400 and missing in got.json()["detail"]


@pytest.mark.parametrize("after", ["-1", "abc", "1.5", ""])
def test_after_must_be_a_non_negative_integer(client, after):
    got = feed(client, after=after)
    assert got.status_code == 400 and "after" in got.json()["detail"]


def test_since_must_have_a_zone_and_not_be_later_than_nemos_clock(client):
    assert feed(client, since="2026-12-15T14:00:00").status_code == 400
    late = feed(client, since=z(NOW + timedelta(minutes=1)))
    assert late.status_code == 400 and "since" in late.json()["detail"]


def test_labels_come_back_in_id_order_after_the_cursor(client, writer):
    ids = [add(writer, n, minute=n) for n in (1, 2, 3)]
    body = feed(client).json()
    assert body["known_at"] == "2026-12-15T14:30:00.000000Z"
    assert [x["label_id"] for x in body["labels"]] == ids
    assert body["labels"][0]["item"]["headline"] == "Headline 1"
    assert body["labels"][0]["label"]["impact"] == "high"
    assert body["more"] is False
    assert [x["label_id"] for x in feed(client, after=ids[1]).json()["labels"]] == [ids[2]]


def test_next_after_is_the_highest_label_id_scanned_and_is_in_every_answer(client, writer):
    ids = [add(writer, n, minute=n) for n in (1, 2, 3)]
    assert feed(client).json()["next_after"] == ids[-1]
    assert feed(client, after=ids[-1]).json()["next_after"] == ids[-1], \
        "nothing new: the cursor stays where it was"


def test_next_after_moves_past_labels_the_filter_drops(client, writer):
    ids = [add(writer, n, minute=n, impact="low") for n in (1, 2, 3)]
    body = feed(client, min_impact="high").json()
    assert body["labels"] == [] and body["next_after"] == ids[-1]


def test_next_after_is_the_last_label_of_a_page_that_says_more(client, writer):
    ids = [add(writer, n, minute=n) for n in range(1, 6)]
    first = feed(client, limit=2).json()
    assert first["more"] is True and first["next_after"] == ids[1]
    second = feed(client, after=first["next_after"], limit=2).json()
    assert [x["label_id"] for x in second["labels"]] == ids[2:4]


def test_a_409_has_no_cursor_to_advance(writer):
    poll_all(writer, skip=("edgar_8k",))
    add(writer, 1, minute=1)
    app = api.create_app(NewsStore(writer.path, readonly=True), token=TOKEN,
                         clock=lambda: NOW)
    got = feed(TestClient(app), require="edgar_8k")
    assert got.status_code == 409 and "next_after" not in got.json()


def test_paging_with_limit_and_more(client, writer):
    ids = [add(writer, n, minute=n) for n in range(1, 6)]
    first = feed(client, limit=2).json()
    assert [x["label_id"] for x in first["labels"]] == ids[:2] and first["more"] is True
    second = feed(client, after=ids[1], limit=2).json()
    assert [x["label_id"] for x in second["labels"]] == ids[2:4] and second["more"] is True
    last = feed(client, after=ids[3], limit=2).json()
    assert [x["label_id"] for x in last["labels"]] == ids[4:] and last["more"] is False


@pytest.mark.parametrize("limit", ["0", "-1", "1001", "x"])
def test_limit_must_be_between_one_and_a_thousand(client, limit):
    assert feed(client, limit=limit).status_code == 400


def test_label_filters(client, writer):
    add(writer, 1, minute=1, impact="low", markets=["MNQ"])
    high = add(writer, 2, minute=2, impact="high", markets=["MNQ", "MGC"])
    failed = add(writer, 3, minute=3, impact="unlabelled", markets=[])
    got = feed(client, min_impact="high", markets="MNQ,MGC").json()["labels"]
    assert [x["label_id"] for x in got] == [high, failed], "unlabelled passes every filter"


def test_liveness_covers_all_items_and_labels_not_the_filtered_ones(client, writer):
    add(writer, 1, minute=2, impact="high")
    add(writer, 2, minute=9, impact="low", markets=[])
    writer.record([RawItem(source="finnhub_general", source_id="99", headline="Fresh",
                           url="u")], recorded_at=at(12))
    body = feed(client, min_impact="high").json()
    assert len(body["labels"]) == 1
    assert body["last_item_recorded_at"] == "2026-12-15T14:12:00.000000Z"
    assert body["last_labelled_at"] == "2026-12-15T14:10:00.000000Z"


def test_liveness_is_null_on_an_empty_store(client):
    body = feed(client).json()
    assert body["last_item_recorded_at"] is None and body["last_labelled_at"] is None
    assert body["labels"] == []


def test_a_gap_since_the_callers_previous_known_at_is_409(gappy, writer):
    got = feed(gappy, since=z(at(0)))
    assert got.status_code == 409
    assert got.json()["uncovered"][0]["source"] == "edgar_8k"
    assert got.json()["known_at"] == "2026-12-15T14:30:00.000000Z"


def test_a_gap_before_since_does_not_block_the_feed(gappy):
    assert feed(gappy, since=z(at(21))).status_code == 200


def test_the_feed_reports_coverage_of_every_source_since(client):
    cov = feed(client).json()["coverage"]
    assert set(cov) == set(SOURCES)
    assert cov["finnhub_general"]["from"] == "2026-12-15T14:00:00.000000Z"
    assert cov["finnhub_general"]["to"] == "2026-12-15T14:30:00.000000Z"


# --------------------------------------------------------------- /news/coverage

def test_coverage_needs_from_and_to(client):
    assert client.get("/news/coverage", headers=AUTH).status_code == 400
    assert client.get("/news/coverage", params={"from": z(at(0))}, headers=AUTH).status_code == 400


def test_coverage_lists_every_source_with_its_interval_polls_and_gaps(gappy):
    got = gappy.get("/news/coverage", params={"from": z(at(0)), "to": z(at(30))},
                    headers=AUTH)
    assert got.status_code == 200
    body = got.json()
    assert body["known_at"] == "2026-12-15T14:30:00.000000Z"
    cov = body["coverage"]
    assert set(cov) == set(SOURCES)
    assert cov["edgar_8k"]["interval_s"] == 60 and cov["gdelt"]["interval_s"] == 900
    assert cov["edgar_8k"]["gaps"][0]["from"] == "2026-12-15T14:05:00.000000Z"
    assert cov["finnhub_general"]["covered"] is True and cov["finnhub_general"]["polls"] > 0
    assert cov["gdelt"]["polls"] == 0 and cov["gdelt"]["covered"] is False


# ----------------------------------------------------------------------- health

def test_health_is_200_when_every_source_polled_inside_three_intervals(client):
    got = client.get("/health")
    assert got.status_code == 200
    body = got.json()
    assert body["status"] == "ok" and body["known_at"] == "2026-12-15T14:30:00.000000Z"
    assert set(body["sources"]) == set(SOURCES)


def test_health_is_503_naming_a_source_with_no_poll_in_three_intervals(writer):
    poll_all(writer, skip=("rss:fed-press",))
    writer.log_poll("rss:fed-press", at(26.99), at(27.0), 1)   # 3 minutes before NOW
    writer.log_poll("rss:fed-press", at(26.5), at(26.51), 1, error="HTTP 500")
    app = api.create_app(NewsStore(writer.path, readonly=True), token=TOKEN,
                         clock=lambda: NOW + timedelta(seconds=1))
    got = TestClient(app).get("/health")
    assert got.status_code == 503
    stale = got.json()["stale"]
    assert [s["source"] for s in stale] == ["rss:fed-press"]
    assert stale[0]["interval_s"] == 60


def test_health_counts_only_successful_polls(writer):
    poll_all(writer, skip=("edgar_8k",))
    for minute in range(20, 31):
        writer.log_poll("edgar_8k", at(minute - 0.01), at(minute), 0, error="HTTP 503")
    app = api.create_app(NewsStore(writer.path, readonly=True), token=TOKEN, clock=lambda: NOW)
    got = TestClient(app).get("/health")
    assert got.status_code == 503 and got.json()["stale"][0]["source"] == "edgar_8k"


def test_a_required_source_never_polled_is_stale(writer):
    poll_all(writer, skip=("edgar_8k",))
    app = api.create_app(NewsStore(writer.path, readonly=True), token=TOKEN, clock=lambda: NOW)
    got = TestClient(app).get("/health")
    assert got.status_code == 503
    assert got.json()["status"] == "stale"
    assert got.json()["stale"] == [{"source": "edgar_8k", "interval_s": 60,
                                    "last_success": None, "optional": False}]


def serve_health(writer, *, skip, clock=lambda: NOW):
    poll_all(writer, skip=skip)
    app = api.create_app(NewsStore(writer.path, readonly=True), token=TOKEN, clock=clock)
    return TestClient(app).get("/health")


def test_an_optional_source_never_polled_is_degraded_and_still_200(writer):
    got = serve_health(writer, skip=("gdelt",))
    assert got.status_code == 200
    body = got.json()
    assert body["status"] == "degraded"
    assert body["stale"] == [{"source": "gdelt", "interval_s": 900,
                              "last_success": None, "optional": True}]
    assert body["sources"]["gdelt"] is None
    assert body["sources"]["finnhub_general"] is not None
    assert body["known_at"] == "2026-12-15T14:30:00.000000Z" and body["classifier"] == "groq"


def test_an_optional_source_that_stopped_answering_is_degraded_and_names_its_last_success(writer):
    writer.log_poll("gdelt", at(-20.5), at(-20.0), 3)   # 50 minutes before NOW
    writer.log_poll("gdelt", at(14.0), at(15.0), 0, error="HTTP 429")
    got = serve_health(writer, skip=("gdelt",))
    assert got.status_code == 200 and got.json()["status"] == "degraded"
    stale, = got.json()["stale"]
    assert stale["source"] == "gdelt" and stale["optional"] is True
    assert stale["last_success"] == "2026-12-15T13:40:00.000000Z"


def test_a_stale_required_source_is_503_even_when_an_optional_one_is_stale_too(writer):
    got = serve_health(writer, skip=("gdelt", "rss:fed-press"))
    assert got.status_code == 503
    body = got.json()
    assert body["status"] == "stale"
    assert {(s["source"], s["optional"]) for s in body["stale"]} == {
        ("gdelt", True), ("rss:fed-press", False)}, "the list keeps both, flagged"


@pytest.mark.parametrize("name", [n for n in SOURCES if n != "gdelt"])
def test_every_source_but_gdelt_is_required(tmp_path, name):
    store = NewsStore(tmp_path / "news.db")
    store.init_schema()
    got = serve_health(store, skip=(name,))
    assert got.status_code == 503 and got.json()["stale"][0]["source"] == name


@pytest.mark.parametrize("last_minute, status", [(27.0, 200), (26.99, 503)])
def test_the_health_window_is_exactly_three_intervals(writer, last_minute, status):
    poll_all(writer, skip=("finnhub_general",))
    writer.log_poll("finnhub_general", at(last_minute - 0.01), at(last_minute), 1)
    app = api.create_app(NewsStore(writer.path, readonly=True), token=TOKEN,
                         clock=lambda: NOW)
    assert TestClient(app).get("/health").status_code == status


def test_an_unreadable_store_answers_a_fixed_string_and_prints_the_cause(
        writer, monkeypatch, capsys):
    """The body leaves the box. A path or an exception's text in it tells a
    caller about the host; the log keeps them for the operator."""
    poll_all(writer)

    def broken(self, *args, **kwargs):
        raise sqlite3.OperationalError(
            "unable to open database file: /srv/nemo/secret-path/news.db")

    monkeypatch.setattr(NewsStore, "poll_health", broken)
    app = api.create_app(NewsStore(writer.path, readonly=True), token=TOKEN,
                         clock=lambda: NOW)
    got = TestClient(app).get("/health")
    assert got.status_code == 503
    assert got.json() == {"status": "unreadable", "classifier": "groq",
                          "known_at": "2026-12-15T14:30:00.000000Z"}
    assert "secret-path" not in got.text and "OperationalError" not in got.text
    err = capsys.readouterr().err
    assert "secret-path" in err and "OperationalError" in err


# ------------------------------------------------------------ the classifier is on or off

def serve(writer, **kwargs):
    poll_all(writer)
    app = api.create_app(NewsStore(writer.path, readonly=True), token=TOKEN,
                         clock=lambda: NOW, **kwargs)
    return TestClient(app)


def test_every_endpoint_says_the_classifier_is_on_by_default(writer):
    http = serve(writer)
    assert http.get("/health").json()["classifier"] == "groq"
    assert feed(http).json()["classifier"] == "groq"
    assert news(http).json()["classifier"] == "groq"


def test_health_and_the_label_feed_say_when_the_classifier_is_off(writer):
    """Without it an empty feed reads as quiet news, and it is no label at all."""
    http = serve(writer, classifier="off")
    health = http.get("/health")
    assert health.status_code == 200, "off is a choice, not a fault"
    assert health.json()["status"] == "ok" and health.json()["classifier"] == "off"
    body = feed(http).json()
    assert body["classifier"] == "off" and body["labels"] == []
    assert news(http).json()["classifier"] == "off"


@pytest.mark.parametrize("kwargs, expected", [
    ({}, "groq"), ({"classifier": "openrouter"}, "openrouter"), ({"classifier": "off"}, "off")])
def test_a_400_answer_carries_the_classifier(writer, kwargs, expected):
    http = serve(writer, **kwargs)
    got = http.get("/news/labels", params={"after": 0, "since": z(at(0))}, headers=AUTH)
    assert got.status_code == 400 and got.json()["error"] == "bad_request"
    assert got.json()["classifier"] == expected


@pytest.mark.parametrize("kwargs, expected", [
    ({}, "groq"), ({"classifier": "openrouter"}, "openrouter"), ({"classifier": "off"}, "off")])
def test_the_coverage_answer_carries_the_classifier(writer, kwargs, expected):
    http = serve(writer, **kwargs)
    got = http.get("/news/coverage", params={"from": z(at(0)), "to": z(at(30))},
                   headers=AUTH)
    assert got.status_code == 200 and got.json()["classifier"] == expected


def test_a_stale_health_and_a_gap_answer_say_it_too(writer):
    poll_all(writer, skip=("gdelt", "edgar_8k"))
    app = api.create_app(NewsStore(writer.path, readonly=True), token=TOKEN,
                         clock=lambda: NOW, classifier="off")
    http = TestClient(app)
    stale = http.get("/health")
    assert stale.status_code == 503 and stale.json()["classifier"] == "off"
    gap = feed(http, require="gdelt")
    assert gap.status_code == 409 and gap.json()["classifier"] == "off"


def test_the_app_reads_the_setting_the_recorder_reads(writer, monkeypatch):
    monkeypatch.setenv("NEWS_CLASSIFIER", "off")
    assert feed(serve(writer)).json()["classifier"] == "off"
    monkeypatch.setenv("NEWS_CLASSIFIER", "groq")
    assert feed(serve(writer)).json()["classifier"] == "groq"


def test_every_endpoint_says_openrouter_and_the_api_needs_no_model_or_key(writer, monkeypatch):
    for name in ("OPENROUTER_API_KEY", "NEWS_OPENROUTER_MODEL"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("NEWS_CLASSIFIER", "openrouter")
    http = serve(writer)
    assert http.get("/health").json()["classifier"] == "openrouter"
    assert feed(http).json()["classifier"] == "openrouter"
    assert news(http).json()["classifier"] == "openrouter"


@pytest.mark.parametrize("value", ["none", "false", "gorq"])
def test_the_app_refuses_a_classifier_setting_that_is_neither_groq_nor_off(
        writer, monkeypatch, value):
    monkeypatch.setenv("NEWS_CLASSIFIER", value)
    with pytest.raises(RuntimeError, match="NEWS_CLASSIFIER"):
        serve(writer)
    monkeypatch.delenv("NEWS_CLASSIFIER")
    with pytest.raises(RuntimeError, match="NEWS_CLASSIFIER"):
        serve(writer, classifier=value)


# ------------------------------------------------------------------------- main

def test_main_refuses_to_start_without_a_token(monkeypatch, capsys, writer):
    monkeypatch.delenv("NEMO_NEWS_TOKEN", raising=False)
    monkeypatch.setenv("NEMO_NEWS_DB", writer.path)
    assert api.main() == 2
    assert "NEMO_NEWS_TOKEN" in capsys.readouterr().err


def test_main_serves_on_port_8080_inside_the_container(monkeypatch, writer):
    seen = {}
    monkeypatch.setenv("NEMO_NEWS_TOKEN", TOKEN)
    monkeypatch.setenv("NEMO_NEWS_DB", writer.path)
    monkeypatch.setattr(api.uvicorn, "run",
                        lambda app, **kw: seen.update(app=app, **kw))
    assert api.main() == 0
    assert seen["port"] == 8080 and seen["host"] == "0.0.0.0"
    assert seen["app"].state.store.readonly, "the served store is opened read-only"


def test_main_refuses_to_start_on_a_bad_classifier_setting(monkeypatch, capsys, writer):
    monkeypatch.setenv("NEMO_NEWS_TOKEN", TOKEN)
    monkeypatch.setenv("NEMO_NEWS_DB", writer.path)
    monkeypatch.setenv("NEWS_CLASSIFIER", "none")
    monkeypatch.setattr(api.uvicorn, "run", lambda *a, **k: pytest.fail("it started"))
    assert api.main() == 2
    assert "NEWS_CLASSIFIER" in capsys.readouterr().err
