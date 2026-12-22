"""An append-only record of what the news said, and when Nemo knew it.

`news.db` follows the rules of `research/pit_store.py`, and each has a test that
fails when it is broken:

1. Nothing is overwritten. A row records what was seen at a moment. A source that
   later edits an item adds a row with `supersedes` naming the old one. Triggers
   refuse every UPDATE and DELETE.
2. Three times per item. `published_raw` is the source's own text and
   `published_utc` is that text in UTC when it carries a zone (otherwise NULL).
   `recorded_at` is when the recorder wrote the row. Each label has `labelled_at`.
3. Reads are as of a moment. An item is visible when `recorded_at <= known_at`
   and a label when `labelled_at <= known_at`. `published_*` is never the filter:
   an item published at 09:00 and recorded at 09:20 did not exist at 09:10.
4. No silent gaps. `run_log` has one row per poll. A span in which a required
   source went longer than two poll intervals plus `GAP_GRACE_S` with no
   successful poll raises `NoRecord`. It never answers "no news".

Every time is UTC and is stored as `YYYY-MM-DDTHH:MM:SS.ffffffZ`. The width is
fixed, so text order is time order.
"""
from __future__ import annotations

import contextlib
import email.utils
import hashlib
import json
import re
import sqlite3
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, Iterator, List, Mapping, Optional, Sequence, Tuple, Union

DEFAULT_DB = "db_cache/news.db"
DB_ENV = "NEMO_NEWS_DB"

# A label is live when it was written within this long of its item's
# `recorded_at`. A later label (a new classifier run over old items) was made
# with hindsight and is not what a reader could have had at the time.
LIVE_WINDOW = timedelta(minutes=10)

# A source may go unobserved for two of its poll intervals plus this many
# seconds. One missed poll already puts two good polls two intervals apart, and
# the grace is for the time the next poll takes. It is the same for each source.
GAP_GRACE_S = 30.0

IMPACTS = ("high", "medium", "low")
UNLABELLED = "unlabelled"
_RANK = {"low": 1, "medium": 2, "high": 3}

Moment = Union[datetime, str]
Stamp = Union[datetime, str, Callable[[], Union[datetime, str]], None]


class NoRecord(Exception):
    """A required source went too long with no successful poll in the span.

    Too long is more than two of its poll intervals plus `GAP_GRACE_S`. A source
    with no known successful poll at all is refused for a span of any length.

    The record cannot tell "no news" from "the recorder was not looking", so it
    refuses. `uncovered` holds one `Coverage` per source that failed.
    """

    def __init__(self, uncovered: Sequence["Coverage"]):
        self.uncovered = list(uncovered)
        first = self.uncovered[0]
        self.source = first.source
        self.start = first.start
        self.end = first.end
        self.gaps = first.gaps
        gaps = ", ".join(f"{a} to {b}" for a, b in first.gaps)
        never = ", ".join(c.source for c in self.uncovered if c.last_success is None)
        late = ", ".join(c.source for c in self.uncovered if c.last_success is not None)
        causes = []
        if never:
            causes.append(f"{never} has no successful poll in or before the span")
        if late:
            causes.append(f"{late} went longer than two poll intervals plus "
                          f"{GAP_GRACE_S:g} s with no successful poll in the span")
        super().__init__(
            f"no record: {'; '.join(causes)} "
            f"{first.start} to {first.end} (gaps for {first.source}: {gaps})")


@dataclass(frozen=True)
class Coverage:
    """One source over one span. `gaps` is the part with no poll behind it."""

    source: str
    start: str
    end: str
    covered: bool
    gaps: Tuple[Tuple[str, str], ...]
    last_success: Optional[str]
    polls: int

    def as_dict(self) -> Dict[str, Any]:
        return {"source": self.source, "from": self.start, "to": self.end,
                "covered": self.covered, "polls": self.polls,
                "last_success": self.last_success,
                "gaps": [{"from": a, "to": b} for a, b in self.gaps]}


@dataclass(frozen=True)
class LabelPage:
    """One page of the live feed.

    `next_after` is the highest label id the read went through, whether the
    label matched the filters or not. A caller that sends it as `after` on its
    next call moves forward even when a filter matched nothing. It is the
    caller's `after` when nothing new was scanned. `more` says another matching
    label is waiting past this page.
    """

    labels: List[Dict[str, Any]]
    next_after: int
    more: bool


@dataclass(frozen=True)
class RawItem:
    """What a source adapter hands the store. `source_id` is the source's own id."""

    source: str
    headline: str
    url: str = ""
    body: Optional[str] = None
    tickers: Sequence[str] = field(default_factory=tuple)
    published_raw: Optional[str] = None
    source_id: Optional[str] = None


# ------------------------------------------------------------------- time

def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _as_datetime(value: Moment) -> datetime:
    if isinstance(value, str):
        try:
            value = datetime.fromisoformat(value)
        except ValueError:
            raise ValueError(f"{value!r} is not an ISO 8601 time") from None
    if value.tzinfo is None:
        raise ValueError(
            f"{value.isoformat()} has no timezone; every time here is UTC and "
            f"a zone is never guessed")
    return value.astimezone(timezone.utc)


def iso_utc(value: Moment) -> str:
    """`value` as fixed-width UTC text. A time without a zone is refused."""
    return _as_datetime(value).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def parse_published(raw: Optional[str]) -> Optional[str]:
    """A source's own time text in UTC, or None when it has no zone or no meaning.

    A timestamp with no zone is ambiguous, so it is not guessed.
    """
    if raw is None:
        return None
    text = str(raw).strip()
    if not text:
        return None
    if re.fullmatch(r"\d{9,10}(\.\d+)?", text):
        return iso_utc(datetime.fromtimestamp(float(text), timezone.utc))
    parsed: Optional[datetime] = None
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError:
        try:
            parsed = email.utils.parsedate_to_datetime(text)
        except (TypeError, ValueError, IndexError):
            return None
    if parsed is None or parsed.tzinfo is None:
        return None
    return iso_utc(parsed)


# ----------------------------------------------------------------- schema

_SCHEMA = """
CREATE TABLE IF NOT EXISTS news_item (
    id             INTEGER PRIMARY KEY AUTOINCREMENT,
    source         TEXT NOT NULL,
    source_id      TEXT NOT NULL,
    headline       TEXT NOT NULL,
    url            TEXT NOT NULL DEFAULT '',
    body           TEXT,
    tickers        TEXT NOT NULL DEFAULT '[]',
    published_raw  TEXT,
    published_utc  TEXT,
    recorded_at    TEXT NOT NULL,
    supersedes     INTEGER REFERENCES news_item(id)
);
CREATE INDEX IF NOT EXISTS idx_news_item_recorded ON news_item(recorded_at, id);
CREATE INDEX IF NOT EXISTS idx_news_item_source_id ON news_item(source, source_id, id);

CREATE TABLE IF NOT EXISTS news_label (
    id                  INTEGER PRIMARY KEY AUTOINCREMENT,
    item_id             INTEGER NOT NULL REFERENCES news_item(id),
    impact              TEXT NOT NULL
        CHECK (impact IN ('high', 'medium', 'low', 'unlabelled')),
    markets             TEXT NOT NULL DEFAULT '[]',
    classifier          TEXT NOT NULL,
    classifier_version  TEXT NOT NULL,
    labelled_at         TEXT NOT NULL,
    live                INTEGER NOT NULL CHECK (live IN (0, 1)),
    error               TEXT
);
CREATE INDEX IF NOT EXISTS idx_news_label_item ON news_label(item_id, labelled_at, id);

CREATE TABLE IF NOT EXISTS run_log (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    source      TEXT NOT NULL,
    started_at  TEXT NOT NULL,
    ended_at    TEXT NOT NULL,
    items       INTEGER NOT NULL DEFAULT 0,
    error       TEXT
);
CREATE INDEX IF NOT EXISTS idx_run_log_source ON run_log(source, ended_at);

CREATE TABLE IF NOT EXISTS classifier_request (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    requested_at  TEXT NOT NULL,
    backlog       INTEGER NOT NULL CHECK (backlog IN (0, 1))
);
CREATE INDEX IF NOT EXISTS idx_classifier_request_at
    ON classifier_request(requested_at, backlog);
"""

_TABLES = ("news_item", "news_label", "run_log", "classifier_request")


def _append_only_triggers() -> str:
    parts = []
    for table in _TABLES:
        for verb in ("UPDATE", "DELETE"):
            parts.append(
                f"CREATE TRIGGER IF NOT EXISTS {table}_no_{verb.lower()} "
                f"BEFORE {verb} ON {table} BEGIN "
                f"SELECT RAISE(ABORT, '{table} is append-only'); END;")
    return "\n".join(parts)


def _stamp(given: Stamp) -> str:
    """The stamp for a write: the moment given, the result of a clock, or now."""
    if given is None:
        return iso_utc(utc_now())
    return iso_utc(given() if callable(given) else given)


def _source_id(item: RawItem) -> str:
    if item.source_id:
        return str(item.source_id)
    return hashlib.sha256(f"{item.url}\n{item.headline}".encode()).hexdigest()[:32]


class NewsStore:
    """`news.db`. Each call opens its own short connection, as `pit_store` does."""

    def __init__(self, path: Union[str, Path], *, readonly: bool = False):
        self.path = str(path)
        self.readonly = readonly

    @classmethod
    def from_env(cls, *, readonly: bool = False) -> "NewsStore":
        import os

        return cls(os.environ.get(DB_ENV) or DEFAULT_DB, readonly=readonly)

    # ---------------------------------------------------------- connections

    def _connect(self) -> sqlite3.Connection:
        if self.readonly:
            conn = sqlite3.connect(f"file:{self.path}?mode=ro", uri=True,
                                   timeout=30, isolation_level=None)
            conn.execute("PRAGMA query_only = ON")
        else:
            conn = sqlite3.connect(self.path, timeout=30, isolation_level=None)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA busy_timeout = 30000")
        return conn

    @contextlib.contextmanager
    def _read(self) -> Iterator[sqlite3.Connection]:
        conn = self._connect()
        try:
            yield conn
        finally:
            conn.close()

    @contextlib.contextmanager
    def _write(self) -> Iterator[sqlite3.Connection]:
        """One transaction. Committed on exit, rolled back on an exception."""
        if self.readonly:
            raise PermissionError("this store was opened read-only")
        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE")
            try:
                yield conn
            except BaseException:
                conn.execute("ROLLBACK")
                raise
            conn.execute("COMMIT")
        finally:
            conn.close()

    def init_schema(self) -> None:
        conn = self._connect()
        try:
            conn.execute("PRAGMA journal_mode = WAL")
            conn.executescript(_SCHEMA)
            conn.executescript(_append_only_triggers())
        finally:
            conn.close()

    # --------------------------------------------------------------- writes

    def record(self, items: Iterable[RawItem], *,
               recorded_at: Stamp = None) -> List[int]:
        """Write items the store has not seen. Returns the new row ids.

        An item is compared with the latest row for its `(source, source_id)`.
        The same headline and URL is skipped. Any other headline or URL is
        written with `supersedes` naming that latest row, and that includes a
        return to an earlier headline: the source says A, then B, then A, and
        the record must say so.

        The timestamp is taken after the write lock is held, so no row can be
        stamped earlier than one already committed. `recorded_at` is a moment
        to use as given, or a clock to call once the lock is held.
        """
        new_ids: List[int] = []
        with self._write() as conn:
            stamp = _stamp(recorded_at)
            for item in items:
                if not item.headline or not item.headline.strip():
                    raise ValueError(
                        f"an item from {item.source} has no headline")
                sid = _source_id(item)
                url = item.url or ""
                earlier = conn.execute(
                    "SELECT id, headline, url FROM news_item "
                    "WHERE source = ? AND source_id = ? "
                    "ORDER BY id DESC LIMIT 1", (item.source, sid)).fetchone()
                if (earlier and earlier["headline"] == item.headline
                        and earlier["url"] == url):
                    continue
                cursor = conn.execute(
                    "INSERT INTO news_item (source, source_id, headline, url, "
                    "body, tickers, published_raw, published_utc, recorded_at, "
                    "supersedes) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (item.source, sid, item.headline, url, item.body,
                     json.dumps(list(item.tickers)), item.published_raw,
                     parse_published(item.published_raw), stamp,
                     earlier["id"] if earlier else None))
                new_ids.append(cursor.lastrowid)
        return new_ids

    def label(self, item_id: int, *, impact: str, markets: Sequence[str],
              classifier: str, classifier_version: str,
              error: Optional[str] = None,
              labelled_at: Stamp = None) -> int:
        """Write one label for an item, in its own transaction. Returns its id."""
        if not classifier_version or not classifier_version.strip():
            raise ValueError(
                "a label needs a classifier_version (the prompt hash), so a "
                "prompt change is told from the old labels")
        with self._write() as conn:
            stamp = _stamp(labelled_at)
            item = conn.execute("SELECT recorded_at FROM news_item WHERE id = ?",
                                (item_id,)).fetchone()
            if item is None:
                raise ValueError(f"there is no news item {item_id}")
            age = _as_datetime(stamp) - _as_datetime(item["recorded_at"])
            cursor = conn.execute(
                "INSERT INTO news_label (item_id, impact, markets, classifier, "
                "classifier_version, labelled_at, live, error) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (item_id, impact, json.dumps(list(markets)), classifier,
                 classifier_version, stamp, int(age <= LIVE_WINDOW), error))
            return cursor.lastrowid

    def log_poll(self, source: str, started_at: Moment, ended_at: Moment,
                 items: int, error: Optional[str] = None) -> int:
        with self._write() as conn:
            cursor = conn.execute(
                "INSERT INTO run_log (source, started_at, ended_at, items, error) "
                "VALUES (?, ?, ?, ?, ?)",
                (source, iso_utc(started_at), iso_utc(ended_at), items, error))
            return cursor.lastrowid

    def log_request(self, requested_at: Moment, *, backlog: bool) -> None:
        """Count one request to a classifier service that has a daily budget.

        `backlog` is True when it uses the backlog's share of that budget: the
        item is past the live window, or its source is optional.
        """
        with self._write() as conn:
            conn.execute(
                "INSERT INTO classifier_request (requested_at, backlog) "
                "VALUES (?, ?)", (iso_utc(requested_at), int(backlog)))

    # ---------------------------------------------------------------- reads

    def items(self, start: Moment, end: Moment, known_at: Moment, *,
              require: Mapping[str, float],
              min_impact: Optional[str] = None,
              markets: Optional[Sequence[str]] = None,
              classifier_version: Optional[str] = None,
              live_only: bool = True) -> List[Dict[str, Any]]:
        """Items recorded in `[start, end]` and by `known_at`, oldest first.

        Each item carries its newest label visible at `known_at` (`labelled_at
        <= known_at`), or None. `live_only` (the default) hides a label made
        more than ten minutes after its item was recorded, so a re-label by a
        newer classifier cannot reach a reader who did not ask for it.
        `classifier_version` keeps only that version's labels.

        `require` maps each source the caller depends on to its poll interval in
        seconds. A source with a gap in the span raises `NoRecord`. A caller
        that depends on nothing passes `{}` on purpose.

        `min_impact` and `markets` keep an item only when its label passes. An
        `unlabelled` label passes both, because a classifier failure is never
        read as low impact. An item with no visible label is dropped once either
        filter is set.
        """
        if min_impact is not None and min_impact not in _RANK:
            raise ValueError(
                f"min_impact must be one of {sorted(_RANK)}, not {min_impact!r}")
        start_s, end_s, known_s = iso_utc(start), iso_utc(end), iso_utc(known_at)
        stop = min(end_s, known_s)
        uncovered = [
            cover for cover in (
                self.coverage(source, start_s, end_s, interval_s=interval,
                              known_at=known_s)
                for source, interval in require.items())
            if not cover.covered]
        if uncovered:
            raise NoRecord(uncovered)
        wanted = {m.upper() for m in markets} if markets else set()
        rows = self._items_with_labels(start_s, stop, known_s, classifier_version,
                                       live_only)
        return [row for row in rows if _passes(row["label"], min_impact, wanted)]

    def coverage(self, source: str, start: Moment, end: Moment, *,
                 interval_s: float,
                 known_at: Optional[Moment] = None) -> Coverage:
        """Whether `source` was being polled across `[start, end]`.

        A gap is an unobserved stretch longer than twice `interval_s` plus
        `GAP_GRACE_S`, from the end of one successful poll to the end of the
        next. It bounds the time and does not count missed polls. The polls
        considered run from the last success at or before `start`, through
        every success inside the span, to the first success after `end`, all
        only as far as `known_at` (a poll that ended later was not known). With
        no success after `end` yet, the gap from the last one runs to `end`.
        The span is clamped to `known_at`. With no poll before `start`, the
        leading gap runs from `start` to the first success. With no success at
        all, the whole span is one gap.
        """
        start_s, end_s = iso_utc(start), iso_utc(end)
        if end_s < start_s:
            raise ValueError(f"the span ends ({end_s}) before it starts ({start_s})")
        known_s = iso_utc(known_at) if known_at is not None else None
        if known_s is not None and end_s > known_s:
            end_s = max(known_s, start_s)
        with self._read() as conn:
            ended = [row["ended_at"] for row in conn.execute(
                "SELECT ended_at FROM run_log WHERE source = ? AND error IS NULL "
                "AND (? IS NULL OR ended_at <= ?) ORDER BY ended_at",
                (source, known_s, known_s))]
        before = [t for t in ended if t <= start_s]
        inside = [t for t in ended if start_s < t <= end_s]
        closing = [t for t in ended if t > end_s][:1]
        points = before[-1:] + inside + closing
        limit = 2 * interval_s + GAP_GRACE_S
        gaps: List[Tuple[str, str]] = []
        if not points:
            gaps.append((start_s, end_s))
        else:
            if not before and _seconds(points[0], start_s) > limit:
                gaps.append((start_s, min(points[0], end_s)))
            for earlier, later in zip(points, points[1:]):
                if _seconds(later, earlier) > limit:
                    gaps.append((max(earlier, start_s), min(later, end_s)))
            if not closing and _seconds(end_s, points[-1]) > limit:
                gaps.append((max(points[-1], start_s), end_s))
        seen = before[-1:] + inside
        return Coverage(source=source, start=start_s, end=end_s,
                        covered=not gaps, gaps=tuple(gaps),
                        last_success=seen[-1] if seen else None,
                        polls=len(inside))

    def last_success(self, source: str, known_at: Optional[Moment] = None
                     ) -> Optional[Dict[str, Any]]:
        """The newest poll of `source` with no error, or None."""
        known_s = iso_utc(known_at) if known_at is not None else None
        with self._read() as conn:
            row = conn.execute(
                "SELECT * FROM run_log WHERE source = ? AND error IS NULL "
                "AND (? IS NULL OR ended_at <= ?) "
                "ORDER BY ended_at DESC, id DESC LIMIT 1",
                (source, known_s, known_s)).fetchone()
        return dict(row) if row else None

    def poll_health(self, intervals: Mapping[str, float], now: Moment, *,
                    within: int = 3) -> Dict[str, Dict[str, Any]]:
        """Per source: its newest successful poll at `now`, and whether it is stale.

        A source is stale when it has no successful poll, or its newest one
        ended more than `within` intervals before `now`. Failed polls never keep
        a source fresh. The container healthcheck and `/health` both read this.
        """
        now_s = iso_utc(now)
        health: Dict[str, Dict[str, Any]] = {}
        for name, interval in intervals.items():
            row = self.last_success(name, now_s)
            last = row["ended_at"] if row else None
            stale = last is None or _seconds(now_s, last) > within * interval
            health[name] = {"interval_s": interval, "last_success": last,
                            "stale": stale}
        return health

    def trailing_failures(self, source: str) -> int:
        """How many polls of `source`, newest first, failed before a success."""
        with self._read() as conn:
            rows = conn.execute(
                "SELECT error FROM run_log WHERE source = ? "
                "ORDER BY ended_at DESC, id DESC", (source,))
            count = 0
            for row in rows:
                if row["error"] is None:
                    break
                count += 1
        return count

    UNLABELLED_SQL = (
        "SELECT i.id, i.source, i.headline, i.recorded_at FROM news_item i "
        "WHERE i.id > ? AND NOT EXISTS ("
        "  SELECT 1 FROM news_label l WHERE l.item_id = i.id) "
        "ORDER BY i.id LIMIT ?")

    def unlabelled(self, limit: int = 1, *, after_id: int = 0) -> List[Dict[str, Any]]:
        """Items past `after_id` that have no label of any kind, oldest first.

        Each is `id`, `source`, `headline` and `recorded_at`, and nothing else:
        the classifier labels a headline, and `LabelQueue` orders by the other
        three and holds every item it has not labelled in memory. A body can be
        long, so it is never read.

        Oldest first, by id. `LabelQueue` calls this with the highest id it has
        already loaded as `after_id`, so a call looks only at what is new. The
        walk is a range search on the primary key and each item is one probe of
        the label index. It does not read the whole table on each call.

        An item labelled `unlabelled` has a label and is not returned: that
        label was written after two replies that did not parse.
        """
        with self._read() as conn:
            rows = conn.execute(self.UNLABELLED_SQL, (after_id, limit)).fetchall()
        return [{"id": row["id"], "source": row["source"],
                 "headline": row["headline"], "recorded_at": row["recorded_at"]}
                for row in rows]

    def requests_on(self, day: str) -> Tuple[int, int]:
        """The requests counted on the UTC `day` (YYYY-MM-DD): all of them, and
        those that used the backlog's share."""
        with self._read() as conn:
            total, backlog = conn.execute(
                "SELECT COUNT(*), COALESCE(SUM(backlog), 0) FROM classifier_request "
                "WHERE requested_at BETWEEN ? AND ?",
                (f"{day}T00", f"{day}T24")).fetchone()
        return total, backlog

    def labels_after(self, label_id: int, require: Mapping[str, float], *,
                     since: Moment, now: Optional[Moment] = None,
                     min_impact: Optional[str] = None,
                     markets: Optional[Sequence[str]] = None,
                     classifier_version: Optional[str] = None,
                     live_only: bool = True,
                     limit: Optional[int] = None) -> LabelPage:
        """Labels with `id > label_id`, in id order, each with its item.

        This is the live feed. A reader keeps the last id it stored and asks for
        what came after. That is safe because the classifier is the only writer
        of `news_label` and writes one label per transaction: SQLite runs one
        writer at a time, so ids grow in commit order, and a label that commits
        later never has a lower id than one already returned. Only committed
        rows are visible to this read.

        Labels are returned up to the first one with `labelled_at > now`, which
        is not yet knowable at `now`. Stopping there, instead of skipping it,
        keeps the reader's cursor from jumping over a label it has not seen.

        Coverage of the sources in `require` is checked from `since` (the
        caller's previous `known_at`) to `now`. A gap raises `NoRecord`, so an
        empty answer is never a quiet reading of a dead source.

        `min_impact`, `markets`, `classifier_version` and `live_only` filter as
        in `items`. `limit` caps how many are returned.

        The page carries `next_after`: the highest label id the read went
        through, a dropped label included. A poller that filters sends it as
        its next `after`, so a filter that matches nothing does not hold the
        cursor in place. It stops before a label that is not yet knowable, and
        it is `label_id` itself when nothing new was scanned. `more` is true
        when `limit` cut the page and a further matching label is waiting.
        """
        if min_impact is not None and min_impact not in _RANK:
            raise ValueError(
                f"min_impact must be one of {sorted(_RANK)}, not {min_impact!r}")
        since_s = iso_utc(since)
        now_s = iso_utc(now if now is not None else utc_now())
        if since_s > now_s:
            raise ValueError(f"since ({since_s}) is after now ({now_s})")
        uncovered = [
            cover for cover in (
                self.coverage(source, since_s, now_s, interval_s=interval,
                              known_at=now_s)
                for source, interval in require.items())
            if not cover.covered]
        if uncovered:
            raise NoRecord(uncovered)
        wanted = {m.upper() for m in markets} if markets else set()
        found: List[Dict[str, Any]] = []
        next_after, more = label_id, False
        with self._read() as conn:
            rows = conn.execute(
                "SELECT i.*, l.id AS l_id, l.impact AS l_impact, "
                "l.markets AS l_markets, l.classifier AS l_classifier, "
                "l.classifier_version AS l_version, "
                "l.labelled_at AS l_labelled_at, l.live AS l_live, "
                "l.error AS l_error "
                "FROM news_label l JOIN news_item i ON i.id = l.item_id "
                "WHERE l.id > ? ORDER BY l.id", (label_id,))
            for row in rows:
                if row["l_labelled_at"] > now_s:
                    break
                label = _label_dict(row)
                if (not (live_only and not row["l_live"])
                        and not (classifier_version
                                 and row["l_version"] != classifier_version)
                        and _passes(label, min_impact, wanted)):
                    if limit is not None and len(found) >= limit:
                        more = True
                        break
                    found.append({"label_id": row["l_id"],
                                  "item": _item_dict(row), "label": label})
                next_after = row["l_id"]
        return LabelPage(found, next_after, more)

    def liveness(self, known_at: Optional[Moment] = None) -> Dict[str, Optional[str]]:
        """The newest `recorded_at` over every item and the newest `labelled_at`
        over every label, as of `known_at`. No filter applies: a reader uses the
        two to see that items keep arriving and that the classifier keeps up."""
        known_s = iso_utc(known_at if known_at is not None else utc_now())
        with self._read() as conn:
            item = conn.execute(
                "SELECT MAX(recorded_at) FROM news_item WHERE recorded_at <= ?",
                (known_s,)).fetchone()[0]
            label = conn.execute(
                "SELECT MAX(labelled_at) FROM news_label WHERE labelled_at <= ?",
                (known_s,)).fetchone()[0]
        return {"last_item_recorded_at": item, "last_labelled_at": label}

    def _items_with_labels(self, start_s: str, stop: str, known_s: str,
                           classifier_version: Optional[str],
                           live_only: bool) -> List[Dict[str, Any]]:
        with self._read() as conn:
            rows = conn.execute(
                "SELECT i.*, l.id AS l_id, l.impact AS l_impact, "
                "l.markets AS l_markets, l.classifier AS l_classifier, "
                "l.classifier_version AS l_version, "
                "l.labelled_at AS l_labelled_at, l.live AS l_live, "
                "l.error AS l_error "
                "FROM news_item i LEFT JOIN news_label l ON l.id = ("
                "  SELECT id FROM news_label WHERE item_id = i.id "
                "  AND labelled_at <= :known "
                "  AND (:version IS NULL OR classifier_version = :version) "
                "  AND (:live = 0 OR live = 1) "
                "  ORDER BY labelled_at DESC, id DESC LIMIT 1) "
                "WHERE i.recorded_at >= :start AND i.recorded_at <= :stop "
                "ORDER BY i.recorded_at, i.id",
                {"known": known_s, "version": classifier_version,
                 "live": int(live_only), "start": start_s, "stop": stop},
            ).fetchall()
        return [{**_item_dict(row), "label": _label_dict(row)} for row in rows]


def _label_dict(row: sqlite3.Row) -> Optional[Dict[str, Any]]:
    if row["l_id"] is None:
        return None
    return {
        "id": row["l_id"], "impact": row["l_impact"],
        "markets": json.loads(row["l_markets"]),
        "classifier": row["l_classifier"],
        "classifier_version": row["l_version"],
        "labelled_at": row["l_labelled_at"], "live": bool(row["l_live"]),
        "error": row["l_error"],
    }


def _passes(label: Optional[Dict[str, Any]], min_impact: Optional[str],
            wanted: set) -> bool:
    if min_impact is None and not wanted:
        return True
    if label is None:
        return False
    if label["impact"] == UNLABELLED:
        return True
    if min_impact is not None and _RANK[label["impact"]] < _RANK[min_impact]:
        return False
    if wanted and not wanted & {m.upper() for m in label["markets"]}:
        return False
    return True


def _seconds(later: str, earlier: str) -> float:
    return (_as_datetime(later) - _as_datetime(earlier)).total_seconds()


def _item_dict(row: sqlite3.Row) -> Dict[str, Any]:
    return {
        "id": row["id"], "source": row["source"], "source_id": row["source_id"],
        "headline": row["headline"], "url": row["url"], "body": row["body"],
        "tickers": json.loads(row["tickers"]),
        "published_raw": row["published_raw"],
        "published_utc": row["published_utc"],
        "recorded_at": row["recorded_at"], "supersedes": row["supersedes"],
    }
