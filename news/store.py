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
   source has no successful poll raises `NoRecord`. It never answers "no news".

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
from typing import Any, Dict, Iterable, Iterator, List, Mapping, Optional, Sequence, Tuple, Union

DEFAULT_DB = "db_cache/news.db"
DB_ENV = "NEMO_NEWS_DB"

# A label is live when it was written within this long of its item's
# `recorded_at`. A later label (a new classifier run over old items) was made
# with hindsight and is not what a reader could have had at the time.
LIVE_WINDOW = timedelta(minutes=10)

IMPACTS = ("high", "medium", "low")
UNLABELLED = "unlabelled"
_RANK = {"low": 1, "medium": 2, "high": 3}

Moment = Union[datetime, str]


class NoRecord(Exception):
    """A required source has no successful poll across part of the span.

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
        names = ", ".join(c.source for c in self.uncovered)
        super().__init__(
            f"no record: {names} has no successful poll across the span "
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
    supersedes     INTEGER REFERENCES news_item(id),
    UNIQUE (source, source_id, headline, url)
);
CREATE INDEX IF NOT EXISTS idx_news_item_recorded ON news_item(recorded_at, id);
CREATE INDEX IF NOT EXISTS idx_news_item_source_id ON news_item(source, source_id);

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
"""

_TABLES = ("news_item", "news_label", "run_log")


def _append_only_triggers() -> str:
    parts = []
    for table in _TABLES:
        for verb in ("UPDATE", "DELETE"):
            parts.append(
                f"CREATE TRIGGER IF NOT EXISTS {table}_no_{verb.lower()} "
                f"BEFORE {verb} ON {table} BEGIN "
                f"SELECT RAISE(ABORT, '{table} is append-only'); END;")
    return "\n".join(parts)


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
               recorded_at: Optional[Moment] = None) -> List[int]:
        """Write items the store has not seen. Returns the new row ids.

        A row that matches an existing `(source, source_id, headline, url)` is
        skipped. A row with the same `(source, source_id)` and a new headline or
        URL is written with `supersedes` naming the latest earlier row.
        """
        stamp = iso_utc(recorded_at if recorded_at is not None else utc_now())
        new_ids: List[int] = []
        with self._write() as conn:
            for item in items:
                if not item.headline or not item.headline.strip():
                    raise ValueError(
                        f"an item from {item.source} has no headline")
                sid = _source_id(item)
                url = item.url or ""
                exact = conn.execute(
                    "SELECT 1 FROM news_item WHERE source = ? AND source_id = ? "
                    "AND headline = ? AND url = ?",
                    (item.source, sid, item.headline, url)).fetchone()
                if exact:
                    continue
                earlier = conn.execute(
                    "SELECT id FROM news_item WHERE source = ? AND source_id = ? "
                    "ORDER BY id DESC LIMIT 1", (item.source, sid)).fetchone()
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
              labelled_at: Optional[Moment] = None) -> int:
        """Write one label for an item, in its own transaction. Returns its id."""
        stamp = iso_utc(labelled_at if labelled_at is not None else utc_now())
        with self._write() as conn:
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

    # ---------------------------------------------------------------- reads

    def items(self, start: Moment, end: Moment, known_at: Moment, *,
              require: Mapping[str, float]) -> List[Dict[str, Any]]:
        """Items recorded in `[start, end]` and by `known_at`, oldest first."""
        start_s, end_s, known_s = iso_utc(start), iso_utc(end), iso_utc(known_at)
        stop = min(end_s, known_s)
        with self._read() as conn:
            rows = conn.execute(
                "SELECT * FROM news_item WHERE recorded_at >= ? AND "
                "recorded_at <= ? ORDER BY recorded_at, id",
                (start_s, stop)).fetchall()
        return [{**_item_dict(row), "label": None} for row in rows]


def _item_dict(row: sqlite3.Row) -> Dict[str, Any]:
    return {
        "id": row["id"], "source": row["source"], "source_id": row["source_id"],
        "headline": row["headline"], "url": row["url"], "body": row["body"],
        "tickers": json.loads(row["tickers"]),
        "published_raw": row["published_raw"],
        "published_utc": row["published_utc"],
        "recorded_at": row["recorded_at"], "supersedes": row["supersedes"],
    }
