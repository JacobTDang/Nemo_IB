"""The nightly copy of the two append-only stores: pit.db and news.db.

Each store has its own file prefix and its own 14-file window. A source that is
missing, empty, not SQLite or failing `PRAGMA quick_check` is refused before a
copy is written and before an older copy is pruned: a backup that replaces
yesterday's good file with a bad one is worse than no backup.
"""
from __future__ import annotations

import datetime
import json
import sqlite3

import pytest

from research import backup_job, discord_post


class Clock(datetime.datetime):
    @classmethod
    def now(cls, tz=None):
        assert tz is datetime.timezone.utc, "the backup date must be UTC"
        return cls(2026, 12, 15, 23, 30, tzinfo=tz)


def make_db(path, rows=3):
    conn = sqlite3.connect(path)
    conn.execute("CREATE TABLE t (id INTEGER PRIMARY KEY, body TEXT)")
    conn.executemany("INSERT INTO t (body) VALUES (?)", [("x" * 200,)] * rows)
    conn.commit()
    conn.close()


@pytest.fixture
def stores(tmp_path, monkeypatch):
    pit, news = tmp_path / "pit.db", tmp_path / "news.db"
    make_db(pit)
    make_db(news)
    backups = tmp_path / "backups"
    monkeypatch.setattr(backup_job, "SOURCE", pit)
    monkeypatch.setattr(backup_job, "NEWS_SOURCE", news)
    monkeypatch.setattr(backup_job, "BACKUPS", backups)
    monkeypatch.setattr(backup_job.datetime, "datetime", Clock)
    return pit, news, backups


@pytest.fixture
def posts(monkeypatch):
    sent = []
    monkeypatch.setattr(discord_post, "_http_send",
                        lambda url, body: sent.append(json.dumps(body)))
    return sent


def names(backups):
    return sorted(p.name for p in backups.iterdir())


def rows(path):
    conn = sqlite3.connect(path)
    try:
        return conn.execute("SELECT COUNT(*) FROM t").fetchone()[0]
    finally:
        conn.close()


def test_both_stores_are_copied_under_their_own_names(stores):
    _, _, backups = stores
    assert backup_job.main() == 0
    assert names(backups) == ["news-2026-12-15.db", "pit-2026-12-15.db"]
    assert rows(backups / "news-2026-12-15.db") == 3
    assert rows(backups / "pit-2026-12-15.db") == 3


def test_each_store_keeps_its_own_fourteen_files(stores):
    _, _, backups = stores
    backups.mkdir()
    for day in range(1, 17):
        make_db(backups / f"pit-2026-11-{day:02d}.db")
    for day in range(1, 4):
        make_db(backups / f"news-2026-11-{day:02d}.db")
    assert backup_job.main() == 0
    kept = names(backups)
    assert sum(n.startswith("pit-") for n in kept) == 14
    assert sum(n.startswith("news-") for n in kept) == 4, "pit's window never touches news"
    assert "pit-2026-11-01.db" not in kept and "pit-2026-11-03.db" not in kept
    assert "news-2026-11-01.db" in kept


def test_news_going_over_the_window_does_not_remove_pit_copies(stores):
    _, _, backups = stores
    backups.mkdir()
    for day in range(1, 3):
        make_db(backups / f"pit-2026-11-{day:02d}.db")
    for day in range(1, 16):
        make_db(backups / f"news-2026-11-{day:02d}.db")
    assert backup_job.main() == 0
    kept = names(backups)
    assert sum(n.startswith("news-") for n in kept) == 14
    assert sum(n.startswith("pit-") for n in kept) == 3


def bad_empty(path):
    path.write_bytes(b"")


def bad_text(path):
    path.write_text("this is not a database, and is long enough to fill a page " * 400)


def bad_corrupt(path):
    path.unlink()
    make_db(path, rows=400)
    data = bytearray(path.read_bytes())
    assert len(data) > 3 * 4096
    data[4096 * 2: 4096 * 3] = b"\xff" * 4096
    path.write_bytes(bytes(data))


def bad_missing(path):
    path.unlink()


def bad_unused_pages(path):
    """Opens, reads and copies without an error, but `quick_check` reports it."""
    path.unlink()
    make_db(path, rows=300)
    conn = sqlite3.connect(path)
    conn.execute("CREATE INDEX idx ON t (body)")
    conn.commit()
    conn.execute("PRAGMA writable_schema = ON")
    conn.execute("DELETE FROM sqlite_master WHERE name = 'idx'")
    conn.commit()
    conn.close()


DAMAGE = [(bad_empty, "is empty"), (bad_text, "is not a SQLite file"),
          (bad_corrupt, "quick_check"), (bad_unused_pages, "quick_check"),
          (bad_missing, "is not there")]


@pytest.mark.parametrize("damage, phrase", DAMAGE, ids=lambda v: getattr(v, "__name__", v))
@pytest.mark.parametrize("which", ["news", "pit"])
def test_a_bad_source_is_refused_before_any_copy_or_prune(stores, posts, capsys, which,
                                                          damage, phrase):
    pit, news, backups = stores
    target = news if which == "news" else pit
    backups.mkdir()
    for day in range(1, 16):
        make_db(backups / f"{which}-2026-11-{day:02d}.db")
    before = names(backups)
    damage(target)
    assert backup_job.main() == 1
    kept = names(backups)
    assert [n for n in kept if n.startswith(f"{which}-")] == [
        n for n in before if n.startswith(f"{which}-")], \
        "no copy written and no older copy pruned for the bad store"
    other_name = "pit" if which == "news" else "news"
    assert f"{other_name}-2026-12-15.db" in kept, "the other store is still copied"
    err = capsys.readouterr().err
    assert target.name in err and phrase in err
    assert posts and target.name in posts[0], "the #ops card names the file"


def test_an_empty_file_does_not_replace_the_copy_of_the_same_day(stores):
    _, news, backups = stores
    assert backup_job.main() == 0
    good = (backups / "news-2026-12-15.db").read_bytes()
    bad_empty(news)
    assert backup_job.main() == 1
    assert (backups / "news-2026-12-15.db").read_bytes() == good


def test_a_failed_copy_leaves_no_partial_file_that_counts_in_the_window(
        stores, monkeypatch, capsys):
    _, _, backups = stores

    def broken(self, target, **kwargs):
        raise sqlite3.OperationalError("disk I/O error")

    class Conn(sqlite3.Connection):
        backup = broken

    real = sqlite3.connect
    monkeypatch.setattr(backup_job.sqlite3, "connect",
                        lambda *a, **k: real(*a, factory=Conn, **k))
    assert backup_job.main() == 1
    assert not any(p.name.endswith((".db", ".partial")) for p in backups.iterdir())
    err = capsys.readouterr().err
    assert "pit" in err and "news" in err and "disk I/O error" in err


@pytest.mark.parametrize("error", [OSError(28, "No space left on device"),
                                   sqlite3.OperationalError("disk I/O error")],
                         ids=["OSError", "OperationalError"])
@pytest.mark.parametrize("failing, other", [("pit", "news"), ("news", "pit")])
def test_one_store_failing_to_copy_does_not_skip_the_other(
        stores, monkeypatch, posts, capsys, failing, other, error):
    _, _, backups = stores
    real = backup_job.backup_store

    def flaky(prefix, source, today):
        if prefix == failing:
            raise error
        return real(prefix, source, today)

    monkeypatch.setattr(backup_job, "backup_store", flaky)
    assert backup_job.main() == 1, "the job still ends non-zero"
    assert names(backups) == [f"{other}-2026-12-15.db"], "the other store is copied"
    err = capsys.readouterr().err
    assert failing in err and type(error).__name__ in err and str(error) in err
    assert posts and failing in posts[0], "the #ops card names the store that failed"


def test_the_card_reports_both_files(stores, posts):
    assert backup_job.main() == 0
    assert posts, "one card is posted"
