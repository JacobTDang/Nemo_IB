"""Nightly copy of the two append-only stores: `pit.db` and `news.db`.

Each store is copied to `<prefix>-<UTC date>.db` and keeps its own window of the
last 14 copies (its own glob, so one store's pruning never touches the other's).

A source is checked before anything is written. It must exist, be a non-empty
SQLite file, and pass `PRAGMA quick_check`. A mistyped volume gives a missing or
empty path, and a damaged file can still open: a backup that replaces yesterday's
good copy with either is worse than no backup. A refused store writes no copy and
prunes nothing. Any other failure of one store (a full disk, an I/O error) is
recorded the same way. Each store is handled on its own: the other is still
copied, and the job exits 1 at the end.
"""
from __future__ import annotations

import datetime
import os
import pathlib
import sqlite3
import sys
from typing import List, Tuple

from research import discord_post


SOURCE = pathlib.Path("/app/data/pit.db")
NEWS_SOURCE = pathlib.Path("/app/data/news.db")
BACKUPS = pathlib.Path("/backups")
KEEP = 14
SQLITE_HEADER = b"SQLite format 3\x00"


class Refused(Exception):
    """A source that must not be copied. The message names the file."""


def check_source(path: pathlib.Path) -> None:
    """Raise `Refused` unless `path` is a non-empty SQLite file that passes `quick_check`."""
    if not path.exists():
        raise Refused(f"{path} is not there -- check the volume mount")
    if path.stat().st_size == 0:
        raise Refused(f"{path} is empty -- check the volume mount")
    with open(path, "rb") as handle:
        if handle.read(len(SQLITE_HEADER)) != SQLITE_HEADER:
            raise Refused(f"{path} is not a SQLite file")
    try:
        conn = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
        try:
            problems = [row[0] for row in conn.execute("PRAGMA quick_check")]
        finally:
            conn.close()
    except sqlite3.DatabaseError as exc:
        raise Refused(f"{path} fails PRAGMA quick_check: {exc}") from None
    if problems != ["ok"]:
        first = " ".join(problems[0].splitlines()[:3])[:200]
        raise Refused(f"{path} fails PRAGMA quick_check: {first}")


def backup_store(prefix: str, source: pathlib.Path,
                 today: datetime.date) -> Tuple[pathlib.Path, int]:
    """Copy `source` to `<prefix>-<today>.db`. Returns the copy and how many old ones went."""
    check_source(source)
    BACKUPS.mkdir(parents=True, exist_ok=True)
    dest = BACKUPS / f"{prefix}-{today.isoformat()}.db"
    partial = dest.with_name(dest.name + ".partial")
    reader = sqlite3.connect(f"file:{source}?mode=ro", uri=True)
    writer = sqlite3.connect(partial)
    try:
        reader.backup(writer)
    except BaseException:
        writer.close()
        partial.unlink(missing_ok=True)
        raise
    finally:
        writer.close()
        reader.close()
    os.replace(partial, dest)
    stale = sorted(BACKUPS.glob(f"{prefix}-*.db"))[:-KEEP]
    for path in stale:
        path.unlink()
    return dest, len(stale)


def main() -> int:
    elapsed = discord_post.stopwatch()
    today = datetime.datetime.now(datetime.timezone.utc).date()
    written = removed = 0
    errors: List[str] = []
    for prefix, source in (("pit", SOURCE), ("news", NEWS_SOURCE)):
        try:
            dest, gone = backup_store(prefix, source, today)
        except (Refused, OSError, sqlite3.Error) as exc:
            message = (str(exc) if isinstance(exc, Refused)
                       else f"{prefix}: {type(exc).__name__}: {exc}")
            print(message, file=sys.stderr)
            errors.append(message)
            continue
        written += dest.stat().st_size
        removed += gone
        print(f"wrote {dest} ({dest.stat().st_size} bytes), "
              f"removed {gone} older than the last {KEEP}")
    result = {"bytes": written, "removed": removed}
    if errors:
        result["error"] = "\n".join(errors)
        return discord_post.finish("research-backup", 1, result, seconds=elapsed())
    return discord_post.finish("research-backup", 0, result, seconds=elapsed())


if __name__ == "__main__":
    raise SystemExit(main())
