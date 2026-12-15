"""The always-on news recorder: `python -m news.recorder`.

One thread per source polls at that source's interval and writes what it sees
into `news.db`, plus one `run_log` row per poll. A source that fails three polls
in a row posts one card to #ops, and one more when it recovers.

A failed poll is data, not a crash: it is logged, printed, and counted. A store
write that fails, or a worker that dies of anything else, is a crash: the
process stops with a non-zero code and the container restarts.
"""
from __future__ import annotations

import argparse
import signal
import sqlite3
import sys
import threading
import time
import traceback
from datetime import datetime, timedelta
from typing import Any, Callable, List, Optional, Sequence

from news.classifier import GroqClassifier, label_item
from news.sources import PartialFetch, Source, SourceError, all_sources
from news.store import NewsStore, _as_datetime, utc_now
from research import discord_post

JOB = "news-recorder"
DOWN_AFTER = 3
CLASSIFIER_IDLE_S = 5.0


def _warn(message: str) -> None:
    print(f"{JOB}: {discord_post.redact(message)}", file=sys.stderr, flush=True)


def _since(store: NewsStore, source: Source, started: datetime) -> datetime:
    """Ask from the start of the last good poll, so nothing between polls is missed."""
    last = store.last_success(source.name)
    if last is not None:
        return _as_datetime(last["started_at"])
    return started - timedelta(seconds=source.interval_s)


def poll_once(store: NewsStore, source: Source, *,
              now: Callable[[], datetime] = utc_now) -> Optional[str]:
    """Poll `source` once, record what it returned, log the poll.

    Returns the error text of a failed poll, or None. A fetch that raises is a
    failed poll; the items a `PartialFetch` carries are still recorded. A store
    failure propagates.
    """
    started = now()
    since = _since(store, source, started)
    items: List[Any] = []
    error: Optional[str] = None
    try:
        items = source.fetch(since)
    except PartialFetch as exc:
        items, error = exc.items, f"{type(exc).__name__}: {exc}"
    except SourceError as exc:
        error = f"{type(exc).__name__}: {exc}"
    except Exception as exc:
        # Not a failure the adapter named: a bug, so its stack is kept.
        error = f"{type(exc).__name__}: {exc}"
        _warn(f"{source.name}: the fetch raised\n{traceback.format_exc()}")
    new = store.record(items, recorded_at=now()) if items else []
    store.log_poll(source.name, started, now(), len(new), error)
    if error is not None:
        _warn(f"{source.name}: poll failed: {error}")
    return error


class FailureWatch:
    """Post one #ops card when a source fails 3 polls in a row, one when it recovers.

    A card that cannot be posted is printed and retried at the next poll, so a
    Discord outage delays a card and never drops it.
    """

    def __init__(self, source: str, post: Callable[[dict], None], *,
                 failures: int = 0):
        self.source = source
        self._post = post
        self.failures = failures
        self.down = failures >= DOWN_AFTER

    def _send(self, payload: dict) -> bool:
        try:
            self._post(payload)
        except discord_post.DiscordError as exc:
            _warn(f"{self.source}: the #ops card was not posted: {exc}")
            return False
        return True

    def observe(self, error: Optional[str]) -> None:
        if error is None:
            self.failures = 0
            if self.down and self._send(discord_post.ops_message(
                    JOB, f"{self.source} is polling again", ok=True)):
                self.down = False
            return
        self.failures += 1
        if self.failures >= DOWN_AFTER and not self.down:
            card = discord_post.ops_message(
                JOB, f"{self.source} failed {self.failures} polls in a row",
                ok=False, error=discord_post.redact(error))
            self.down = self._send(card)


def watch_from_log(store: NewsStore, source: str,
                   post: Callable[[dict], None]) -> FailureWatch:
    """A watch that starts from the run log, so a restart does not repeat a card."""
    return FailureWatch(source, post, failures=store.trailing_failures(source))


def run_source(store: NewsStore, source: Source, post: Callable[[dict], None],
               stop: Any, *, now: Callable[[], datetime] = utc_now,
               monotonic: Callable[[], float] = time.monotonic) -> None:
    """Poll `source` until `stop` is set, one poll start to the next start."""
    watch = watch_from_log(store, source.name, post)
    while not stop.is_set():
        began = monotonic()
        watch.observe(poll_once(store, source, now=now))
        stop.wait(max(0.0, source.interval_s - (monotonic() - began)))


def run_classifier(store: NewsStore, classifier: Any, stop: Any, *,
                   now: Callable[[], datetime] = utc_now,
                   idle_s: float = CLASSIFIER_IDLE_S) -> None:
    """Label every item that has no label, newest first, one label per transaction.

    This thread is the only writer of `news_label`, which is what makes label ids
    grow in commit order.
    """
    while not stop.is_set():
        pending = store.unlabelled(1)
        if not pending:
            stop.wait(idle_s)
            continue
        label_item(store, classifier, pending[0], now=now)


def run(store: NewsStore, sources: Sequence[Source], post: Callable[[dict], None], *,
        stop: Any, now: Callable[[], datetime] = utc_now,
        classifier: Optional[Any] = None) -> int:
    """Run every source, and the classifier, each in its own thread.

    Returns 0 after a stop, 1 if a worker died.
    """
    deaths: List[tuple] = []

    def guarded(name: str, target: Callable[[], None]) -> Callable[[], None]:
        def work() -> None:
            try:
                target()
            except BaseException as exc:
                deaths.append((name, exc, traceback.format_exc()))
                stop.set()
        return work

    jobs = [(s.name, lambda s=s: run_source(store, s, post, stop, now=now))
            for s in sources]
    if classifier is not None:
        jobs.append(("classifier",
                     lambda: run_classifier(store, classifier, stop, now=now)))
    threads = [threading.Thread(target=guarded(name, target), name=name, daemon=True)
               for name, target in jobs]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    for name, exc, trace in deaths:
        _warn(f"the {name} worker died: {type(exc).__name__}: {exc}\n{trace}")
    return 1 if deaths else 0


def _post_to_ops(payload: dict) -> None:
    discord_post.deliver("ops", [payload])


def check_health(*, now: Callable[[], datetime] = utc_now) -> int:
    """The container healthcheck: 0 when every source polled within 3 intervals.

    Reads `news.db` read-only and needs none of the keys the recorder starts
    with, so it answers the same way in the recorder's own container at any time.
    """
    store = NewsStore.from_env(readonly=True)
    intervals = {s.name: s.interval_s for s in all_sources()}
    try:
        health = store.poll_health(intervals, now())
    except sqlite3.Error as exc:
        _warn(f"cannot read {store.path}: {type(exc).__name__}: {exc}")
        return 1
    stale = {name: info for name, info in health.items() if info["stale"]}
    for name, info in stale.items():
        _warn(f"{name}: no successful poll in the last {3 * info['interval_s']:.0f} "
              f"seconds (last: {info['last_success']})")
    return 1 if stale else 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m news.recorder",
        description="Record news headlines into news.db until stopped.")
    parser.add_argument(
        "--health", action="store_true",
        help="exit 0 when every source polled within three intervals, else 1; "
             "for the container healthcheck")
    args = parser.parse_args(argv)
    if args.health:
        return check_health()
    sources = all_sources()
    try:
        discord_post.webhook_url("ops")
        for source in sources:
            source.check()
        classifier = GroqClassifier.from_env()
    except (discord_post.DiscordError, RuntimeError, ValueError) as exc:
        _warn(f"cannot start: {exc}")
        return 2
    store = NewsStore.from_env()
    store.init_schema()
    stop = threading.Event()
    for number in (signal.SIGTERM, signal.SIGINT):
        signal.signal(number, lambda *_: stop.set())
    names = ", ".join(s.name for s in sources)
    print(f"{JOB}: recording {names} into {store.path}, labelling with "
          f"{classifier.name} ({classifier.version})", flush=True)
    return run(store, sources, _post_to_ops, stop=stop, classifier=classifier)


if __name__ == "__main__":
    raise SystemExit(main())
