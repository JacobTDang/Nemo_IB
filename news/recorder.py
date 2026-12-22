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
from collections import deque
from datetime import datetime, timedelta
from typing import (Any, Callable, Deque, Dict, FrozenSet, List, Optional,
                    Sequence, Tuple)

from news.classifier import (ATTEMPTS, CLASSIFIERS, ProviderError, classifier_mode,
                             label_item, write_unlabelled)
from news.sources import (HttpStatusError, PartialFetch, Source, SourceError, all_sources,
                          optional_names)
from news.store import LIVE_WINDOW, NewsStore, _as_datetime, iso_utc, utc_now
from research import discord_post

JOB = "news-recorder"
DOWN_AFTER = 3
# A feed can answer one request with a 404 or a time-out and the next one well.
# Without a second request the source goes unobserved for two intervals, and only
# the grace in `NewsStore.coverage` (`GAP_GRACE_S`) keeps that from being a gap.
RETRY_WAIT_S = 5.0
# The server is there and says no. Asking again at once makes it worse.
REFUSALS = (401, 403, 429)
CLASSIFIER_IDLE_S = 5.0
# After a refusal from the classifier's service the wait doubles from 5 seconds
# to 5 minutes, and starts over at 5 seconds once a label is written.
BACKOFF_START_S = 5.0
BACKOFF_MAX_S = 300.0
# An item that failed this many times, while the service answered others in
# between, is the cause itself. It is written `unlabelled`.
GIVE_UP_AFTER = 4
# The classifier logs how many items wait for a label once in this many seconds.
QUEUE_LOG_S = 60.0


def _warn(message: str) -> None:
    print(f"{JOB}: {discord_post.redact(message)}", file=sys.stderr, flush=True)


def _since(store: NewsStore, source: Source, started: datetime) -> datetime:
    """Ask from the start of the last good poll, so nothing between polls is missed."""
    last = store.last_success(source.name)
    if last is not None:
        return _as_datetime(last["started_at"])
    return started - timedelta(seconds=source.interval_s)


def _fetch(source: Source, since: datetime, wait: Callable[[float], Any]) -> List[Any]:
    """Ask `source`, and once more after `RETRY_WAIT_S` if the request fails.

    Only a `retry` source is asked again, and never after a refusal or a
    `PartialFetch`, whose response was read. The first failure is printed. The
    second one propagates, and so does the first if `wait` returns true (a stop).
    """
    try:
        return source.fetch(since)
    except PartialFetch:
        raise
    except SourceError as exc:
        refused = isinstance(exc, HttpStatusError) and exc.status in REFUSALS
        if not source.retry or refused:
            raise
        _warn(f"{source.name}: {exc}; asking again in {RETRY_WAIT_S:g} s")
        if wait(RETRY_WAIT_S):
            raise
    return source.fetch(since)


def poll_once(store: NewsStore, source: Source, *,
              now: Callable[[], datetime] = utc_now,
              wait: Callable[[float], Any] = time.sleep) -> Optional[str]:
    """Poll `source` once, record what it returned, log the poll.

    Returns the error text of a failed poll, or None. A fetch that raises is a
    failed poll; the items a `PartialFetch` carries are still recorded. A poll
    whose second request works (`_fetch`) is a good poll. A store failure
    propagates.
    """
    started = now()
    since = _since(store, source, started)
    items: List[Any] = []
    error: Optional[str] = None
    try:
        items = _fetch(source, since, wait)
    except PartialFetch as exc:
        items, error = exc.items, f"{type(exc).__name__}: {exc}"
    except SourceError as exc:
        error = f"{type(exc).__name__}: {exc}"
    except Exception as exc:
        # Not a failure the adapter named: a bug, so its stack is kept.
        error = f"{type(exc).__name__}: {exc}"
        _warn(f"{source.name}: the fetch raised\n{traceback.format_exc()}")
    new = store.record(items, recorded_at=now) if items else []
    store.log_poll(source.name, started, now(), len(new), error)
    if error is not None:
        _warn(f"{source.name}: poll failed: {error}")
    return error


def _send_card(post: Callable[[dict], None], payload: dict, what: str) -> bool:
    """Post one card. A card that cannot be posted is printed, and False says so."""
    try:
        post(payload)
    except discord_post.DiscordError as exc:
        _warn(f"{what}: the #ops card was not posted: {exc}")
        return False
    return True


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
        return _send_card(self._post, payload, self.source)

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
        watch.observe(poll_once(store, source, now=now, wait=stop.wait))
        stop.wait(max(0.0, source.interval_s - (monotonic() - began)))


class ClassifierWatch:
    """One #ops card on the third refusal in a row, one when it works again.

    One or two refusals are a blip and post nothing. The recovery card goes out
    only if the red card did: a green card for an outage nobody was told about
    says nothing. A card that cannot be posted is retried at the next refusal,
    so a Discord outage delays a card and never drops it.
    """

    def __init__(self, post: Callable[[dict], None], *, after: int = DOWN_AFTER):
        self._post = post
        self._after = after
        self.failures = 0
        self.down = False

    def failed(self, error: str) -> None:
        self.failures += 1
        if self.failures < self._after or self.down:
            return
        self.down = _send_card(self._post, discord_post.ops_message(
            JOB, f"the classifier cannot label ({self.failures} refusals in a "
                 "row): no label is written and the items stay queued",
            ok=False, error=discord_post.redact(error)), "classifier")

    def stopped(self, why: str) -> bool:
        """Say that no label is written until the next day. False if the card
        could not be posted."""
        sent = _send_card(self._post, discord_post.ops_message(JOB, why, ok=False),
                          "classifier")
        self.down = self.down or sent
        return sent

    def recovered(self) -> None:
        self.failures = 0
        if self.down and _send_card(self._post, discord_post.ops_message(
                JOB, "the classifier is labelling again", ok=True), "classifier"):
            self.down = False


class LabelQueue:
    """The items still to label, in the order the classifier takes them.

    A label made more than ten minutes after its item was recorded is not live,
    and the API hides it from a reader unless it asks. So the order is by
    whether an item can still be live:

    - Items recorded inside the live window go first, newest first. Those of an
      `optional` source come after all the others: a reader can do without them.
      A Fed headline that lands behind a GDELT burst of hundreds is labelled
      next, and is live, instead of waiting out the burst and missing the window.
    - The backlog, items of any source older than the window, goes oldest first,
      when no item in the window waits. Its labels are not live, so it can wait.
    - An item whose request failed goes behind the others of its group.

    An item that keeps failing is ended, not asked for without end: see `failed`.

    A service with a daily quota has two limits for one UTC day. They count
    requests, second attempts too. `requests_per_day` is for all items and
    `backlog_per_day` is the backlog's share of it. An item of an optional source
    uses that share too, fresh or not, so a GDELT burst cannot spend what is kept
    for the fresh items of the other sources. An item is picked only when
    there is room for both of its attempts. What is left waits for the next day.
    The counts are read from the store, so a restart does not start them again.

    The items are held in memory, in id order, which is the order they were
    recorded in. Each is only its id, its source, its headline and the time it was
    recorded, never its body. They are read once, past the highest id already
    loaded, so an iteration reads only what is new. At the first iteration that is
    every item with no label. This is safe because the classifier thread is the
    only writer of `news_label`: an item it has not labelled is one nobody has.
    """

    def __init__(self, store: NewsStore, *, optional: FrozenSet[str],
                 window: timedelta = LIVE_WINDOW,
                 requests_per_day: Optional[int] = None,
                 backlog_per_day: Optional[int] = None, chunk: int = 500):
        self._store = store
        self._optional = optional
        self._window = window
        self._per_day = requests_per_day
        self._backlog_per_day = backlog_per_day
        self._chunk = chunk
        # The items by whether their source is optional.
        self._items: Dict[bool, Deque[Dict[str, Any]]] = {False: deque(), True: deque()}
        self._failed: Deque[Dict[str, Any]] = deque()
        self._loaded = 0
        # How many items the service has answered. For each item that failed:
        # its strikes, and that number at its last one.
        self._answered = 0
        self._strikes: Dict[int, Tuple[int, int]] = {}
        self._picked: Optional[Tuple[Dict[str, Any], bool]] = None

    def refill(self) -> None:
        """Load the items recorded since the last call."""
        while True:
            rows = self._store.unlabelled(self._chunk, after_id=self._loaded)
            if rows:
                for row in rows:
                    self._items[self._is_optional(row)].append(row)
                self._loaded = rows[-1]["id"]
            if len(rows) < self._chunk:
                return

    def depth(self) -> int:
        """How many items wait for a label, the one picked last included."""
        return sum(map(len, self._items.values())) + len(self._failed)

    def _is_optional(self, item: Dict[str, Any]) -> bool:
        return item["source"] in self._optional

    def _has_room(self, now: datetime, *, backlog: bool) -> bool:
        limit = self._backlog_per_day if backlog else self._per_day
        if limit is None:
            return True
        used = self._store.requests_on(iso_utc(now)[:10])[1 if backlog else 0]
        return used + ATTEMPTS <= limit

    def budget_is_spent(self, now: datetime) -> bool:
        """No request is left for any item on the UTC day of `now`."""
        return not self._has_room(now, backlog=False)

    def pick(self, now: datetime) -> Optional[Dict[str, Any]]:
        """The item to label next at `now`, or None. `done` takes it off.

        None with a `depth` above 0 means that the day's requests are used: all
        of them, or the share of the backlog and the optional sources.
        """
        if not self.depth() or self.budget_is_spent(now):
            return None
        cutoff = iso_utc(now - self._window)
        item = self._fresh(cutoff, optional=False)
        from_share = item is None
        if from_share:
            if not self._has_room(now, backlog=True):
                return None
            item = self._fresh(cutoff, optional=True) or self._oldest()
        self._picked = (item, from_share)
        return item

    def _fresh(self, cutoff: str, *, optional: bool) -> Optional[Dict[str, Any]]:
        """The next item recorded since `cutoff`, of the optional sources or of
        the others: the newest one, or else one that failed."""
        items = self._items[optional]
        newest = [items[-1]] if items else []
        failed = (i for i in self._failed if self._is_optional(i) == optional)
        return next((i for i in (*newest, *failed) if i["recorded_at"] >= cutoff), None)

    def _oldest(self) -> Dict[str, Any]:
        """The oldest item of any source, or else the one that failed first."""
        heads = [items[0] for items in self._items.values() if items]
        return min(heads, key=lambda i: i["id"]) if heads else self._failed[0]

    def log_request(self, now: datetime) -> None:
        """Count one request for the item picked last, when there is a limit."""
        if self._per_day is not None:
            self._store.log_request(now, backlog=self._picked[1])

    def _take(self, item: Dict[str, Any]) -> None:
        if self._picked is None or self._picked[0] is not item:
            raise ValueError("done() and failed() take the item that pick() "
                             "returned last")
        self._picked = None
        items = self._items[self._is_optional(item)]
        if items and items[-1] is item:
            items.pop()
        elif items and items[0] is item:
            items.popleft()
        else:
            self._failed.remove(item)

    def done(self, item: Dict[str, Any]) -> None:
        """`item`, the last one picked, was answered and has a label. Drop it."""
        self._take(item)
        self._strikes.pop(item["id"], None)
        self._answered += 1

    def failed(self, item: Dict[str, Any], *, suspect: bool) -> bool:
        """The request for `item`, the last one picked, failed. True when it is
        off the queue, and the caller must write why.

        That is at its `GIVE_UP_AFTER`th strike. A failure is a strike when one
        headline can cause it (`suspect`) and the service has answered another
        item since the last strike. In an outage nothing is answered, so no item
        gets a second strike, however long it is.
        """
        self._take(item)
        strikes, answered = self._strikes.get(item["id"], (0, -1))
        if suspect and self._answered > answered:
            strikes += 1
            self._strikes[item["id"]] = (strikes, self._answered)
        if strikes >= GIVE_UP_AFTER:
            del self._strikes[item["id"]]
            return True
        self._failed.append(item)
        return False


def run_classifier(store: NewsStore, classifier: Any, stop: Any,
                   post: Callable[[dict], None], *,
                   now: Callable[[], datetime] = utc_now,
                   monotonic: Callable[[], float] = time.monotonic,
                   idle_s: float = CLASSIFIER_IDLE_S) -> None:
    """Label every item that has no label, one label per transaction.

    `LabelQueue` sets the order: items still inside the live window first,
    newest first and the optional sources last, then the backlog oldest first.

    A `ProviderError` (a refused key, a quota, an outage) writes nothing. The
    item stays queued. The next request comes after a wait that doubles to five
    minutes, or after the wait the service asked for if that is longer, and
    never more than five minutes. After three refusals in a row `post` gets one
    card, and it gets one more when a label is written after that. An item that
    keeps failing while others are answered is written `unlabelled`.

    When the day's requests are used, the loop stops until 00:00 UTC. `post`
    gets one card, every item stays queued, and labels then go on.

    The log gets the number of items waiting for a label at the start and then
    once a minute, so a queue that grows is seen before it is a day behind. A
    wait that is longer than a minute holds the line back until it ends.

    This thread is the only writer of `news_label`, which is what makes label ids
    grow in commit order.
    """
    watch = ClassifierWatch(post)
    queue = LabelQueue(store, optional=optional_names(),
                       requests_per_day=classifier.requests_per_day,
                       backlog_per_day=classifier.backlog_per_day)
    last_logged: Optional[float] = None
    held_on = stopped_on = ""
    while not stop.is_set():
        queue.refill()
        tick = monotonic()
        if last_logged is None or tick - last_logged >= QUEUE_LOG_S:
            last_logged = tick
            _warn(f"classifier: queue depth {queue.depth()}")
        moment = now()
        item = queue.pick(moment)
        if item is None:
            today = iso_utc(moment)[:10]
            if queue.depth() and queue.budget_is_spent(moment):
                if stopped_on != today:
                    why = (f"the classifier has used its budget of "
                           f"{classifier.requests_per_day} requests for today: no "
                           f"label is written until 00:00 UTC, and "
                           f"{queue.depth()} items stay queued")
                    _warn(why)
                    if watch.stopped(why):
                        stopped_on = today
                stop.wait(QUEUE_LOG_S)
                continue
            if queue.depth() and held_on != today:
                held_on = today
                _warn(f"classifier: the backlog and the optional sources have had "
                      f"their requests for today; {queue.depth()} items are held "
                      f"until 00:00 UTC. Fresh items of the other sources are "
                      f"still labelled")
            stop.wait(idle_s)
            continue
        try:
            label_item(store, classifier, item, now=now,
                       before_request=lambda: queue.log_request(now()))
        except ProviderError as exc:
            watch.failed(str(exc))
            given_up = queue.failed(item, suspect=exc.suspect_item)
            if given_up:
                write_unlabelled(store, classifier, item,
                                 f"{exc} (failed {GIVE_UP_AFTER} times while other "
                                 f"items were answered)", now=now)
            backoff = BACKOFF_START_S * 2 ** min(watch.failures - 1, 16)
            delay = min(BACKOFF_MAX_S, max(backoff, exc.wait_s))
            _warn(f"classifier: {exc}; item {item['id']} "
                  f"{'is given up' if given_up else 'stays queued'}, "
                  f"next request in {delay:g} s")
            stop.wait(delay)
            continue
        watch.recovered()
        queue.done(item)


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
                     lambda: run_classifier(store, classifier, stop, post, now=now)))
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
    """The container healthcheck: 0 unless a required source is stale.

    A source is stale when it has no successful poll in the last 3 intervals.
    A stale optional source (GDELT) is printed as degraded and the exit is still
    0, so the container stays healthy and the Docker health result (the stderr
    of this check, shown by `docker inspect`) still says what is wrong.

    Reads `news.db` read-only and needs none of the keys the recorder starts
    with, so it answers the same way in the recorder's own container at any time.
    """
    store = NewsStore.from_env(readonly=True)
    intervals = {s.name: s.interval_s for s in all_sources()}
    optional = optional_names()
    try:
        health = store.poll_health(intervals, now())
    except sqlite3.Error as exc:
        _warn(f"cannot read {store.path}: {type(exc).__name__}: {exc}")
        return 1
    stale = {name: info for name, info in health.items() if info["stale"]}
    for name, info in stale.items():
        kind = "degraded: optional source " if name in optional else ""
        _warn(f"{kind}{name}: no successful poll in the last "
              f"{3 * info['interval_s']:.0f} seconds (last: {info['last_success']})")
    return 1 if any(name not in optional for name in stale) else 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m news.recorder",
        description="Record news headlines into news.db until stopped.")
    parser.add_argument(
        "--health", action="store_true",
        help="exit 0 when every required source polled within three intervals, "
             "else 1; a stale optional source is printed and still exits 0; "
             "for the container healthcheck")
    args = parser.parse_args(argv)
    if args.health:
        return check_health()
    sources = all_sources()
    try:
        discord_post.webhook_url("ops")
        for source in sources:
            source.check()
        mode = classifier_mode()
        classifier = CLASSIFIERS[mode].from_env() if mode != "off" else None
    except (discord_post.DiscordError, RuntimeError, ValueError) as exc:
        _warn(f"cannot start: {exc}")
        return 2
    store = NewsStore.from_env()
    store.init_schema()
    stop = threading.Event()
    for number in (signal.SIGTERM, signal.SIGINT):
        signal.signal(number, lambda *_: stop.set())
    names = ", ".join(s.name for s in sources)
    labelling = (f", labelling with {classifier.name} ({classifier.version})"
                 if classifier is not None else "")
    print(f"{JOB}: recording {names} into {store.path}{labelling}", flush=True)
    if classifier is None:
        _warn("classifier: off (NEWS_CLASSIFIER=off): headlines are recorded "
              "and no label is written")
    return run(store, sources, _post_to_ops, stop=stop, classifier=classifier)


if __name__ == "__main__":
    raise SystemExit(main())
