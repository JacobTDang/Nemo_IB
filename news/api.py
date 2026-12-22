"""news-api: a read-only HTTP view of `news.db`. `python -m news.api`.

Every answer from an endpoint carries `known_at`: Nemo's UTC clock when the query
ran. A caller's own `known_at` (the time it reads as of) is echoed as `as_of` and
can never be later than Nemo's clock, so a caller cannot read the future by
lying about the time.

A required source with a gap in the span answers 409 with the source and the
gap. The API never answers "no news" for a span the recorder was not watching.
Sources that are not required are reported with their coverage and never block.

`/health` answers 200 `ok` when every source polled inside three intervals. Sources
that are optional (GDELT) do not fail it: while only they are stale it answers 200
`degraded` with the `stale` list, and a stale source that is not optional is 503
`stale`. A store that cannot be read is 503 `unreadable`.

Every answer from an endpoint also carries `classifier`: `groq`, `openrouter` or
`off`, read from the same `NEWS_CLASSIFIER` setting the recorder reads. With the classifier off no label
is written, and a reader must not take an empty label feed for quiet news.
"""
from __future__ import annotations

import os
import re
import sqlite3
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, Mapping, Optional, Sequence, Tuple

import uvicorn
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.routing import Route

from news.classifier import classifier_mode, parse_mode
from news.sources import all_sources, optional_names
from news.store import IMPACTS, NewsStore, NoRecord, iso_utc, utc_now
from tools.mcp_http import MIN_TOKEN_LENGTH, BearerAuthMiddleware

TOKEN_ENV = "NEMO_NEWS_TOKEN"
HOST = "0.0.0.0"
PORT = 8080
DEFAULT_LIMIT = 500
MAX_LIMIT = 1000
HEALTH_INTERVALS = 3
_OPTIONS = ("min_impact", "markets", "classifier_version", "live_only")


class BadRequest(Exception):
    """A request the API will not run. The message says what to change."""


def resolve_token() -> str:
    token = (os.environ.get(TOKEN_ENV) or "").strip()
    _check_token(token)
    return token


def _check_token(token: Optional[str]) -> None:
    if not token:
        raise RuntimeError(
            f"{TOKEN_ENV} is not set. The API would accept any request that "
            f"reaches its port. Generate a token with: openssl rand -hex 32")
    if len(token) < MIN_TOKEN_LENGTH:
        raise RuntimeError(
            f"{TOKEN_ENV} is too short ({len(token)} characters, minimum "
            f"{MIN_TOKEN_LENGTH}). Generate one with: openssl rand -hex 32")


def _moment(raw: str, name: str) -> datetime:
    try:
        value = datetime.fromisoformat(raw)
    except ValueError:
        raise BadRequest(
            f"{name} must be an ISO 8601 time with a timezone, such as "
            f"2026-12-15T14:30:00Z; got {raw!r}") from None
    if value.tzinfo is None:
        raise BadRequest(
            f"{name} {raw!r} has no timezone. Every time here is UTC and a "
            f"zone is never guessed; add Z or an offset")
    return value.astimezone(timezone.utc)


def _parameters(request: Request, required: Sequence[str],
                optional: Sequence[str]) -> Dict[str, str]:
    """The query as a dict. An unknown, repeated or missing name is a 400.

    An unknown name is refused, not ignored: `min_impct=high` would otherwise
    run unfiltered and read as a quiet answer.
    """
    given: Dict[str, str] = {}
    for key, value in request.query_params.multi_items():
        if key not in (*required, *optional):
            raise BadRequest(
                f"{key} is not a parameter of {request.url.path}; it takes "
                f"{', '.join((*required, *optional))}")
        if key in given:
            raise BadRequest(f"{key} is given more than once")
        given[key] = value
    missing = [key for key in required if key not in given]
    if missing:
        raise BadRequest(f"{', '.join(missing)} is required")
    return given


def _names(raw: str, name: str) -> Tuple[str, ...]:
    names = tuple(part.strip() for part in raw.split(",") if part.strip())
    if not names:
        raise BadRequest(f"{name} names nothing; give a comma-separated list")
    return names


def _filters(given: Mapping[str, str]) -> Dict[str, Any]:
    filters: Dict[str, Any] = {}
    if "min_impact" in given:
        if given["min_impact"] not in IMPACTS:
            raise BadRequest(
                f"min_impact must be one of {', '.join(IMPACTS)}; "
                f"got {given['min_impact']!r}")
        filters["min_impact"] = given["min_impact"]
    if "markets" in given:
        filters["markets"] = list(_names(given["markets"], "markets"))
    if "classifier_version" in given:
        if not given["classifier_version"].strip():
            raise BadRequest("classifier_version is empty")
        filters["classifier_version"] = given["classifier_version"].strip()
    if "live_only" in given:
        flag = given["live_only"].lower()
        if flag not in ("true", "false", "1", "0"):
            raise BadRequest(f"live_only must be true or false; got {given['live_only']!r}")
        filters["live_only"] = flag in ("true", "1")
    return filters


def create_app(store: NewsStore, *, token: Optional[str],
               clock: Callable[[], datetime] = utc_now,
               sources: Optional[Mapping[str, float]] = None,
               classifier: Optional[str] = None) -> Starlette:
    """`classifier` is `groq`, `openrouter` or `off`; None reads `NEWS_CLASSIFIER`."""
    _check_token(token)
    mode = classifier_mode() if classifier is None else parse_mode(classifier)
    if not Path(store.path).exists():
        raise RuntimeError(
            f"{store.path} is not there. Is the news recorder running, and is "
            f"the volume mounted?")
    intervals: Dict[str, float] = dict(
        sources if sources is not None
        else {s.name: s.interval_s for s in all_sources()})
    optional = optional_names()

    def reply(body: Dict[str, Any], status: int, now: datetime) -> JSONResponse:
        return JSONResponse({"known_at": iso_utc(now), "classifier": mode, **body},
                            status_code=status)

    def refuse(exc: BadRequest, now: datetime) -> JSONResponse:
        return reply({"error": "bad_request", "detail": str(exc)}, 400, now)

    def required_sources(raw: str) -> Dict[str, float]:
        names = _names(raw, "require")
        unknown = [n for n in names if n not in intervals]
        if unknown:
            raise BadRequest(
                f"require names unknown sources {', '.join(unknown)}; the "
                f"sources are {', '.join(intervals)}")
        return {n: intervals[n] for n in names}

    def coverage_of_all(start: datetime, end: datetime,
                        known_at: datetime) -> Dict[str, Any]:
        return {name: {**store.coverage(name, start, end, interval_s=interval,
                                        known_at=known_at).as_dict(),
                       "interval_s": interval}
                for name, interval in intervals.items()}

    def no_record(exc: NoRecord, start: datetime, end: datetime,
                  known_at: datetime, now: datetime) -> JSONResponse:
        return reply({"error": "no_record", "detail": str(exc),
                      "uncovered": [c.as_dict() for c in exc.uncovered],
                      "coverage": coverage_of_all(start, end, known_at)}, 409, now)

    def news(request: Request) -> JSONResponse:
        now = clock()
        try:
            given = _parameters(request, ("from", "to", "known_at", "require"),
                                _OPTIONS)
            start = _moment(given["from"], "from")
            end = _moment(given["to"], "to")
            known = _moment(given["known_at"], "known_at")
            if known > now:
                raise BadRequest(
                    f"known_at {iso_utc(known)} is later than Nemo's clock "
                    f"{iso_utc(now)}. Read as of a time that has happened")
            if end < start:
                raise BadRequest(f"from {iso_utc(start)} is after to {iso_utc(end)}")
            require = required_sources(given["require"])
            filters = _filters(given)
        except BadRequest as exc:
            return refuse(exc, now)
        try:
            items = store.items(start, end, known, require=require, **filters)
        except NoRecord as exc:
            return no_record(exc, start, end, known, now)
        return reply({"as_of": iso_utc(known), "from": iso_utc(start),
                      "to": iso_utc(end), "items": items,
                      "coverage": coverage_of_all(start, end, known)}, 200, now)

    def labels(request: Request) -> JSONResponse:
        now = clock()
        try:
            given = _parameters(request, ("after", "since", "require"),
                                (*_OPTIONS, "limit"))
            if not re.fullmatch(r"[0-9]+", given["after"]):
                raise BadRequest(
                    f"after must be a label id (a whole number, 0 or more); "
                    f"got {given['after']!r}")
            since = _moment(given["since"], "since")
            if since > now:
                raise BadRequest(
                    f"since {iso_utc(since)} is later than Nemo's clock "
                    f"{iso_utc(now)}; give the known_at of your previous poll")
            limit = DEFAULT_LIMIT
            if "limit" in given:
                if not re.fullmatch(r"[0-9]+", given["limit"]) or not (
                        1 <= int(given["limit"]) <= MAX_LIMIT):
                    raise BadRequest(
                        f"limit must be a whole number from 1 to {MAX_LIMIT}; "
                        f"got {given['limit']!r}")
                limit = int(given["limit"])
            require = required_sources(given["require"])
            filters = _filters(given)
        except BadRequest as exc:
            return refuse(exc, now)
        try:
            found = store.labels_after(int(given["after"]), require, since=since,
                                       now=now, limit=limit, **filters)
        except NoRecord as exc:
            return no_record(exc, since, now, now, now)
        return reply({"labels": found.labels, "more": found.more,
                      "next_after": found.next_after,
                      **store.liveness(now),
                      "coverage": coverage_of_all(since, now, now)}, 200, now)

    def coverage(request: Request) -> JSONResponse:
        now = clock()
        try:
            given = _parameters(request, ("from", "to"), ())
            start = _moment(given["from"], "from")
            end = _moment(given["to"], "to")
            if end < start:
                raise BadRequest(f"from {iso_utc(start)} is after to {iso_utc(end)}")
        except BadRequest as exc:
            return refuse(exc, now)
        return reply({"coverage": coverage_of_all(start, end, now)}, 200, now)

    def health(request: Request) -> JSONResponse:
        now = clock()
        try:
            polled = store.poll_health(intervals, now, within=HEALTH_INTERVALS)
        except sqlite3.Error as exc:
            # The body goes to whoever asks and /health needs no token. The
            # cause, which can hold a path, goes to the log only.
            print(f"news-api: /health: the store is unreadable: "
                  f"{type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
            return reply({"status": "unreadable"}, 503, now)
        stale = [{"source": name, "interval_s": info["interval_s"],
                  "last_success": info["last_success"],
                  "optional": name in optional}
                 for name, info in polled.items() if info["stale"]]
        if any(not entry["optional"] for entry in stale):
            return reply({"status": "stale", "stale": stale}, 503, now)
        sources_seen = {n: i["last_success"] for n, i in polled.items()}
        if stale:
            return reply({"status": "degraded", "stale": stale,
                          "sources": sources_seen}, 200, now)
        return reply({"status": "ok", "sources": sources_seen}, 200, now)

    app = Starlette(routes=[
        Route("/news", news), Route("/news/labels", labels),
        Route("/news/coverage", coverage), Route("/health", health)])
    app.add_middleware(BearerAuthMiddleware, token=token, exempt_paths=("/health",))
    app.state.store = store
    app.state.clock = clock
    return app


def main() -> int:
    try:
        token = resolve_token()
        app = create_app(NewsStore.from_env(readonly=True), token=token)
    except RuntimeError as exc:
        print(f"news-api: cannot start: {exc}", file=sys.stderr, flush=True)
        return 2
    uvicorn.run(app, host=HOST, port=PORT, log_level="info")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
