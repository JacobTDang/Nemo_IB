"""Impact labels from Groq or OpenRouter, for the news recorder.

A thin `httpx` client for a chat completions endpoint with its own limiter: 25
requests a minute for Groq, 12 for OpenRouter. The image ships neither `agent/`
nor the `openai` and `ollama` packages its Groq template imports, so this does
not reuse them. The prompt is modelled on `agent/Materiality_Classifier.py`'s,
written for two futures markets. Both services get the same prompt, and their
replies go through the same checks.

An item is labelled from its headline alone. A reply that does not match the
schema is tried once more. After the second failure the item gets `impact =
"unlabelled"` and the error, and leaves the queue. It is never "low": a reader
that filters on impact must not read a classifier failure as quiet news.

That is for a failure about one item. A refused key (401, 403), a quota (429)
and a connection that was never made are not about the headline, and each would
fail every item queued behind it. They raise `ProviderError`, no label is
written, and the item stays queued for the recorder to retry after a backoff.
Otherwise one bad key would fill the table with `unlabelled` rows that nothing
labels again.

A 5xx, a dropped connection, a read time-out or an answer with no message can
be an outage or the fault of one headline, and one failure does not tell which.
It raises `ProviderError` too, with `suspect_item` set. The recorder counts it as
a strike when the service has answered another item since the item's last strike,
and at the fourth strike (`GIVE_UP_AFTER`) it writes the item `unlabelled`.

Any other 4xx (400, 413, 422) is about the request, and Groq can answer 400
(`json_validate_failed`) for one headline alone. So is an OpenRouter 403 that
says a content filter declined the text, as the HTTP status or in the body of a
200. That is an item failure like a
reply that does not parse: tried once more, then `unlabelled`. Treated as an
outage it would be retried for ever and stop every label behind it.

A model that the service has removed answers 404 to every headline, though, and read as
item failures that would fill the queue with `unlabelled` rows. So the client
counts the 4xx it has taken for item failures since its last HTTP 200. The fifth
raises `ProviderError`, with the status and the reason, and so does each one
after it until the service answers a request. Two items are written `unlabelled` before
that, never more.

The version of a label is a hash of the prompt and the model. Change either and
new labels carry a new version, and old labels stay as they were.

**OpenRouter is for free models only.** `NEWS_OPENROUTER_MODEL` must end in
`:free`, or the recorder refuses to start. There is no default model, and no
request names a second one, so nothing can fall back to a paid model. Free
models share one quota for the account: 20 requests a minute and 1,000 a UTC day
(50 a day with less than 10 credits bought). `requests_per_day` keeps the
recorder under it, second attempts included, and `backlog_per_day` keeps old
items and those of an optional source from using it up, because a label on an old
item is not live and a fresh headline without a label is not seen.

The classifier can be switched off, with `NEWS_CLASSIFIER=off`, and only that
way. The default is `groq`. `groq` and `openrouter` refuse to start without
their own key, and one never stands in for the other. A key that is missing
never turns the classifier off. The recorder and the news API
both read the setting, so a reader of the API can tell a record with no labels
from a quiet one.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import sys
import threading
import time
from collections import deque
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Callable, Deque, Dict, FrozenSet, List, Optional, Tuple

import httpx

from common.secret import Secret
from news.store import NewsStore, utc_now

# A 4xx in this set is about the service: the key, the quota. Any other 4xx is
# about the request and so about one item. A 3xx or a 5xx is the service.
SERVICE_REFUSALS = frozenset({401, 403, 429})
# That many such 4xx in a row, with no HTTP 200 between them, is an outage.
REJECTIONS_BEFORE_OUTAGE = 5
# No connection was made, so the headline was never sent and is not the cause.
NEVER_SENT = (httpx.ConnectError, httpx.ConnectTimeout, httpx.ProxyError)
MODEL = "llama-3.1-8b-instant"
KEY_ENV = "GROQ_API_KEY"
MODE_ENV = "NEWS_CLASSIFIER"
MODES = ("groq", "openrouter", "off")
OPENROUTER_KEY_ENV = "OPENROUTER_API_KEY"
OPENROUTER_MODEL_ENV = "NEWS_OPENROUTER_MODEL"
# `vendor/model` with an optional `:variant`, and never a part that starts like
# an API key. Only a value of this form is shown in an error.
_PART = r"(?!g?sk[-_])[a-z0-9][a-z0-9._-]*"
_MODEL_ID = re.compile(rf"{_PART}/{_PART}(:[a-z0-9-]+)?")
RPM = 25
TIMEOUT_S = 30.0
ATTEMPTS = 2
MAX_TOKENS = 120
IMPACTS = ("high", "medium", "low")
_TICKER = re.compile(r"[A-Z][A-Z0-9.\-]{0,9}")

PROMPT = """You label one financial news headline for two futures markets: MNQ (Micro E-mini Nasdaq-100) and MGC (Micro Gold). A trader uses your label to decide whether to look at the headline now.

IMPACT is how far the headline can move MNQ or MGC within the next hour.
- high: a surprise that moves the market at once. A Federal Reserve or Treasury decision, or a change in its stance. CPI, jobs or GDP figures far from the forecast. New or changed tariffs on a major trading partner. A war, sanctions or a bank failure. An earnings surprise from Apple, Microsoft, Nvidia, Amazon, Alphabet, Meta or Tesla. A trading halt.
- medium: a real catalyst with a smaller or slower effect. A Fed speaker who repeats known policy. An analyst move on a large company. A rule for a whole sector. An earnings result from a mid-size company. A large move in oil or the dollar.
- low: everything else. Routine coverage, opinion, product reviews, "stock up X% today" with no cause, news that the Nasdaq-100 and gold do not feel, scheduled items with no surprise.
When you are unsure between two levels, pick the higher one.

MARKETS are the instruments the headline can move.
- Add "MNQ" when it can move US large-cap technology stocks or the whole US stock market.
- Add "MGC" when it can move gold: interest rates and the dollar, inflation, central bank gold buying, a flight to safety, a war.
- Add the ticker of every US-listed company that the headline names. Do not invent a ticker that the headline does not name.
- Use an empty list when it moves none of them.

OUTPUT: ONLY a JSON object, with no text outside it and exactly these keys:
{"impact": "high", "markets": ["MNQ", "MGC", "AAPL"]}
The value of "impact" is one of "high", "medium", "low"."""


class ClassifierError(RuntimeError):
    """One classification failed, because of its reply. The message holds no credential."""


class ProviderError(ClassifierError):
    """The service failed, not the item: a refused key, a quota, an outage.

    `wait_s` is how long the service asked us to wait, 0 when it did not say.
    `suspect_item` is True for a failure that one headline can also cause, such
    as a 502, a dropped connection or a time-out. A key or a quota is never one.
    One failure does not tell the two apart, so the recorder's queue counts them.
    """

    def __init__(self, message: str, *, wait_s: float = 0.0,
                 suspect_item: bool = False):
        super().__init__(message)
        self.wait_s = wait_s
        self.suspect_item = suspect_item


@dataclass(frozen=True)
class Classification:
    impact: str
    markets: List[str]


def parse_mode(raw: Optional[str]) -> str:
    """`groq`, `openrouter` or `off`. Unset or empty is `groq`. Anything else is refused."""
    value = (raw or "").strip().lower() or "groq"
    if value not in MODES:
        raise RuntimeError(
            f"{MODE_ENV} is {raw!r}. It must be 'groq' (the default: label "
            f"through Groq), 'openrouter' (label through a free OpenRouter "
            f"model) or 'off' (record headlines, label none)")
    return value


def classifier_mode() -> str:
    """The classifier setting from the environment, one of `MODES`."""
    return parse_mode(os.environ.get(MODE_ENV))


def check_free_model(model: str) -> str:
    """`model` when it is the id of one free OpenRouter model. Else refused.

    An `openrouter/` id is a router, an `@preset/` id holds its own settings and
    a `~` id is an alias of a vendor's newest model: none of them is one model.
    The value is shown only when it has the form of a model id, because a key
    pasted on the wrong line of `.env` must not reach the log.
    """
    is_id = _MODEL_ID.fullmatch(model) is not None
    if not is_id or not model.endswith(":free") or model.startswith("openrouter/"):
        shown = repr(model) if is_id else "not a model id (the value is not shown)"
        raise RuntimeError(
            f"{OPENROUTER_MODEL_ENV} is {shown}. It must be the id of one free "
            f"OpenRouter model, 'vendor/model:free'. Only free models are "
            f"allowed, and a router, a preset or an alias is not one model.")
    return model


def version_of(prompt: str, model: str) -> str:
    """A short hash of what the labels depend on: the prompt and the model."""
    return hashlib.sha256(f"{model}\n{prompt}".encode("utf-8")).hexdigest()[:12]


class RateLimiter:
    """At most `max_calls` in any `window` seconds. `acquire` waits until it fits."""

    def __init__(self, max_calls: int = RPM, window: float = 60.0, *,
                 clock: Callable[[], float] = time.monotonic,
                 sleep: Callable[[float], None] = time.sleep):
        self._max, self._window = max_calls, window
        self._clock, self._sleep = clock, sleep
        self._calls: Deque[float] = deque()
        self._lock = threading.Lock()

    def acquire(self) -> None:
        with self._lock:
            while True:
                now = self._clock()
                while self._calls and now - self._calls[0] >= self._window:
                    self._calls.popleft()
                if len(self._calls) < self._max:
                    self._calls.append(now)
                    return
                self._sleep(self._window - (now - self._calls[0]))


def _parse(content: Any) -> Classification:
    if not isinstance(content, str) or not content.strip():
        raise ClassifierError("the model's message is empty")
    try:
        out = json.loads(content)
    except ValueError:
        raise ClassifierError(
            f"the model's output is not JSON: {content[:80]!r}") from None
    if not isinstance(out, dict):
        raise ClassifierError(
            f"the model's output is {type(out).__name__}, not an object")
    impact = out.get("impact")
    if not isinstance(impact, str) or impact.strip().lower() not in IMPACTS:
        raise ClassifierError(
            f"impact {impact!r} is not one of {', '.join(IMPACTS)}")
    raw = out.get("markets")
    if not isinstance(raw, list):
        raise ClassifierError(f"markets {raw!r} is not a list")
    markets: List[str] = []
    for entry in raw:
        symbol = entry.strip().upper() if isinstance(entry, str) else None
        if symbol is None or not _TICKER.fullmatch(symbol):
            raise ClassifierError(f"market {entry!r} is not a ticker symbol")
        if symbol not in markets:
            markets.append(symbol)
    return Classification(impact.strip().lower(), markets)


def _asked_wait(headers: httpx.Headers) -> float:
    """The seconds a refusal asks us to wait, or 0.

    `Retry-After` is in seconds. `X-RateLimit-Reset`, which OpenRouter sends for
    its own free-model limits, is a time in milliseconds since the epoch. A
    value that is not a number, or is in the past, is no wait: the backoff of
    the recorder is the least it waits anyway.
    """
    def number(name: str) -> Optional[float]:
        try:
            value = float(headers[name])
        except (KeyError, ValueError):
            return None
        return value if math.isfinite(value) else None

    wait = number("retry-after")
    if wait is None:
        reset = number("x-ratelimit-reset")
        wait = reset / 1000 - time.time() if reset is not None else 0.0
    return max(0.0, wait)


def _required_key(key: Secret, name: str) -> Secret:
    if not key:
        raise RuntimeError(
            f"{name} is not set. The classifier cannot label news "
            f"without it. Set {name} in the .env file, or run without "
            f"labels on purpose with {MODE_ENV}=off.")
    return key


class ChatClassifier:
    """One model behind one chat completions endpoint. A subclass names both."""

    mode: str
    service: str
    url: str
    rpm: int
    refusals: FrozenSet[int] = SERVICE_REFUSALS
    # The most requests in one UTC day, second attempts included, and how many
    # of them may be for items past the live window or of an optional source.
    # None is no limit. The recorder's queue keeps to them.
    requests_per_day: Optional[int] = None
    backlog_per_day: Optional[int] = None
    # What the request body holds besides the model and the messages.
    options: Dict[str, Any] = {}

    def __init__(self, key: Secret, *, model: str, prompt: str = PROMPT,
                 transport: Optional[httpx.BaseTransport] = None,
                 limiter: Optional[Any] = None, timeout: float = TIMEOUT_S,
                 clock: Callable[[], float] = time.monotonic):
        self._key = key
        self._clock = clock
        self.model = model
        self._prompt = prompt
        self._transport = transport
        self._limiter = limiter if limiter is not None else RateLimiter(self.rpm)
        self._timeout = timeout
        self._rejections = 0
        self.name = f"{self.mode}:{model}"
        self.version = version_of(prompt, model)

    def classify(self, headline: str) -> Classification:
        """Label one headline.

        Raises `ProviderError` when the service fails, and `ClassifierError`
        when its reply does not match the schema or it rejects this request.
        The `REJECTIONS_BEFORE_OUTAGE`th rejection in a row is a `ProviderError`.
        """
        self._limiter.acquire()
        body = {"model": self.model, "temperature": 0, "max_tokens": MAX_TOKENS,
                "response_format": {"type": "json_object"}, **self.options,
                "messages": [{"role": "system", "content": self._prompt},
                             {"role": "user",
                              "content": f"HEADLINE: {headline}\n\nLabel this headline."}]}
        response, answer = self._post(body)
        if response.status_code != 200:
            raise self._failure(f"answered HTTP {response.status_code}",
                                response.status_code, self._error_of(answer),
                                wait_s=_asked_wait(response.headers))
        try:
            payload = json.loads(answer)
        except ValueError:
            raise ProviderError(f"{self.service}'s response is not JSON",
                                suspect_item=True) from None
        try:
            choice = payload["choices"][0]
        except (KeyError, IndexError, TypeError):
            choice = None
        in_choice = choice if isinstance(choice, dict) else {}
        error = self._error_of(answer) or in_choice.get("error")
        if error or in_choice.get("finish_reason") == "error":
            # OpenRouter sends the 200 before the model's host has answered, so
            # what the host says after that is in the body, its status too.
            code = error.get("code") if isinstance(error, dict) else None
            raise self._failure("answered HTTP 200 with an error",
                                code if isinstance(code, int) else None, error)
        try:
            content = choice["message"]["content"]
        except (KeyError, TypeError):
            raise ProviderError(f"{self.service}'s response has no message content",
                                suspect_item=True) from None
        self._rejections = 0
        return _parse(content)

    def _failure(self, what: str, status: Optional[int], error: Any, *,
                 wait_s: float = 0.0) -> ClassifierError:
        """The error to raise for a request that failed with `status`, which is
        None when an error in the body has no code."""
        message = f"{self.service} {what}" + self._detail(error)
        if self._is_about_the_item(status, error):
            self._rejections += 1
            if self._rejections >= REJECTIONS_BEFORE_OUTAGE:
                return ProviderError(
                    f"{message} ({self._rejections} rejected requests in a row)")
            return ClassifierError(message)
        return ProviderError(
            message, wait_s=wait_s,
            suspect_item=status is None or status == 408 or status >= 500)

    def _post(self, body: Dict[str, Any]) -> Tuple[httpx.Response, bytes]:
        """Send one request and read the whole answer inside the time-out.

        httpx starts its time-out again at every chunk, and OpenRouter keeps a
        slow request open with blanks, so the total is checked here.
        """
        deadline = self._clock() + self._timeout
        chunks: List[bytes] = []
        try:
            with httpx.Client(transport=self._transport,
                              timeout=self._timeout) as client:
                with client.stream(
                        "POST", self.url, json=body,
                        headers={"Authorization": f"Bearer {self._key.reveal()}"}
                        ) as response:
                    for chunk in response.iter_bytes():
                        chunks.append(chunk)
                        if self._clock() > deadline:
                            raise ProviderError(
                                f"{self.service} did not finish its answer in "
                                f"{self._timeout:g} s", suspect_item=True)
        except httpx.HTTPError as exc:
            raise ProviderError(
                f"{self.service} request failed: {type(exc).__name__}",
                suspect_item=not isinstance(exc, NEVER_SENT)) from None
        return response, b"".join(chunks)

    def _is_about_the_item(self, status: Optional[int], error: Any) -> bool:
        return (status is not None and 400 <= status < 500
                and status not in self.refusals)

    @staticmethod
    def _error_of(answer: bytes) -> Any:
        try:
            return json.loads(answer)["error"]
        except (ValueError, KeyError, TypeError):
            return None

    def _detail(self, error: Any) -> str:
        message = error.get("message") if isinstance(error, dict) else None
        if not isinstance(message, str):
            return ""
        return ": " + self._key.scrub(message)[:200]


class GroqClassifier(ChatClassifier):
    mode = "groq"
    service = "Groq"
    url = "https://api.groq.com/openai/v1/chat/completions"
    rpm = RPM

    def __init__(self, key: Secret, *, model: str = MODEL, **kwargs: Any):
        super().__init__(key, model=model, **kwargs)

    @classmethod
    def from_env(cls, **kwargs: Any) -> "GroqClassifier":
        key = Secret((os.environ.get(KEY_ENV) or "").strip())
        return cls(_required_key(key, KEY_ENV), **kwargs)


class OpenRouterClassifier(ChatClassifier):
    """One free OpenRouter model, and no other.

    `reasoning` is off because `MAX_TOKENS` holds a label and nothing more. A
    model that cannot switch it off answers 400 to every request, and the fifth
    of those is an outage with that reason in its error.
    """

    mode = "openrouter"
    service = "OpenRouter"
    url = "https://openrouter.ai/api/v1/chat/completions"
    # The limit is 20 a minute for the account, whichever key or program asks. 8
    # stay free for the trading agent, which asks when news breaks, as this does.
    rpm = 12
    # 402 is no credit and 408 is a time-out: neither is about the headline.
    refusals = SERVICE_REFUSALS | {402, 408}
    # The account has 1,000 a day. 150 stay free: 100 for the trading agent and
    # 50 for anything else. Of the 850, the backlog and the optional sources get
    # 300. The other 550 are for the 300 to 420 new items that the other sources
    # bring on a weekday, and second attempts.
    requests_per_day = 850
    backlog_per_day = 300
    options = {"reasoning": {"enabled": False}}

    def __init__(self, key: Secret, *, model: str, **kwargs: Any):
        super().__init__(key, model=check_free_model(model), **kwargs)

    @classmethod
    def from_env(cls, **kwargs: Any) -> "OpenRouterClassifier":
        key = _required_key(
            Secret((os.environ.get(OPENROUTER_KEY_ENV) or "").strip()),
            OPENROUTER_KEY_ENV)
        model = (os.environ.get(OPENROUTER_MODEL_ENV) or "").strip()
        if not model:
            raise RuntimeError(
                f"{OPENROUTER_MODEL_ENV} is not set. {MODE_ENV}=openrouter needs "
                f"the id of a free model, 'vendor/model:free'. There is no default.")
        return cls(key, model=model, **kwargs)

    def _is_about_the_item(self, status: Optional[int], error: Any) -> bool:
        """A 403 is a spent budget, or a content filter that declined the text.
        OpenRouter tells them apart in the metadata, and only the second is
        about the headline. An error in a 200 can come without a code."""
        if status in (403, None):
            about = self._metadata(error)
            return (about.get("error_type") in ("content_policy_violation", "refusal")
                    or "reasons" in about or "patterns" in about)
        return super()._is_about_the_item(status, error)

    @staticmethod
    def _metadata(error: Any) -> Dict[str, Any]:
        found = error.get("metadata") if isinstance(error, dict) else None
        return found if isinstance(found, dict) else {}

    def _detail(self, error: Any) -> str:
        """The message, and what the model's host said: the message alone is
        often only "Provider returned error"."""
        raw = self._metadata(error).get("raw")
        said = f" ({' '.join(self._key.scrub(raw).split())[:200]})" if isinstance(raw, str) else ""
        return super()._detail(error) + said


CLASSIFIERS = {c.mode: c for c in (GroqClassifier, OpenRouterClassifier)}


def _warn(message: str) -> None:
    print(f"news-recorder: classifier: {message}", file=sys.stderr, flush=True)


def label_item(store: NewsStore, classifier: Any, item: Dict[str, Any], *,
               now: Callable[[], datetime] = utc_now,
               before_request: Callable[[], None] = lambda: None) -> int:
    """Label `item` and write the label. Returns the label id.

    Two attempts. A reply that does not match the schema twice writes
    `unlabelled` with the errors. A `ProviderError` writes nothing and
    propagates at once: the service refused, and a second request would only
    refuse again. A store failure, or any error that is not a `ClassifierError`,
    propagates too.

    `now` is a clock. The store reads it once the write lock is held.
    `before_request` is called before each attempt.
    """
    errors: List[str] = []
    for _ in range(ATTEMPTS):
        before_request()
        try:
            result = classifier.classify(item["headline"])
        except ProviderError:
            raise
        except ClassifierError as exc:
            errors.append(str(exc))
            continue
        return store.label(item["id"], impact=result.impact,
                           markets=result.markets, classifier=classifier.name,
                           classifier_version=classifier.version,
                           labelled_at=now)
    return write_unlabelled(store, classifier, item, " | ".join(errors), now=now)


def write_unlabelled(store: NewsStore, classifier: Any, item: Dict[str, Any],
                     error: str, *, now: Callable[[], datetime] = utc_now) -> int:
    """End `item` with the reason it has no label. Returns the label id."""
    _warn(f"item {item['id']} is unlabelled: {error}")
    return store.label(item["id"], impact="unlabelled", markets=[],
                       classifier=classifier.name,
                       classifier_version=classifier.version, error=error,
                       labelled_at=now)
