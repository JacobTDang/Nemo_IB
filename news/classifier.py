"""Impact labels from Groq, for the news recorder.

A thin `httpx` client for Groq's chat completions endpoint with its own limiter
of 25 requests a minute. The image ships neither `agent/` nor the `openai` and
`ollama` packages its Groq template imports, so this does not reuse them. The
prompt is modelled on `agent/Materiality_Classifier.py`'s, written for two
futures markets.

An item is labelled from its headline alone. A reply that does not match the
schema is tried once more. After the second failure the item gets `impact =
"unlabelled"` and the error, never "low": a reader that filters on impact must
not read a classifier failure as quiet news.

That is for a failure about one item. A refused key (401, 403), a quota (429),
an outage (5xx), a timeout: none of these is about the headline, and each would
fail every item queued behind it. They raise `ProviderError`, no label is
written, and the item stays queued for the recorder to retry after a backoff.
Otherwise one bad key would fill the table with `unlabelled` rows that nothing
labels again.

Any other 4xx (400, 413, 422) is about the request, and Groq can answer 400
(`json_validate_failed`) for one headline alone. That is an item failure like a
reply that does not parse: tried once more, then `unlabelled`. Treated as an
outage it would be retried for ever and stop every label behind it.

A model that Groq has removed answers 404 to every headline, though, and read as
item failures that would fill the queue with `unlabelled` rows. So the client
counts the 4xx it has taken for item failures since its last HTTP 200. The fifth
raises `ProviderError`, with the status and Groq's reason, and so does each one
after it until Groq answers a request. Two items are written `unlabelled` before
that, never more.

The version of a label is a hash of the prompt and the model. Change either and
new labels carry a new version, and old labels stay as they were.

The classifier can be switched off, with `NEWS_CLASSIFIER=off`, and only that
way. The default is `groq`, and `groq` without a key refuses to start. A key
that is missing never turns the classifier off. The recorder and the news API
both read the setting, so a reader of the API can tell a record with no labels
from a quiet one.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import sys
import threading
import time
from collections import deque
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Callable, Deque, Dict, List, Optional

import httpx

from common.secret import Secret
from news.store import NewsStore, utc_now

URL = "https://api.groq.com/openai/v1/chat/completions"
# A 4xx in this set is about the service: the key, the quota. Any other 4xx is
# about the request and so about one item. A 3xx or a 5xx is the service.
SERVICE_REFUSALS = frozenset({401, 403, 429})
# That many such 4xx in a row, with no HTTP 200 between them, is an outage.
REJECTIONS_BEFORE_OUTAGE = 5
MODEL = "llama-3.1-8b-instant"
KEY_ENV = "GROQ_API_KEY"
MODE_ENV = "NEWS_CLASSIFIER"
MODES = ("groq", "off")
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
    """The service failed, not the item: a refused key, a quota, an outage."""


@dataclass(frozen=True)
class Classification:
    impact: str
    markets: List[str]


def parse_mode(raw: Optional[str]) -> str:
    """`groq` or `off`. Unset or empty is `groq`. Anything else is refused."""
    value = (raw or "").strip().lower() or MODES[0]
    if value not in MODES:
        raise RuntimeError(
            f"{MODE_ENV} is {raw!r}. It must be {MODES[0]!r} (the default: "
            f"label through Groq) or {MODES[1]!r} (record headlines, label none)")
    return value


def classifier_mode() -> str:
    """The classifier setting from the environment: `groq` or `off`."""
    return parse_mode(os.environ.get(MODE_ENV))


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


class GroqClassifier:
    def __init__(self, key: Secret, *, model: str = MODEL, prompt: str = PROMPT,
                 transport: Optional[httpx.BaseTransport] = None,
                 limiter: Optional[Any] = None, timeout: float = TIMEOUT_S):
        self._key = key
        self.model = model
        self._prompt = prompt
        self._transport = transport
        self._limiter = limiter if limiter is not None else RateLimiter()
        self._timeout = timeout
        self._rejections = 0
        self.name = f"groq:{model}"
        self.version = version_of(prompt, model)

    @classmethod
    def from_env(cls, **kwargs: Any) -> "GroqClassifier":
        key = Secret((os.environ.get(KEY_ENV) or "").strip())
        if not key:
            raise RuntimeError(
                f"{KEY_ENV} is not set. The classifier cannot label news "
                f"without it. Set {KEY_ENV} in the .env file, or run without "
                f"labels on purpose with {MODE_ENV}=off.")
        return cls(key, **kwargs)

    def classify(self, headline: str) -> Classification:
        """Label one headline.

        Raises `ProviderError` when the service fails, and `ClassifierError`
        when its reply does not match the schema or Groq rejects this request.
        The `REJECTIONS_BEFORE_OUTAGE`th rejection in a row is a `ProviderError`.
        """
        self._limiter.acquire()
        body = {"model": self.model, "temperature": 0, "max_tokens": MAX_TOKENS,
                "response_format": {"type": "json_object"},
                "messages": [{"role": "system", "content": self._prompt},
                             {"role": "user",
                              "content": f"HEADLINE: {headline}\n\nLabel this headline."}]}
        try:
            with httpx.Client(transport=self._transport,
                              timeout=self._timeout) as client:
                response = client.post(
                    URL, json=body,
                    headers={"Authorization": f"Bearer {self._key.reveal()}"})
        except httpx.HTTPError as exc:
            raise ProviderError(
                f"Groq request failed: {type(exc).__name__}") from None
        if response.status_code != 200:
            message = (f"Groq answered HTTP {response.status_code}"
                       + self._detail(response))
            status = response.status_code
            if 400 <= status < 500 and status not in SERVICE_REFUSALS:
                self._rejections += 1
                if self._rejections >= REJECTIONS_BEFORE_OUTAGE:
                    raise ProviderError(
                        f"{message} ({self._rejections} rejected requests in a row)")
                raise ClassifierError(message)
            raise ProviderError(message)
        self._rejections = 0
        try:
            payload = response.json()
        except ValueError:
            raise ProviderError("Groq's response is not JSON") from None
        try:
            content = payload["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError):
            raise ProviderError(
                "Groq's response has no message content") from None
        return _parse(content)

    def _detail(self, response: httpx.Response) -> str:
        try:
            message = response.json()["error"]["message"]
        except (ValueError, KeyError, TypeError):
            return ""
        if not isinstance(message, str):
            return ""
        return ": " + self._key.scrub(message)[:200]


def _warn(message: str) -> None:
    print(f"news-recorder: classifier: {message}", file=sys.stderr, flush=True)


def label_item(store: NewsStore, classifier: Any, item: Dict[str, Any], *,
               now: Callable[[], datetime] = utc_now) -> int:
    """Label `item` and write the label. Returns the label id.

    Two attempts. A reply that does not match the schema twice writes
    `unlabelled` with the errors. A `ProviderError` writes nothing and
    propagates at once: the service refused, and a second request would only
    refuse again. A store failure, or any error that is not a `ClassifierError`,
    propagates too.

    `now` is a clock. The store reads it once the write lock is held.
    """
    errors: List[str] = []
    for _ in range(ATTEMPTS):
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
    error = " | ".join(errors)
    _warn(f"item {item['id']} is unlabelled: {error}")
    return store.label(item["id"], impact="unlabelled", markets=[],
                       classifier=classifier.name,
                       classifier_version=classifier.version, error=error,
                       labelled_at=now)
