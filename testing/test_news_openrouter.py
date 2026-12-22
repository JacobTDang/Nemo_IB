"""The OpenRouter impact classifier: free models only, the same labels as Groq.

No network: every request goes to a stub transport. The error bodies have the
shape of OpenRouter's documented ones.
"""
from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone

import httpx
import pytest

from news import classifier as clf
from news.store import NewsStore, RawItem

T0 = datetime(2026, 12, 21, 14, 0, tzinfo=timezone.utc)
KEY = "sk-or-v1-test-key-do-not-print-1234567890"
MODEL = "vendor/model-1:free"
GOOD = {"choices": [{"finish_reason": "stop", "message": {
    "role": "assistant", "content": '{"impact": "high", "markets": ["MNQ", "MGC"]}'}}]}


class OpenLimiter:
    def acquire(self):
        pass


def make(*answers, model=MODEL, **kwargs):
    """A classifier over a stub transport, and the requests it made. Each answer
    is `(status, body)` or `(status, body, headers)`; the last one repeats."""
    queue, requests = list(answers), []

    def handler(request):
        requests.append(request)
        status, body, *headers = queue.pop(0) if len(queue) > 1 else queue[0]
        return httpx.Response(status, json=body, headers=headers[0] if headers else {})

    kwargs.setdefault("limiter", OpenLimiter())
    return clf.OpenRouterClassifier(clf.Secret(KEY), model=model,
                                    transport=httpx.MockTransport(handler), **kwargs), requests


def refusal(code, message="Provider returned error", **metadata):
    return code, {"error": {"code": code, "message": message, "metadata": metadata}}


@pytest.fixture
def store(tmp_path):
    news = NewsStore(tmp_path / "news.db")
    news.init_schema()
    news.record([RawItem(source="finnhub_general", source_id="1",
                         headline="Fed holds rates", url="u")], recorded_at=T0)
    return news


@pytest.fixture
def env(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", KEY)
    monkeypatch.setenv("NEWS_OPENROUTER_MODEL", MODEL)


# ------------------------------------------------------------- free models only

@pytest.mark.parametrize("model", [
    "vendor/model-1", "openai/gpt-4o", "vendor/model-1:nitro", "vendor/model:free:online",
    "openrouter/free", "openrouter/auto", "openrouter/auto:free", "@preset/x:free",
    ":free", "vendor/:free", "model:free",
    "vendor/model-1:free # the tested one", "vendor/a:free,vendor/b"])
def test_a_model_that_is_not_a_free_one_is_refused_naming_the_setting(model):
    with pytest.raises(RuntimeError) as raised:
        make((200, GOOD), model=model)
    message = str(raised.value)
    assert "NEWS_OPENROUTER_MODEL" in message and ":free" in message


def test_the_refusal_shows_a_model_id_and_nothing_that_could_be_a_secret():
    """A key pasted on the wrong line of `.env` must not reach the log."""
    with pytest.raises(RuntimeError, match="'openai/gpt-4o'"):
        make((200, GOOD), model="openai/gpt-4o")
    for pasted in (KEY, f"{KEY}:free", f"vendor/{KEY}", f"{KEY}/x", f"OPENROUTER_API_KEY={KEY}",
                   "https://discord.com/api/webhooks/1/secret-part", "0123456789abcdef" * 4):
        with pytest.raises(RuntimeError, match="NEWS_OPENROUTER_MODEL") as raised:
            make((200, GOOD), model=pasted)
        assert pasted not in str(raised.value) and KEY not in str(raised.value)


def test_an_alias_of_the_newest_model_is_refused():
    """`~vendor/model-latest:free` can become another model without a change of
    the id, and then the label rows would name a model that did not write them."""
    with pytest.raises(RuntimeError, match="NEWS_OPENROUTER_MODEL"):
        make((200, GOOD), model="~vendor/model-latest:free")


def test_from_env_refuses_a_paid_model(env, monkeypatch):
    monkeypatch.setenv("NEWS_OPENROUTER_MODEL", "openai/gpt-4o")
    with pytest.raises(RuntimeError, match=":free"):
        clf.OpenRouterClassifier.from_env()


@pytest.mark.parametrize("value", [None, "", "   "])
def test_there_is_no_default_model(env, monkeypatch, value):
    if value is None:
        monkeypatch.delenv("NEWS_OPENROUTER_MODEL")
    else:
        monkeypatch.setenv("NEWS_OPENROUTER_MODEL", value)
    with pytest.raises(RuntimeError, match="NEWS_OPENROUTER_MODEL is not set"):
        clf.OpenRouterClassifier.from_env()


@pytest.mark.parametrize("value", [None, "", "   "])
def test_a_missing_key_raises_naming_it_and_the_explicit_way_to_run_without(
        env, monkeypatch, value):
    if value is None:
        monkeypatch.delenv("OPENROUTER_API_KEY")
    else:
        monkeypatch.setenv("OPENROUTER_API_KEY", value)
    with pytest.raises(RuntimeError, match="OPENROUTER_API_KEY") as raised:
        clf.OpenRouterClassifier.from_env()
    assert "NEWS_CLASSIFIER=off" in str(raised.value)


def test_from_env_takes_the_key_and_the_model_and_shows_no_key(env):
    c = clf.OpenRouterClassifier.from_env()
    assert c.model == MODEL
    assert KEY not in repr(c) and KEY not in str(vars(c))


# ----------------------------------------------------------------- the request

def test_the_request_is_one_completion_of_one_model_with_the_headline_only():
    c, requests = make((200, GOOD))
    assert c.classify("Tariffs on chips rise") == clf.Classification("high", ["MNQ", "MGC"])
    [request] = requests
    assert str(request.url) == "https://openrouter.ai/api/v1/chat/completions"
    assert request.headers["authorization"] == f"Bearer {KEY}"
    body = json.loads(request.content)
    assert set(body) == {"model", "temperature", "max_tokens", "response_format",
                         "reasoning", "messages"}, "and nothing else about us"
    assert body["model"] == MODEL
    assert "models" not in body, "a fallback list can end in a paid model"
    assert body["temperature"] == 0 and body["response_format"] == {"type": "json_object"}
    assert body["reasoning"] == {"enabled": False}, "120 tokens hold a label, not a train of thought"
    system, user = body["messages"]
    assert system["content"] == clf.PROMPT
    assert user["content"] == "HEADLINE: Tariffs on chips rise\n\nLabel this headline."


def test_the_label_row_names_openrouter_the_model_and_the_version(store):
    c, _ = make((200, GOOD))
    clf.label_item(store, c, store.unlabelled()[0], now=lambda: T0 + timedelta(minutes=1))
    [row] = store.items(T0, T0, T0 + timedelta(hours=1), require={})
    assert row["label"]["classifier"] == f"openrouter:{MODEL}"
    assert row["label"]["classifier_version"] == clf.version_of(clf.PROMPT, MODEL)
    assert row["label"]["impact"] == "high" and row["label"]["live"] is True


def test_the_limiter_leaves_room_under_the_twenty_a_minute_of_free_models():
    """The limit is one for the account. The trading agent asks at the moment news
    breaks, when the classifier is busiest, and a 429 for it is a missed trade."""
    c, _ = make((200, GOOD), limiter=None)
    assert c._limiter._max == clf.OpenRouterClassifier.rpm == 12


def test_a_second_attempt_waits_for_the_limiter_too(store):
    """A bad reply is tried once more at once. Not paced, those requests go over
    12 a minute, into the 8 that are kept for the trading agent."""
    events = []

    class Limiter:
        def acquire(self):
            events.append("acquire")

    def handler(request):
        events.append("request")
        return httpx.Response(200, json={"choices": [{"message": {"content": "no"}}]})

    c = clf.OpenRouterClassifier(clf.Secret(KEY), model=MODEL, limiter=Limiter(),
                                 transport=httpx.MockTransport(handler))
    clf.label_item(store, c, store.unlabelled()[0], now=lambda: T0)
    assert events == ["acquire", "request"] * 2


# ------------------------------------------------- the service or the headline

@pytest.mark.parametrize("answer", [
    refusal(401, "No auth credentials found"), refusal(402, "Insufficient credits"),
    refusal(403, "Budget limit exceeded", limit_source="openrouter_key_limit"),
    refusal(408, "timed out"), refusal(429, "Rate limit exceeded: free-models-per-day"),
    refusal(502), refusal(503),
], ids=lambda a: str(a[0]))
def test_a_refusal_of_the_service_writes_no_label_and_leaves_the_item_queued(store, answer):
    c, requests = make(answer)
    with pytest.raises(clf.ProviderError, match=str(answer[0])) as raised:
        clf.label_item(store, c, store.unlabelled()[0], now=lambda: T0)
    assert "OpenRouter" in str(raised.value)
    assert len(requests) == 1, "no second attempt against a service that refused"
    assert len(store.unlabelled()) == 1


@pytest.mark.parametrize("body", [
    {"error": {"code": 429, "message": "Rate limit exceeded"}},
    {"choices": [{"finish_reason": "error", "message": {"content": ""},
                  "error": {"code": 502, "message": "provider died"}}]},
    {"choices": [{"finish_reason": "error", "message": {"content": '{"impact": "lo'}}]},
], ids=["top-level", "in the choice", "finish reason only"])
def test_an_error_inside_an_http_200_is_the_service_and_not_the_headline(store, body):
    c, _ = make((200, body))
    with pytest.raises(clf.ProviderError, match="OpenRouter"):
        clf.label_item(store, c, store.unlabelled()[0], now=lambda: T0)
    assert len(store.unlabelled()) == 1, "no `unlabelled` row for an outage"


@pytest.mark.parametrize("metadata", [
    {"error_type": "content_policy_violation"}, {"error_type": "refusal"},
    {"reasons": ["violence"], "flagged_input": "x"}, {"patterns": ["ignore all"]}])
def test_a_403_about_the_headline_does_not_block_the_queue(store, metadata):
    """A content filter answers 403 to one headline. Read as an outage it would
    be retried for ever, with everything else held behind it."""
    c, requests = make(refusal(403, "flagged", **metadata))
    clf.label_item(store, c, store.unlabelled()[0], now=lambda: T0)
    assert len(requests) == 2 and store.unlabelled() == []


FILTERED = {"code": 403, "message": "flagged",
            "metadata": {"error_type": "content_policy_violation"}}


@pytest.mark.parametrize("body", [
    {"error": FILTERED},
    {"error": {**FILTERED, "metadata": {"error_type": "refusal"}}},
    {"error": {"message": "flagged", "metadata": {"error_type": "refusal"}}},
    {"choices": [{"finish_reason": "error", "message": {"content": ""}, "error": FILTERED}]},
    {"choices": [{"finish_reason": "error", "error": FILTERED}]},
], ids=["top-level", "refusal", "no code", "in the choice", "in a choice with no message"])
def test_a_content_filter_inside_an_http_200_is_about_the_headline_too(store, body):
    """Once a host has taken the request the 200 is out, and its refusal comes in
    the body. Read as an outage the headline was asked for again without end."""
    c, requests = make((200, body))
    clf.label_item(store, c, store.unlabelled()[0], now=lambda: T0)
    assert len(requests) == 2 and store.unlabelled() == []
    [row] = store.items(T0, T0, T0 + timedelta(hours=1), require={})
    assert row["label"]["impact"] == "unlabelled" and "flagged" in row["label"]["error"]


def test_a_spent_budget_inside_an_http_200_is_still_the_service(store):
    c, _ = make((200, {"error": {"code": 403, "message": "Budget limit exceeded",
                                 "metadata": {"limit_source": "openrouter_key_limit"}}}))
    with pytest.raises(clf.ProviderError, match="Budget limit"):
        clf.label_item(store, c, store.unlabelled()[0], now=lambda: T0)


@pytest.mark.parametrize("answer, suspect", [
    (refusal(502), True), (refusal(503), True), ((200, {"error": {"code": 502}}), True),
    ((200, {"choices": []}), True),
    (refusal(401), False), (refusal(402), False), (refusal(403), False),
    (refusal(429), False), ((200, {"error": {"code": 429}}), False)])
def test_only_a_failure_that_one_headline_can_cause_makes_the_item_suspect(answer, suspect):
    c, _ = make(answer)
    with pytest.raises(clf.ProviderError) as raised:
        c.classify("x")
    assert raised.value.suspect_item is suspect


@pytest.mark.parametrize("error, suspect", [
    (httpx.RemoteProtocolError("Server disconnected"), True),
    (httpx.ReadError("reset"), True), (httpx.WriteError("broken pipe"), True),
    (httpx.ReadTimeout("slow"), True), (httpx.WriteTimeout("slow"), True),
    (httpx.ConnectError("refused"), False), (httpx.ConnectTimeout("slow"), False),
    (httpx.ProxyError("refused"), False),
], ids=lambda v: type(v).__name__ if isinstance(v, Exception) else str(v))
def test_a_connection_that_fails_after_the_headline_was_sent_makes_it_suspect(error, suspect):
    """With no connection the headline never left, so it cannot be the cause."""
    def handler(request):
        raise error

    c = clf.OpenRouterClassifier(clf.Secret(KEY), model=MODEL, limiter=OpenLimiter(),
                                 transport=httpx.MockTransport(handler))
    with pytest.raises(clf.ProviderError, match=type(error).__name__) as raised:
        c.classify("x")
    assert raised.value.suspect_item is suspect


def test_a_model_that_is_gone_becomes_an_outage_at_the_fifth_rejection():
    c, _ = make(refusal(404, "No endpoints found"))
    for _ in range(clf.REJECTIONS_BEFORE_OUTAGE - 1):
        with pytest.raises(clf.ClassifierError) as raised:
            c.classify("x")
        assert not isinstance(raised.value, clf.ProviderError)
    with pytest.raises(clf.ProviderError, match="404.*No endpoints found"):
        c.classify("x")


def test_the_error_says_what_the_provider_said_and_never_the_key():
    c, _ = make(refusal(429, raw=f"model is rate-limited upstream for {KEY}"))
    with pytest.raises(clf.ProviderError, match="rate-limited upstream") as raised:
        c.classify("x")
    assert KEY not in str(raised.value)


# ------------------------------------------------------- how long it asks us to wait

def waits(headers):
    c, _ = make((429, {"error": {"message": "slow down"}}, headers))
    with pytest.raises(clf.ProviderError) as raised:
        c.classify("x")
    return raised.value.wait_s


def test_a_refusal_carries_the_wait_that_the_service_asked_for(monkeypatch):
    monkeypatch.setattr(clf.time, "time", lambda: 1_000.0)
    assert waits({"Retry-After": "42"}) == 42.0
    assert waits({"X-RateLimit-Reset": "1030000"}) == 30.0, "milliseconds since the epoch"
    assert waits({"Retry-After": "7", "X-RateLimit-Reset": "1030000"}) == 7.0


@pytest.mark.parametrize("headers", [
    {}, {"Retry-After": "soon"}, {"Retry-After": "nan"}, {"Retry-After": "-5"},
    {"X-RateLimit-Reset": "1"}])
def test_a_wait_that_is_missing_or_makes_no_sense_is_no_wait(headers):
    assert waits(headers) == 0.0


# ------------------------------------------------------ a reply that never ends

class Drip(httpx.SyncByteStream):
    """A body that sends a space every ten seconds and then, after `spaces` of
    them, the answer. Each chunk restarts httpx's own read time-out."""

    def __init__(self, clock, spaces):
        self.clock, self.spaces = clock, spaces

    def __iter__(self):
        for _ in range(self.spaces):
            self.clock[0] += 10.0
            yield b" "
        yield json.dumps(GOOD).encode()


def dripping(spaces):
    clock = [0.0]
    return clf.OpenRouterClassifier(
        clf.Secret(KEY), model=MODEL, limiter=OpenLimiter(), clock=lambda: clock[0],
        transport=httpx.MockTransport(
            lambda request: httpx.Response(200, stream=Drip(clock, spaces))))


def test_a_request_that_is_kept_open_past_the_time_out_is_an_outage(store):
    """OpenRouter sends a blank every three seconds while a model works. Measured
    on 2026-12-21: a long answer ran for 104 seconds under a time-out of 30."""
    with pytest.raises(clf.ProviderError, match="30 s") as raised:
        clf.label_item(store, dripping(1000), store.unlabelled()[0], now=lambda: T0)
    assert len(store.unlabelled()) == 1
    assert raised.value.suspect_item is True, "one headline can cause it"


def test_blanks_before_an_answer_in_time_do_no_harm():
    assert dripping(2).classify("x").impact == "high"
