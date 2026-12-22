"""The Groq impact classifier: a thin httpx client, its limiter, and its labels.

No network: every request goes to a stub transport. Responses are made up in
the shape of Groq's OpenAI-compatible chat completions.
"""
from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone

import httpx
import pytest

from news import classifier as clf
from news.store import NewsStore, RawItem

T0 = datetime(2026, 12, 15, 14, 0, tzinfo=timezone.utc)
KEY = "gsk_test_key_do_not_print_1234567890"


def completion(content):
    return {"choices": [{"message": {"role": "assistant", "content": content}}]}


def reply(payload, status=200):
    body = payload if isinstance(payload, (bytes, str)) else json.dumps(payload)
    return httpx.Response(status, content=body if isinstance(body, bytes) else body.encode())


class Wire:
    """A stub transport that answers from a queue and records each request."""

    def __init__(self, *answers):
        self.answers = list(answers)
        self.requests = []

    def __call__(self, request):
        self.requests.append(request)
        answer = self.answers.pop(0) if len(self.answers) > 1 else self.answers[0]
        if isinstance(answer, Exception):
            raise answer
        return answer

    @property
    def transport(self):
        return httpx.MockTransport(self)

    def body(self, n=0):
        return json.loads(self.requests[n].content)


class OpenLimiter:
    def __init__(self):
        self.calls = 0

    def acquire(self):
        self.calls += 1


def make(wire, **kwargs):
    kwargs.setdefault("limiter", OpenLimiter())
    return clf.GroqClassifier(clf.Secret(KEY), transport=wire.transport, **kwargs)


GOOD = completion(json.dumps({"impact": "high", "markets": ["MNQ", "MGC"]}))


# ------------------------------------------------------------------ classify

def test_a_valid_reply_becomes_an_impact_and_normalised_markets():
    wire = Wire(reply(completion('{"impact": "High", "markets": ["mnq", "MGC", "aapl", "MNQ"]}')))
    result = make(wire).classify("Fed cuts rates by 50 basis points")
    assert result.impact == "high"
    assert result.markets == ["MNQ", "MGC", "AAPL"], "upper-cased, de-duplicated, in order"


def test_an_empty_markets_list_is_valid():
    wire = Wire(reply(completion('{"impact": "low", "markets": []}')))
    assert make(wire).classify("Local bakery wins award").markets == []


def test_the_request_is_one_chat_completion_in_json_mode_with_the_headline_only():
    wire = Wire(reply(GOOD))
    make(wire).classify("Tariffs on chips rise to 25 percent")
    request = wire.requests[0]
    assert str(request.url) == "https://api.groq.com/openai/v1/chat/completions"
    assert request.headers["authorization"] == f"Bearer {KEY}"
    body = wire.body()
    assert body["model"] == clf.MODEL
    assert body["response_format"] == {"type": "json_object"}
    assert body["temperature"] == 0
    system, user = body["messages"]
    assert system == {"role": "system", "content": clf.PROMPT}
    assert user["role"] == "user" and "Tariffs on chips rise to 25 percent" in user["content"]


@pytest.mark.parametrize("content", [
    "", "not json", "[]", "null", '"high"',
    '{"markets": ["MNQ"]}',
    '{"impact": "critical", "markets": []}',
    '{"impact": "unlabelled", "markets": []}',
    '{"impact": "high"}',
    '{"impact": "high", "markets": "MNQ"}',
    '{"impact": "high", "markets": [1, 2]}',
    '{"impact": "high", "markets": ["not a ticker!"]}',
    '{"impact": "high", "markets": ["WAYTOOLONGTICKERSYMBOL"]}',
    '{"properties": {"impact": {"type": "string"}}, "title": "x"}',
])
def test_output_that_does_not_match_the_schema_raises(content):
    wire = Wire(reply(completion(content)))
    with pytest.raises(clf.ClassifierError):
        make(wire).classify("anything")


@pytest.mark.parametrize("payload", [{}, {"choices": []}, {"choices": [{}]},
                                     {"choices": [{"message": {}}]}, [],
                                     {"choices": [{"message": {"content": None}}]}])
def test_a_response_that_is_not_a_completion_raises(payload):
    with pytest.raises(clf.ClassifierError):
        make(Wire(reply(payload))).classify("x")


def test_a_body_that_is_not_json_raises():
    with pytest.raises(clf.ProviderError, match="not JSON"):
        make(Wire(reply(b"<html>bad gateway</html>"))).classify("x")


@pytest.mark.parametrize("status", [401, 403, 429, 500, 503])
def test_an_http_error_raises_with_the_status_and_never_the_key(status):
    echo = {"error": {"message": f"Invalid API Key {KEY}", "type": "x"}}
    with pytest.raises(clf.ProviderError, match=str(status)) as raised:
        make(Wire(reply(echo, status))).classify("x")
    assert KEY not in str(raised.value)


def test_a_transport_failure_raises_with_its_type_only():
    wire = Wire(httpx.ConnectError(f"cannot connect with {KEY}"))
    with pytest.raises(clf.ProviderError, match="ConnectError") as raised:
        make(wire).classify("x")
    assert KEY not in str(raised.value)


def test_a_provider_error_is_a_classifier_error_but_a_bad_reply_is_not_a_provider_error():
    assert issubclass(clf.ProviderError, clf.ClassifierError)
    with pytest.raises(clf.ClassifierError) as raised:
        make(Wire(reply(completion("not json")))).classify("x")
    assert not isinstance(raised.value, clf.ProviderError), \
        "a reply that does not parse is about one item, not about the service"


@pytest.mark.parametrize("payload", [{}, {"choices": []}, {"choices": [{}]},
                                     {"choices": [{"message": {}}]}, []])
def test_an_envelope_with_no_message_is_a_provider_error(payload):
    with pytest.raises(clf.ProviderError):
        make(Wire(reply(payload))).classify("x")


@pytest.mark.parametrize("status", [400, 404, 413, 422])
def test_a_client_error_that_is_not_an_auth_or_quota_refusal_is_about_the_item(status):
    """Groq can answer 400 (json_validate_failed) for one headline alone. That
    must not read as an outage, or the item is retried for ever and nothing
    behind it is labelled."""
    body = {"error": {"message": "Failed to generate JSON", "type": "invalid_request_error"}}
    with pytest.raises(clf.ClassifierError, match=str(status)) as raised:
        make(Wire(reply(body, status))).classify("x")
    assert not isinstance(raised.value, clf.ProviderError)


@pytest.mark.parametrize("status", [301, 302, 500, 502, 503, 504])
def test_a_status_that_is_not_a_client_error_is_a_provider_error(status):
    with pytest.raises(clf.ProviderError, match=str(status)):
        make(Wire(reply(b"", status))).classify("x")


@pytest.mark.parametrize("status", [400, 413, 422])
def test_a_headline_groq_rejects_twice_is_written_unlabelled_with_the_status(store, status):
    wire = Wire(reply({"error": {"message": "json_validate_failed"}}, status))
    clf.label_item(store, make(wire), item_of(store), now=lambda: T0)
    assert len(wire.requests) == 2, "tried once more, as for any reply about the item"
    label = label_of(store)
    assert label["impact"] == "unlabelled" and str(status) in label["error"]
    assert store.unlabelled(5) == [], "it is done, and the queue moves on"


GONE = {"error": {"message": "The model `llama-3.1-8b-instant` has been decommissioned"}}


def test_five_rejections_in_a_row_are_five_to_start_with():
    assert clf.REJECTIONS_BEFORE_OUTAGE == 5


def test_the_fifth_rejection_in_a_row_is_a_provider_error_with_the_reason():
    """A model Groq has removed answers 404 to every headline. One of those is
    about the item. Five in a row are about the request the service no longer
    accepts, and each would turn the next item into a permanent `unlabelled`."""
    c = make(Wire(reply(GONE, 404)))
    for _ in range(clf.REJECTIONS_BEFORE_OUTAGE - 1):
        with pytest.raises(clf.ClassifierError) as raised:
            c.classify("x")
        assert not isinstance(raised.value, clf.ProviderError)
    with pytest.raises(clf.ProviderError) as raised:
        c.classify("x")
    assert "HTTP 404" in str(raised.value) and "decommissioned" in str(raised.value)
    assert "(5 rejected requests in a row)" in str(raised.value)


def test_it_stays_an_outage_until_groq_answers_a_request_and_then_starts_over():
    wire = Wire(*([reply(GONE, 404)] * 6), reply(GOOD), reply(GONE, 404))
    c = make(wire)
    for _ in range(4):
        with pytest.raises(clf.ClassifierError):
            c.classify("x")
    for count in (5, 6):
        with pytest.raises(clf.ProviderError, match=rf"\({count} rejected"):
            c.classify("x")
    assert c.classify("x").impact == "high"
    with pytest.raises(clf.ClassifierError) as raised:
        c.classify("x")
    assert not isinstance(raised.value, clf.ProviderError), "the count starts over"


def test_a_reply_that_does_not_parse_still_shows_the_request_was_accepted():
    wire = Wire(*([reply(GONE, 404)] * 4), reply(completion("not json")), reply(GONE, 404))
    c = make(wire)
    for _ in range(4):
        with pytest.raises(clf.ClassifierError):
            c.classify("x")
    with pytest.raises(clf.ClassifierError, match="JSON|schema|impact") as raised:
        c.classify("x")
    assert not isinstance(raised.value, clf.ProviderError)
    for _ in range(4):
        with pytest.raises(clf.ClassifierError) as raised:
            c.classify("x")
        assert not isinstance(raised.value, clf.ProviderError)


def test_a_refusal_or_an_outage_between_rejections_does_not_start_the_count_over():
    wire = Wire(*([reply(GONE, 404)] * 4), reply({}, 503), reply(GONE, 404))
    c = make(wire)
    for _ in range(4):
        with pytest.raises(clf.ClassifierError):
            c.classify("x")
    with pytest.raises(clf.ProviderError, match="503"):
        c.classify("x")
    with pytest.raises(clf.ProviderError, match=r"HTTP 404.*\(5 rejected"):
        c.classify("x")


def test_any_mix_of_item_level_4xx_counts_and_the_last_status_is_named():
    wire = Wire(*(reply(GONE, status) for status in (400, 404, 413, 422, 400)))
    c = make(wire)
    for _ in range(4):
        with pytest.raises(clf.ClassifierError):
            c.classify("x")
    with pytest.raises(clf.ProviderError, match="HTTP 400"):
        c.classify("x")


def test_the_outage_message_holds_no_key():
    echo = {"error": {"message": f"model gone for {KEY}"}}
    c = make(Wire(reply(echo, 404)))
    for _ in range(clf.REJECTIONS_BEFORE_OUTAGE - 1):
        with pytest.raises(clf.ClassifierError):
            c.classify("x")
    with pytest.raises(clf.ProviderError) as raised:
        c.classify("x")
    assert KEY not in str(raised.value)


def test_a_removed_model_writes_two_unlabelled_rows_and_then_no_label_at_all(store):
    store.record([RawItem(source="finnhub_general", source_id=str(n),
                          headline=f"Headline {n}", url="u") for n in (2, 3)],
                 recorded_at=T0)
    wire = Wire(reply(GONE, 404))
    c = make(wire)
    items = store.unlabelled(5)
    clf.label_item(store, c, items[0], now=lambda: T0)
    clf.label_item(store, c, items[1], now=lambda: T0)
    with pytest.raises(clf.ProviderError):
        clf.label_item(store, c, items[2], now=lambda: T0)
    assert len(wire.requests) == 5
    assert [i["headline"] for i in store.unlabelled(5)] == ["Headline 3"]


def test_the_model_is_the_free_tier_eight_billion_instant_model():
    assert clf.MODEL == "llama-3.1-8b-instant"


def test_every_request_goes_through_the_limiter():
    limiter = OpenLimiter()
    wire = Wire(reply(GOOD))
    c = make(wire, limiter=limiter)
    c.classify("a")
    c.classify("b")
    assert limiter.calls == 2


# --------------------------------------------------------------------- key

def test_a_missing_key_raises_naming_it(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="GROQ_API_KEY"):
        clf.GroqClassifier.from_env()


def test_the_missing_key_message_names_the_explicit_way_to_run_without_one(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="NEWS_CLASSIFIER=off"):
        clf.GroqClassifier.from_env()


def test_a_blank_key_raises_naming_it(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "   ")
    with pytest.raises(RuntimeError, match="GROQ_API_KEY"):
        clf.GroqClassifier.from_env()


def test_the_key_never_shows_in_a_repr(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", KEY)
    c = clf.GroqClassifier.from_env()
    assert KEY not in repr(c) and KEY not in str(vars(c))


# ------------------------------------------------------------------ the switch

def test_the_classifier_is_groq_unless_the_setting_says_otherwise(monkeypatch):
    monkeypatch.delenv("NEWS_CLASSIFIER", raising=False)
    assert clf.classifier_mode() == "groq"
    monkeypatch.setenv("NEWS_CLASSIFIER", "")
    assert clf.classifier_mode() == "groq"
    monkeypatch.setenv("NEWS_CLASSIFIER", "groq")
    assert clf.classifier_mode() == "groq"


@pytest.mark.parametrize("value", ["off", "OFF", " Off "])
def test_off_is_the_one_way_to_switch_the_classifier_off(monkeypatch, value):
    monkeypatch.setenv("NEWS_CLASSIFIER", value)
    assert clf.classifier_mode() == "off"


@pytest.mark.parametrize("value", ["openrouter", "OpenRouter", " openrouter "])
def test_openrouter_is_a_mode_of_its_own(monkeypatch, value):
    monkeypatch.setenv("NEWS_CLASSIFIER", value)
    assert clf.classifier_mode() == "openrouter"


@pytest.mark.parametrize("value", ["none", "false", "no", "0", "disabled", "groq,off", "gorq",
                                   "open-router"])
def test_any_other_value_is_refused_naming_the_setting_and_the_choices(monkeypatch, value):
    monkeypatch.setenv("NEWS_CLASSIFIER", value)
    with pytest.raises(RuntimeError) as raised:
        clf.classifier_mode()
    message = str(raised.value)
    assert "NEWS_CLASSIFIER" in message
    assert all(f"'{mode}'" in message for mode in ("groq", "openrouter", "off"))
    assert repr(value) in message


# ------------------------------------------------------------------ versions

def test_the_version_is_a_hash_of_the_prompt_and_the_model():
    a = clf.version_of("prompt one", "model-a")
    assert a == clf.version_of("prompt one", "model-a")
    assert a != clf.version_of("prompt two", "model-a")
    assert a != clf.version_of("prompt one", "model-b")
    assert len(a) == 12 and all(ch in "0123456789abcdef" for ch in a)


def test_a_classifier_carries_its_name_and_version():
    c = make(Wire(reply(GOOD)))
    assert c.name == f"groq:{clf.MODEL}"
    assert c.version == clf.version_of(clf.PROMPT, clf.MODEL)
    other = make(Wire(reply(GOOD)), prompt="a different prompt")
    assert other.version != c.version


def test_the_prompt_names_the_two_markets_and_the_unlabelled_rule():
    assert "MNQ" in clf.PROMPT and "MGC" in clf.PROMPT
    assert "JSON" in clf.PROMPT


# ------------------------------------------------------------------- limiter

class FakeTime:
    def __init__(self):
        self.now = 0.0
        self.slept = []

    def clock(self):
        return self.now

    def sleep(self, seconds):
        self.slept.append(seconds)
        self.now += seconds


def test_the_limiter_allows_twenty_five_calls_a_minute_then_waits():
    assert clf.RPM == 25
    t = FakeTime()
    limiter = clf.RateLimiter(clock=t.clock, sleep=t.sleep)
    for _ in range(25):
        limiter.acquire()
    assert t.slept == []
    limiter.acquire()
    assert t.slept == [60.0], "the 26th waits for the first to leave the window"


def test_the_limiter_forgets_calls_older_than_the_window():
    t = FakeTime()
    limiter = clf.RateLimiter(max_calls=2, window=60.0, clock=t.clock, sleep=t.sleep)
    limiter.acquire()
    t.now = 30.0
    limiter.acquire()
    t.now = 61.0
    limiter.acquire()
    assert t.slept == []
    limiter.acquire()
    assert t.slept == [29.0]


# ------------------------------------------------------------------ labelling

@pytest.fixture
def store(tmp_path):
    news = NewsStore(tmp_path / "news.db")
    news.init_schema()
    news.record([RawItem(source="finnhub_general", source_id="1",
                         headline="Fed holds rates", url="u")], recorded_at=T0)
    return news


def item_of(store):
    return store.items(T0, T0, T0 + timedelta(hours=1), require={})[0]


def label_of(store):
    return store.items(T0, T0, T0 + timedelta(hours=1), require={},
                       live_only=False)[0]["label"]


def test_a_good_reply_writes_a_label_with_its_classifier_and_version(store):
    wire = Wire(reply(GOOD))
    c = make(wire)
    clf.label_item(store, c, item_of(store), now=lambda: T0 + timedelta(minutes=1))
    label = label_of(store)
    assert label["impact"] == "high" and label["markets"] == ["MNQ", "MGC"]
    assert label["classifier"] == c.name and label["classifier_version"] == c.version
    assert label["error"] is None and label["live"] is True
    assert len(wire.requests) == 1


def test_a_bad_reply_is_retried_once_and_the_second_is_kept(store):
    wire = Wire(reply(completion("not json")), reply(GOOD))
    clf.label_item(store, make(wire), item_of(store), now=lambda: T0)
    assert len(wire.requests) == 2
    assert label_of(store)["impact"] == "high"


def test_two_bad_replies_write_unlabelled_with_the_error_never_low(store):
    wire = Wire(reply(completion('{"impact": "critical", "markets": []}')))
    clf.label_item(store, make(wire), item_of(store), now=lambda: T0)
    assert len(wire.requests) == 2
    label = label_of(store)
    assert label["impact"] == "unlabelled" and label["markets"] == []
    assert "critical" in label["error"] or "impact" in label["error"]


@pytest.mark.parametrize("answer", [
    reply({"error": {"message": "bad key"}}, 401),
    reply({"error": {"message": "forbidden"}}, 403),
    reply({"error": {"message": "rate limit"}}, 429),
    reply({"error": {"message": "overloaded"}}, 503),
    httpx.ReadTimeout("slow"),
], ids=["401", "403", "429", "503", "timeout"])
def test_an_outage_writes_no_label_and_leaves_the_item_queued(store, answer):
    """A bad key or a quota is about the service, not the item. Writing
    `unlabelled` for each item queued behind it would turn an hour's outage into
    permanent rows that nothing ever labels again."""
    wire = Wire(answer)
    with pytest.raises(clf.ProviderError):
        clf.label_item(store, make(wire), item_of(store), now=lambda: T0)
    assert len(wire.requests) == 1, "no second attempt against a service that refused"
    assert label_of(store) is None
    assert [i["id"] for i in store.unlabelled(5)] == [item_of(store)["id"]]


def test_an_outage_in_the_second_attempt_still_writes_nothing(store):
    wire = Wire(reply(completion("not json")), reply({}, 429))
    with pytest.raises(clf.ProviderError):
        clf.label_item(store, make(wire), item_of(store), now=lambda: T0)
    assert label_of(store) is None


def test_the_unlabelled_error_is_printed(store, capsys):
    wire = Wire(reply(completion("not json")))
    clf.label_item(store, make(wire), item_of(store), now=lambda: T0)
    assert "not JSON" in capsys.readouterr().err


def test_the_label_stamp_is_a_clock_read_under_the_write_lock(store):
    """label_item hands the clock to the store and does not read it first."""
    seen = []

    class Spy(NewsStore):
        def label(self, item_id, **kwargs):
            seen.append(kwargs["labelled_at"])
            return super().label(item_id, **kwargs)

    def clock():
        return T0 + timedelta(minutes=1)

    clf.label_item(Spy(store.path), make(Wire(reply(GOOD))), item_of(store), now=clock)
    assert seen == [clock]


def test_a_store_failure_is_not_swallowed(store):
    class Broken(NewsStore):
        def label(self, *a, **k):
            raise RuntimeError("disk full")

    broken = Broken(store.path)
    with pytest.raises(RuntimeError, match="disk full"):
        clf.label_item(broken, make(Wire(reply(GOOD))), item_of(store), now=lambda: T0)


def test_an_unexpected_exception_in_the_client_is_not_swallowed(store):
    wire = Wire(reply(GOOD))

    class Buggy(clf.GroqClassifier):
        def classify(self, headline):
            raise KeyError("a bug")

    c = Buggy(clf.Secret(KEY), transport=wire.transport, limiter=OpenLimiter())
    with pytest.raises(KeyError):
        clf.label_item(store, c, item_of(store), now=lambda: T0)
