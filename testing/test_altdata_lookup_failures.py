"""A failed alt-data lookup must not read as a genuine zero.

Every tool on nemo_altdata answered `success: true` with an empty payload when
the lookup could not be performed at all -- no ATS reachable, an unknown
ticker, a provider that 404s. A caller could not tell "this company has no open
roles" from "we could not reach any job board", and those describe different
companies.

The shape follows tools/web_search_server/debt_maturity.py: `success: false`
plus a `coverage` of "full" / "partial" / "not_covered" and an `error` naming
what was tried. `degraded` names credential-driven narrowing separately, since
a missing token narrows the sources rather than the answer.

Run:
  SKIP_NETWORK_TESTS=1 .venv/bin/python -m pytest testing/test_altdata_lookup_failures.py
"""
from __future__ import annotations

import json
import os
import sys
from datetime import datetime

import pytest

from testing._gates import skip_if_provider_unavailable
import requests

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tools.altdata_server import server as alt

SKIP_NETWORK = os.getenv("SKIP_NETWORK_TESTS", "0") == "1"


def network(func):
    func = pytest.mark.network(func)
    return pytest.mark.skipif(SKIP_NETWORK, reason="network tests skipped")(func)


# ---------------------------------------------------------------------------
# Fakes
# ---------------------------------------------------------------------------

class _Response:
    def __init__(self, payload, status_code=200):
        self._payload = payload
        self.status_code = status_code
        self.url = ""

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.exceptions.HTTPError(f"{self.status_code} error")

    def json(self):
        return self._payload


class _RoutedGet:
    """requests.get double that answers by URL substring and records calls."""

    def __init__(self, routes, default=(404, {})):
        self.routes = routes
        self.default = default
        self.urls = []

    def __call__(self, url, *a, **k):
        self.urls.append(url)
        for fragment, (status, payload) in self.routes.items():
            if fragment in url:
                return _Response(payload, status)
        return _Response(self.default[1], self.default[0])


def _envelope(text_contents):
    return json.loads(text_contents[0].text)


def _run(coro):
    import asyncio
    return asyncio.run(coro)


# ---------------------------------------------------------------------------
# get_job_postings_count
# ---------------------------------------------------------------------------

def _no_providers(monkeypatch):
    monkeypatch.setattr(alt, "_try_greenhouse_norm", lambda *a, **k: None)
    monkeypatch.setattr(alt, "_try_lever_norm", lambda *a, **k: None)
    monkeypatch.setattr(alt, "_try_workday_discovery", lambda *a, **k: None)
    monkeypatch.setattr(alt, "_detect_ats_from_website", lambda *a, **k: None)


def test_jobs_no_provider_reachable_is_a_failure_not_an_empty_count(monkeypatch):
    _no_providers(monkeypatch)

    out = alt._fetch_job_postings("definitely-not-a-real-company-xyz",
                                  "greenhouse", None)

    assert out["success"] is False
    assert out["coverage"] == "not_covered"
    assert "greenhouse" in out["error"].lower()
    assert "lever" in out["error"].lower()
    assert "workday" in out["error"].lower()
    assert out["total_postings"] is None, "a failed lookup has no count"


def test_jobs_handler_reports_the_failure_in_the_envelope(monkeypatch):
    _no_providers(monkeypatch)

    payload = _envelope(_run(alt.AltDataServer().job_postings_count(
        {"company_slug": "definitely-not-a-real-company-xyz"})))

    assert payload["success"] is False
    assert payload["metadata"]["errors"], "no error named for a failed lookup"
    assert payload["data"] is not None, "the diagnostic payload is dropped"


def test_jobs_genuine_zero_is_a_success(monkeypatch):
    """A reachable board with no open roles is a real answer, not a failure."""
    get = _RoutedGet({"boards-api.greenhouse.io": (200, {"jobs": []})})
    monkeypatch.setattr(requests, "get", get)
    monkeypatch.setattr(alt, "_try_workday_discovery", lambda *a, **k: None)
    monkeypatch.setattr(alt, "_detect_ats_from_website", lambda *a, **k: None)

    out = alt._fetch_job_postings("emptyco", "greenhouse", None)

    assert out["success"] is True
    assert out["coverage"] == "full"
    assert out["total_postings"] == 0
    assert out["ats"] == "greenhouse"


def test_jobs_count_is_reported_under_the_name_the_tool_advertises(monkeypatch):
    jobs = [{"id": i, "departments": [{"name": "Engineering"}]} for i in range(7)]
    get = _RoutedGet({"boards-api.greenhouse.io": (200, {"jobs": jobs})})
    monkeypatch.setattr(requests, "get", get)

    out = alt._fetch_job_postings("someco", "greenhouse", None)

    assert out["total_postings"] == 7
    assert out["source"] == "greenhouse"


def test_jobs_greenhouse_asks_for_the_department_carrying_response(monkeypatch):
    """boards-api /jobs omits departments entirely; only content=true has them.

    Every Stripe posting bucketed as 'Unknown' because the plain listing has no
    `departments` key at all.
    """
    jobs = [{"id": 1, "departments": [{"name": "Engineering"}]}]
    get = _RoutedGet({"boards-api.greenhouse.io": (200, {"jobs": jobs})})
    monkeypatch.setattr(requests, "get", get)

    alt._try_greenhouse_norm("someco", None)

    assert any("content=true" in u for u in get.urls), get.urls


def test_jobs_missing_departments_are_flagged_not_bucketed_as_unknown(monkeypatch):
    jobs = [{"id": i} for i in range(575)]  # no departments key -- the Stripe case
    get = _RoutedGet({"boards-api.greenhouse.io": (200, {"jobs": jobs})})
    monkeypatch.setattr(requests, "get", get)

    out = alt._fetch_job_postings("someco", "greenhouse", None)

    assert out["success"] is True
    assert out["total_postings"] == 575
    assert out["by_department"] != {"Unknown": 575}
    assert out["department_coverage"] == "not_covered"
    assert "575" in out["department_coverage_reason"]
    assert out["coverage"] == "partial"


def test_jobs_departments_present_are_bucketed(monkeypatch):
    jobs = ([{"id": i, "departments": [{"name": "Engineering"}]} for i in range(3)]
            + [{"id": 9, "departments": [{"name": "Sales"}]}])
    get = _RoutedGet({"boards-api.greenhouse.io": (200, {"jobs": jobs})})
    monkeypatch.setattr(requests, "get", get)

    out = alt._fetch_job_postings("someco", "greenhouse", None)

    assert out["by_department"] == {"Engineering": 3, "Sales": 1}
    assert out["department_coverage"] == "full"
    assert out["coverage"] == "full"


def test_jobs_partial_departments_are_reported_as_partial(monkeypatch):
    jobs = [{"id": 1, "departments": [{"name": "Engineering"}]},
            {"id": 2},
            {"id": 3, "departments": []}]
    get = _RoutedGet({"boards-api.greenhouse.io": (200, {"jobs": jobs})})
    monkeypatch.setattr(requests, "get", get)

    out = alt._fetch_job_postings("someco", "greenhouse", None)

    assert out["department_coverage"] == "partial"
    assert "2 of 3" in out["department_coverage_reason"]


def test_jobs_department_filter_without_departments_fails_loudly(monkeypatch):
    """Filtering on a breakdown the provider never returned silently gave the
    unfiltered total, which reads as 'all 575 roles are in Engineering'."""
    jobs = [{"id": i} for i in range(575)]
    get = _RoutedGet({"boards-api.greenhouse.io": (200, {"jobs": jobs})})
    monkeypatch.setattr(requests, "get", get)
    monkeypatch.setattr(alt, "_try_workday_discovery", lambda *a, **k: None)
    monkeypatch.setattr(alt, "_detect_ats_from_website", lambda *a, **k: None)

    out = alt._fetch_job_postings("someco", "greenhouse", "engineering")

    assert out["success"] is False
    assert out["coverage"] == "not_covered"
    assert "engineering" in out["error"].lower()


def test_jobs_lever_departments_come_from_categories(monkeypatch):
    postings = [{"id": "a", "categories": {"department": "Design"}},
                {"id": "b", "categories": {"department": "Design"}}]
    get = _RoutedGet({"api.lever.co": (200, postings)})
    monkeypatch.setattr(requests, "get", get)
    monkeypatch.setattr(alt, "_try_greenhouse_norm", lambda *a, **k: None)

    out = alt._fetch_job_postings("someco", "lever", None)

    assert out["ats"] == "lever"
    assert out["by_department"] == {"Design": 2}
    assert out["department_coverage"] == "full"


def test_jobs_workday_fetch_respects_the_provider_limit_cap(monkeypatch):
    """Workday rejects limit > 20 with HTTP 400.

    The full fetch asked for 50, so every Workday board 400'd and the silent
    `except: return None` turned a discovered, reachable tenant into "no
    provider answered".
    """
    seen = {}

    def fake_post(url, json=None, **k):
        seen["limit"] = (json or {}).get("limit")
        if (json or {}).get("limit", 0) > 20:
            return _Response({"errorCode": "HTTP_400"}, 400)
        return _Response({"total": 1527, "facets": []}, 200)

    monkeypatch.setattr(requests, "post", fake_post)

    out = alt._workday_fetch_full("salesforce", 12, "External_Career_Site", None)

    assert seen["limit"] <= 20, f"asked Workday for limit={seen['limit']}"
    assert out is not None, "a reachable Workday tenant returned nothing"
    assert out["total_postings"] == 1527


def test_jobs_workday_without_facets_says_so(monkeypatch):
    """Workday often returns facets with no values. That is a missing
    breakdown, not a company whose every role is 'Unknown'."""
    monkeypatch.setattr(requests, "post", lambda url, json=None, **k: _Response(
        {"total": 1527, "facets": [{"facetParameter": "jobFamilyGroup",
                                    "facetValues": []}]}, 200))

    out = alt._workday_fetch_full("salesforce", 12, "External_Career_Site", None)

    assert out["success"] is True
    assert out["total_postings"] == 1527
    assert out["by_department"] is None
    assert out["department_coverage"] == "not_covered"
    assert out["coverage"] == "partial"


@network
def test_jobs_live_workday_tenant_is_counted():
    """Salesforce is a discoverable Workday tenant with ~1500 open roles."""
    out = alt._fetch_job_postings("salesforce", "workday", None)

    assert out["success"] is True, out.get("error")
    assert out["ats"] == "workday"
    assert out["total_postings"] > 0


@network
def test_jobs_live_stripe_reports_real_departments():
    out = alt._fetch_job_postings("stripe", "greenhouse", None)

    assert out["success"] is True, out.get("error")
    assert out["total_postings"] > 0
    assert out["department_coverage"] == "full", out.get(
        "department_coverage_reason")
    assert out["by_department"], "no department breakdown"
    assert list(out["by_department"]) != ["Unknown"]
    assert out["departments_found"] > 1


@network
def test_jobs_live_unknown_company_is_an_explicit_failure():
    out = alt._fetch_job_postings("definitely-not-a-real-company-xyz",
                                  "greenhouse", None)

    assert out["success"] is False
    assert out["coverage"] == "not_covered"
    assert out["total_postings"] is None


# ---------------------------------------------------------------------------
# Ticker resolution -- shared by the capex, policy and contracts tools
# ---------------------------------------------------------------------------

class _FakeYF:
    """yfinance double. `.info` is {'trailingPegRatio': None} for an unknown
    symbol -- yfinance logs the 404 and returns that rather than raising."""

    def __init__(self, info=None, raises=None):
        self._info = info if info is not None else {"trailingPegRatio": None}
        self._raises = raises

    def Ticker(self, symbol):
        outer = self

        class _T:
            @property
            def info(self):
                if outer._raises:
                    raise outer._raises
                return outer._info

        return _T()


def _fake_yfinance(monkeypatch, info=None, raises=None):
    monkeypatch.setitem(sys.modules, "yfinance", _FakeYF(info, raises))


def test_unknown_ticker_raises_rather_than_echoing_the_symbol(monkeypatch):
    _fake_yfinance(monkeypatch)

    with pytest.raises(alt.UnknownTicker) as exc:
        alt._resolve_ticker("ZZZZ")

    assert "ZZZZ" in str(exc.value)
    assert exc.value.reason == "unknown_ticker"


def test_resolver_outage_is_not_reported_as_an_unknown_ticker(monkeypatch):
    _fake_yfinance(monkeypatch, raises=RuntimeError("connection reset"))

    with pytest.raises(alt.ResolverUnavailable) as exc:
        alt._resolve_ticker("NVDA")

    assert exc.value.reason == "resolver_unavailable"


def test_known_ticker_resolves_to_name_sector_and_industry(monkeypatch):
    """The industry rides along because the sector alone cannot express
    "defense prime": yfinance files every one of them under Industrials, and
    get_policy_signals needs the finer label to reach its Defense keywords."""
    _fake_yfinance(monkeypatch, info={"longName": "NVIDIA Corporation",
                                      "sector": "Technology",
                                      "industry": "Semiconductors"})

    assert alt._resolve_ticker("NVDA") == {"name": "NVIDIA Corporation",
                                           "sector": "Technology",
                                           "industry": "Semiconductors"}


def test_a_missing_industry_resolves_to_an_empty_string(monkeypatch):
    """Not every quote response carries one, and None would break the
    override lookup that reads it."""
    _fake_yfinance(monkeypatch, info={"longName": "NVIDIA Corporation",
                                      "sector": "Technology"})

    assert alt._resolve_ticker("NVDA")["industry"] == ""


# ---------------------------------------------------------------------------
# get_capex_announcements
# ---------------------------------------------------------------------------

class _FakeDDGS:
    def __init__(self, articles=None, raises=None):
        self._articles = articles or []
        self._raises = raises
        self.queries = []

    def __call__(self):
        return self

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def news(self, query, **k):
        self.queries.append(query)
        if self._raises:
            raise self._raises
        return list(self._articles)


def _fake_ddgs(monkeypatch, ddgs):
    import types
    module = types.ModuleType("ddgs")
    module.DDGS = ddgs
    monkeypatch.setitem(sys.modules, "ddgs", module)


def test_capex_unknown_ticker_is_a_failure_not_a_data_gap(monkeypatch):
    _fake_yfinance(monkeypatch)
    _fake_ddgs(monkeypatch, _FakeDDGS())

    out = alt._fetch_capex_announcements("ZZZZ", "", 90)

    assert out["success"] is False
    assert out["reason"] == "unknown_ticker"
    assert out["coverage"] == "not_covered"
    assert "ZZZZ" in out["error"]
    assert out["company_name"] != "ZZZZ", "echoed the symbol back as a name"


def test_capex_unknown_ticker_never_reaches_the_news_search(monkeypatch):
    _fake_yfinance(monkeypatch)
    ddgs = _FakeDDGS()
    _fake_ddgs(monkeypatch, ddgs)

    alt._fetch_capex_announcements("ZZZZ", "", 90)

    assert ddgs.queries == [], "searched news for a symbol that does not exist"


def test_capex_handler_envelope_reports_the_failure(monkeypatch):
    _fake_yfinance(monkeypatch)
    _fake_ddgs(monkeypatch, _FakeDDGS())

    payload = _envelope(_run(alt.AltDataServer().capex_announcements(
        {"ticker": "ZZZZ"})))

    assert payload["success"] is False
    assert payload["metadata"]["errors"]
    assert payload["data"]["reason"] == "unknown_ticker"


def test_capex_no_articles_names_the_queries_it_ran(monkeypatch):
    """Zero news hits is not evidence that no capex was announced, so it is
    reported as an uncovered lookup rather than a count of zero."""
    _fake_yfinance(monkeypatch, info={"longName": "Coca-Cola Company"})
    ddgs = _FakeDDGS([])
    _fake_ddgs(monkeypatch, ddgs)

    out = alt._fetch_capex_announcements("KO", "", 90)

    assert out["success"] is False
    assert out["coverage"] == "not_covered"
    assert out["reason"] == "no_results"
    assert out["announcement_count"] == 0
    assert out["signal"] == "data_gap"
    assert out["queries_tried"] == ddgs.queries
    assert len(ddgs.queries) == 3


def test_capex_search_outage_is_distinct_from_no_articles(monkeypatch):
    _fake_yfinance(monkeypatch, info={"longName": "Coca-Cola Company"})
    _fake_ddgs(monkeypatch, _FakeDDGS(raises=RuntimeError("ratelimit")))

    out = alt._fetch_capex_announcements("KO", "", 90)

    assert out["success"] is False
    assert out["reason"] == "provider_unavailable"
    assert "ratelimit" in out["error"]


def test_capex_found_announcements_are_a_covered_success(monkeypatch):
    _fake_yfinance(monkeypatch, info={"longName": "Intel Corporation"})
    _fake_ddgs(monkeypatch, _FakeDDGS([
        {"title": "Intel to invest $20 billion in new Ohio factory",
         "body": "Intel said it will build the site.", "date": "", "url": "u"},
    ]))

    out = alt._fetch_capex_announcements("INTC", "", 90)

    assert out["success"] is True
    assert out["coverage"] == "full"
    assert out["announcement_count"] == 1
    assert out["signal"] == "bullish"


def test_capex_explicit_company_name_skips_ticker_resolution(monkeypatch):
    _fake_yfinance(monkeypatch, raises=AssertionError("resolver must not run"))
    _fake_ddgs(monkeypatch, _FakeDDGS([
        {"title": "Acme to build $3 billion plant", "body": "", "date": "",
         "url": "u"}]))

    out = alt._fetch_capex_announcements("PRIVATECO", "Acme Holdings", 90)

    assert out["success"] is True
    assert out["company_name"] == "Acme Holdings"


@network
def test_capex_live_unknown_ticker_fails():
    out = alt._fetch_capex_announcements("ZZZZ", "", 90)

    assert out["success"] is False
    assert out["reason"] == "unknown_ticker"


# ---------------------------------------------------------------------------
# get_policy_signals
# ---------------------------------------------------------------------------

def _bill(title="Semiconductor Investment Act", status="introduced"):
    return {"title": title, "current_status": status,
            "introduced_date": "", "current_status_date": "",
            "link": f"https://govtrack.us/{title}"}


def _no_congress_key(monkeypatch):
    monkeypatch.delenv("CONGRESS_API_KEY", raising=False)


def test_policy_unknown_ticker_is_a_failure(monkeypatch):
    _no_congress_key(monkeypatch)
    _fake_yfinance(monkeypatch)
    get = _RoutedGet({"govtrack.us": (200, {"objects": [_bill()]})})
    monkeypatch.setattr(requests, "get", get)

    out = alt._fetch_policy_signals("ZZZZ", "", 180)

    assert out["success"] is False
    assert out["reason"] == "unknown_ticker"
    assert get.urls == [], "queried legislation for a symbol that does not exist"


def test_policy_unmapped_sector_does_not_silently_answer_about_tech(monkeypatch):
    """The default keyword set was ['technology','semiconductor','defense'], so
    an unmapped sector got a confident semiconductor answer."""
    _no_congress_key(monkeypatch)
    get = _RoutedGet({"govtrack.us": (200, {"objects": [_bill()]})})
    monkeypatch.setattr(requests, "get", get)

    out = alt._fetch_policy_signals("XYZ", "Widget Manufacturing", 180)

    assert out["success"] is False
    assert out["reason"] == "sector_not_covered"
    assert "Widget Manufacturing" in out["error"]
    assert "Technology" in out["sectors_supported"]
    assert get.urls == []


def test_policy_ticker_without_a_sector_is_a_failure(monkeypatch):
    """yfinance has no sector for an ETF or an index; that is unjudged, not
    'Technology'."""
    _no_congress_key(monkeypatch)
    _fake_yfinance(monkeypatch, info={"longName": "SPDR S&P 500 ETF Trust"})
    monkeypatch.setattr(requests, "get", _RoutedGet({}))

    out = alt._fetch_policy_signals("SPY", "", 180)

    assert out["success"] is False
    assert out["reason"] == "sector_unresolved"
    assert "SPY" in out["error"]


def test_policy_provider_outage_is_not_an_absence_of_bills(monkeypatch):
    _no_congress_key(monkeypatch)

    def boom(*a, **k):
        raise requests.exceptions.ConnectionError("govtrack unreachable")

    monkeypatch.setattr(requests, "get", boom)

    out = alt._fetch_policy_signals("NVDA", "Technology", 180)

    assert out["success"] is False
    assert out["reason"] == "provider_unavailable"
    assert "govtrack" in out["error"].lower()
    assert out["bill_count"] is None


def test_policy_zero_bills_from_the_provider_is_not_a_neutral_climate(monkeypatch):
    """GovTrack answering 200 with nothing, for every keyword, is not a
    finding about the legislative record. It is the absence of one.

    This test asserted `signal == "neutral"` on exactly this input, reasoning
    that the provider had answered and nothing had matched. A later audit
    showed the two are not the same thing: forty bills all older than
    `lookback_days` produced a byte-identical response, and a consumer reads
    `neutral` as an affirmative claim that the docket is balanced (issue #18).
    The genuine empty is the test below.
    """
    _no_congress_key(monkeypatch)
    monkeypatch.setattr(requests, "get",
                        _RoutedGet({"govtrack.us": (200, {"objects": []})}))

    out = alt._fetch_policy_signals("NVDA", "Technology", 180)

    assert out["success"] is True
    assert out["bill_count"] == 0
    assert out["signal"] is None
    assert out["provider_rows_returned"] == 0
    assert any("returned no bill" in d for d in out["degraded"]), out["degraded"]
    assert out["keywords_searched"]


def test_policy_bills_outside_the_window_is_a_genuine_empty(monkeypatch):
    """The empty that may still be called neutral: the provider returned a
    real docket and none of it is recent enough to score."""
    _no_congress_key(monkeypatch)
    stale = [dict(_bill(f"An Old Act No {i}"),
                  introduced_date="2019-01-15",
                  current_status_date="2019-01-15")
             for i in range(4)]
    monkeypatch.setattr(requests, "get",
                        _RoutedGet({"govtrack.us": (200, {"objects": stale})}))

    out = alt._fetch_policy_signals("NVDA", "Technology", 30)

    assert out["success"] is True
    assert out["bill_count"] == 0
    assert out["signal"] == "neutral"
    assert out["provider_rows_returned"] > 0
    assert out["bills_before_lookback_filter"] == 4
    assert not any("returned no bill" in d for d in out["degraded"])


def test_policy_missing_congress_key_is_named_as_a_degradation(monkeypatch):
    _no_congress_key(monkeypatch)
    monkeypatch.setattr(requests, "get",
                        _RoutedGet({"govtrack.us": (200, {"objects": [_bill()]})}))

    out = alt._fetch_policy_signals("NVDA", "Technology", 180)

    assert out["success"] is True
    assert out["coverage"] == "partial"
    assert any("CONGRESS_API_KEY" in d for d in out["degraded"]), out["degraded"]


def test_policy_partial_keyword_failure_is_reported(monkeypatch):
    """One keyword timing out must not read as "Congress passed nothing".

    The keyword queries run concurrently now -- searching every mapped keyword
    sequentially does not fit the handler's 30s budget -- so the counter this
    fake picks its victim with is taken under a lock. Without it two threads
    can both read n=0 and the "exactly one failure" the test is about becomes
    a race.
    """
    _no_congress_key(monkeypatch)
    import threading

    calls = {"n": 0}
    lock = threading.Lock()

    def flaky(url, **k):
        with lock:
            calls["n"] += 1
            first = calls["n"] == 1
        if first:
            raise requests.exceptions.Timeout("read timeout")
        return _Response({"objects": [_bill()]}, 200)

    monkeypatch.setattr(requests, "get", flaky)

    out = alt._fetch_policy_signals("NVDA", "Technology", 180)

    assert out["success"] is True
    assert out["coverage"] == "partial"
    assert any("Timeout" in e for e in out["partial_errors"]), out["partial_errors"]


def test_policy_handler_envelope_reports_the_failure(monkeypatch):
    _no_congress_key(monkeypatch)
    _fake_yfinance(monkeypatch)

    payload = _envelope(_run(alt.AltDataServer().policy_signals({"ticker": "ZZZZ"})))

    assert payload["success"] is False
    assert payload["metadata"]["errors"]


@network
def test_policy_live_unknown_ticker_fails():
    out = alt._fetch_policy_signals("ZZZZ", "", 180)

    assert out["success"] is False
    assert out["reason"] == "unknown_ticker"


# ---------------------------------------------------------------------------
# get_government_contracts
# ---------------------------------------------------------------------------

def _usaspending(monkeypatch, *, trailing=0.0, prior=0.0, agencies=None,
                  count=0, fail=()):
    """Patch the four USASpending queries. Names in `fail` raise instead."""
    calls = []

    def obligations(company_name, start, end, award_types):
        # The two windows run concurrently, so identify by date, not by order:
        # only the trailing window ends today, and today is the fetcher's own
        # UTC day (the local day differs from it every evening).
        window = "trailing" if end == alt._utc_today().isoformat() else "prior"
        calls.append(("obligations", window))
        if window in fail:
            raise requests.exceptions.HTTPError("500 Server Error")
        return trailing if window == "trailing" else prior

    def top_agencies(*a):
        calls.append(("agencies", None))
        if "agencies" in fail:
            raise requests.exceptions.HTTPError("500 Server Error")
        return agencies or []

    def award_count(*a):
        calls.append(("count", None))
        if "count" in fail:
            raise requests.exceptions.HTTPError("500 Server Error")
        return count

    monkeypatch.setattr(alt, "_usa_obligations_total", obligations)
    monkeypatch.setattr(alt, "_usa_top_agencies", top_agencies)
    monkeypatch.setattr(alt, "_usa_award_count", award_count)
    return calls


def test_gov_unknown_ticker_is_a_failure(monkeypatch):
    _fake_yfinance(monkeypatch)
    calls = _usaspending(monkeypatch)

    out = alt._fetch_government_contracts("ZZZZ", "", 12, False)

    assert out["success"] is False
    assert out["reason"] == "unknown_ticker"
    assert out["signal"] is None, "judged a company that does not exist"
    assert calls == [], "queried USASpending for a symbol that does not exist"


def test_gov_zero_obligations_for_a_real_company_is_a_genuine_zero(monkeypatch):
    _usaspending(monkeypatch, trailing=0.0, prior=0.0, count=0)

    out = alt._fetch_government_contracts("KO", "Coca-Cola Company", 12, False)

    assert out["success"] is True
    assert out["coverage"] == "full"
    assert out["trailing_awards_usd"] == 0
    assert out["signal"] == "not_applicable"


def test_gov_trailing_query_failure_is_a_failed_lookup(monkeypatch):
    _usaspending(monkeypatch, fail=("trailing",))

    out = alt._fetch_government_contracts("LMT", "Lockheed Martin", 12, False)

    assert out["success"] is False
    assert out["coverage"] == "not_covered"
    assert out["reason"] == "provider_unavailable"
    assert "usaspending" in out["error"].lower()


def test_gov_prior_query_failure_is_partial_not_a_zero_prior(monkeypatch):
    """A failed prior fetch read as "no prior federal business", which
    manufactures a new-entrant story."""
    _usaspending(monkeypatch, trailing=45e9, count=10, fail=("prior",))

    out = alt._fetch_government_contracts("LMT", "Lockheed Martin", 12, False)

    assert out["success"] is True
    assert out["coverage"] == "partial"
    assert out["prior_period_awards_usd"] is None
    assert out["signal"] != "bullish"
    assert any("prior" in e for e in out["partial_errors"])


def test_gov_handler_envelope_reports_the_failure(monkeypatch):
    _fake_yfinance(monkeypatch)
    _usaspending(monkeypatch)

    payload = _envelope(_run(alt.AltDataServer().government_contracts(
        {"ticker": "ZZZZ"})))

    assert payload["success"] is False
    assert payload["data"]["reason"] == "unknown_ticker"


@network
def test_gov_live_unknown_ticker_fails():
    out = alt._fetch_government_contracts("ZZZZ", "", 12, False)

    assert out["success"] is False
    assert out["reason"] == "unknown_ticker"


@network
def test_gov_live_defense_prime_is_covered():
    out = alt._fetch_government_contracts("LMT", "Lockheed Martin", 12, False)

    assert out["success"] is True, out.get("error")
    assert out["coverage"] == "full"
    assert out["trailing_awards_usd"] > 0


@network
def test_policy_live_known_sector_still_returns_bills(monkeypatch):
    _no_congress_key(monkeypatch)

    out = alt._fetch_policy_signals("NVDA", "Technology", 180)

    # GovTrack going down does not make this tool wrong. It reports the outage
    # distinctly, and asserting through it would test GovTrack's uptime.
    skip_if_provider_unavailable(out, "GovTrack")
    assert out["success"] is True, out.get("error")
    assert out["bill_count"] > 0
    assert out["coverage"] == "partial"  # GovTrack only without the API key


# ---------------------------------------------------------------------------
# get_taiwan_monthly_revenue
# ---------------------------------------------------------------------------

def _finmind(monkeypatch, per_code):
    """Patch FinMind. `per_code` maps a code to (status, msg, rows)."""
    def get(url, params=None, **k):
        code = (params or {}).get("data_id")
        status, msg, rows = per_code.get(code, (200, "success", []))
        return _Response({"status": status, "msg": msg, "data": rows}, 200)

    monkeypatch.setattr(requests, "get", get)


def _rows(code_year=2026):
    return [
        {"date": "2025-08-01", "revenue_year": 2025, "revenue_month": 7,
         "revenue": 200_000_000_000},
        {"date": f"{code_year}-08-01", "revenue_year": code_year,
         "revenue_month": 7, "revenue": 300_000_000_000},
    ]


def test_taiwan_every_code_failing_is_a_failed_lookup(monkeypatch):
    monkeypatch.delenv("FINMIND_TOKEN", raising=False)
    _finmind(monkeypatch, {"9999999": (200, "success", [])})

    out = alt._fetch_taiwan_revenue_finmind(["9999999"], months=3)

    assert out["success"] is False
    assert out["coverage"] == "not_covered"
    assert "9999999" in out["error"]
    assert out["codes_failed"] == ["9999999"]


def test_taiwan_partial_failure_keeps_the_good_code_and_says_so(monkeypatch):
    monkeypatch.delenv("FINMIND_TOKEN", raising=False)
    _finmind(monkeypatch, {"2330": (200, "success", _rows()),
                           "9999999": (200, "success", [])})

    out = alt._fetch_taiwan_revenue_finmind(["2330", "9999999"], months=3)

    assert out["success"] is True
    assert out["coverage"] == "partial"
    assert out["codes_failed"] == ["9999999"]
    assert out["companies"]["2330"]["months_returned"] == 2


def test_taiwan_all_codes_ok_is_full_coverage(monkeypatch):
    monkeypatch.setenv("FINMIND_TOKEN", "t")
    _finmind(monkeypatch, {"2330": (200, "success", _rows())})

    out = alt._fetch_taiwan_revenue_finmind(["2330"], months=3)

    assert out["success"] is True
    assert out["coverage"] == "full"
    assert out["degraded"] == []


def test_taiwan_missing_token_is_named_as_a_degradation(monkeypatch):
    monkeypatch.delenv("FINMIND_TOKEN", raising=False)
    _finmind(monkeypatch, {"2330": (200, "success", _rows())})

    out = alt._fetch_taiwan_revenue_finmind(["2330"], months=3)

    assert out["success"] is True
    assert any("FINMIND_TOKEN" in d for d in out["degraded"]), out["degraded"]


def test_taiwan_rate_limit_without_a_token_names_the_token(monkeypatch):
    """FinMind's anonymous tier is what runs out of requests; the error said
    only 'status 402'."""
    monkeypatch.delenv("FINMIND_TOKEN", raising=False)
    _finmind(monkeypatch, {"2330": (402, "Requests reach the upper limit.", [])})

    out = alt._fetch_taiwan_revenue_finmind(["2330"], months=3)

    assert out["success"] is False
    assert "FINMIND_TOKEN" in out["companies"]["2330"]["error"]


def test_taiwan_handler_envelope_reports_the_failure(monkeypatch):
    monkeypatch.delenv("FINMIND_TOKEN", raising=False)
    _finmind(monkeypatch, {"9999999": (200, "success", [])})

    payload = _envelope(_run(alt.AltDataServer().taiwan_monthly_revenue(
        {"company_codes": ["9999999"], "months": 3})))

    assert payload["success"] is False
    assert payload["metadata"]["errors"]
    assert payload["data"]["companies"]["9999999"]["error"]


@network
def test_taiwan_live_tsmc_is_covered():
    out = alt._fetch_taiwan_revenue_finmind(["2330"], months=3)

    assert out["success"] is True, out.get("error")
    assert out["coverage"] == "full"
    assert out["companies"]["2330"]["months_returned"] > 0


@network
def test_taiwan_live_unknown_code_is_an_explicit_failure():
    out = alt._fetch_taiwan_revenue_finmind(["9999999"], months=3)

    assert out["success"] is False
    assert out["coverage"] == "not_covered"


def test_policy_empty_ticker_is_rejected_like_every_other_tool():
    """The other four handlers reject a missing ticker; this one sent it to the
    resolver and reported a yfinance ValueError."""
    payload = _envelope(_run(alt.AltDataServer().policy_signals({})))

    assert payload["success"] is False
    assert "ticker is required" in payload["metadata"]["errors"][0]
