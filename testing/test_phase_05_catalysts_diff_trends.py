"""Phase 5: catalyst calendar, 10-K risk factor diff, Google Trends.

All tests use fixtures + mocks. No live API calls."""
import sys, os
from unittest.mock import patch, MagicMock
from datetime import datetime, timedelta

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data.catalysts import upcoming_catalysts, summarize_for_analyst
from data.risk_factor_diff import (
  diff_risk_factors, _paragraph_split, _ngrams, _jaccard, _matches_any
)


# ---- Catalyst calendar -----------------------------------------------------

# Every call pins its clock. The windows are measured from "now", and the FOMC
# table is a fixed list, so a test that reads the wall clock passes or fails
# according to the day it runs on.
_NOW = datetime(2026, 8, 1)


def test_catalysts_includes_fomc_when_in_window():
  """A future FOMC date should appear if within the days_out window."""
  fake_earnings = {
    'earningsCalendar': [
      {'date': '2026-08-01', 'epsEstimate': 1.49, 'revenueEstimate': 95_000_000_000,
       'symbol': 'AAPL', 'hour': 'amc'}
    ]
  }
  with patch.dict(os.environ, {'FINNHUB_API_KEY': 'fake'}), \
       patch('requests.get') as mock_get, \
       patch('data.catalysts._ex_dividend_yfinance', return_value=[]):
    mock_get.return_value.status_code = 200
    mock_get.return_value.json.return_value = fake_earnings
    events = upcoming_catalysts('AAPL', days_out=120, now=_NOW)

  types = {e['type'] for e in events}
  assert 'fomc' in types, f"FOMC missing from events. Got types: {types}"
  fomc_dates = [e['date'] for e in events if e['type'] == 'fomc']
  assert fomc_dates == ['2026-09-16', '2026-10-28']
  print(f"PASS: FOMC events surfaced ({len(fomc_dates)} in 120-day window)")


def test_catalysts_fomc_calendar_reaches_into_2027():
  """The table ran out on 2026-12-09, and every window opened after that day
  came back with no FOMC event and no error. From 2026-12-15 the next 120 days
  hold two meetings, both in 2027."""
  with patch.dict(os.environ, {}, clear=False), \
       patch('data.catalysts._ex_dividend_yfinance', return_value=[]):
    os.environ.pop('FINNHUB_API_KEY', None)
    events = upcoming_catalysts('AAPL', days_out=120, now=datetime(2026, 12, 15))
  fomc_dates = [e['date'] for e in events if e['type'] == 'fomc']
  assert fomc_dates == ['2027-01-27', '2027-03-17']


def test_catalysts_refuses_a_window_that_runs_past_the_fomc_calendar():
  """Past the last published meeting an empty FOMC list is not "no meetings",
  it is "not known". The call says so instead of returning the gap."""
  with patch.dict(os.environ, {}, clear=False), \
       patch('data.catalysts._ex_dividend_yfinance', return_value=[]):
    os.environ.pop('FINNHUB_API_KEY', None)
    # 2027-11-01 + 60 days is 2027-12-31, the last day the table covers; the
    # time of day does not push it over.
    now = datetime(2027, 11, 1, 18, 30)
    upcoming_catalysts('AAPL', days_out=60, now=now)
    with pytest.raises(RuntimeError, match='FOMC calendar'):
      upcoming_catalysts('AAPL', days_out=61, now=now)


def test_catalysts_includes_earnings_when_available():
  fake_earnings = {
    'earningsCalendar': [
      {'date': '2026-07-30', 'epsEstimate': 1.49, 'revenueEstimate': 95e9,
       'symbol': 'AAPL', 'hour': 'amc'}
    ]
  }
  with patch.dict(os.environ, {'FINNHUB_API_KEY': 'fake'}), \
       patch('requests.get') as mock_get, \
       patch('data.catalysts._ex_dividend_yfinance', return_value=[]):
    mock_get.return_value.status_code = 200
    mock_get.return_value.json.return_value = fake_earnings
    events = upcoming_catalysts('AAPL', days_out=120, now=_NOW)

  earnings = [e for e in events if e['type'] == 'earnings']
  assert len(earnings) == 1
  assert earnings[0]['ticker'] == 'AAPL'
  assert earnings[0]['expected_eps'] == 1.49
  print("PASS: Finnhub earnings call surfaced correctly")


def test_catalysts_sorted_chronologically():
  with patch.dict(os.environ, {'FINNHUB_API_KEY': 'fake'}), \
       patch('requests.get') as mock_get, \
       patch('data.catalysts._ex_dividend_yfinance', return_value=[]):
    mock_get.return_value.status_code = 200
    mock_get.return_value.json.return_value = {'earningsCalendar': []}
    events = upcoming_catalysts('AAPL', days_out=300, now=_NOW)
  dates = [e['date'] for e in events]
  assert dates == sorted(dates), "events not sorted chronologically"
  print(f"PASS: events sorted ({len(dates)} entries)")


def test_catalysts_no_api_key_still_returns_macro():
  """No Finnhub key should not block FOMC + macro patterns."""
  with patch.dict(os.environ, {}, clear=False), \
       patch('data.catalysts._ex_dividend_yfinance', return_value=[]):
    os.environ.pop('FINNHUB_API_KEY', None)
    events = upcoming_catalysts('AAPL', days_out=90, now=_NOW)
  # Should still have macro/FOMC entries
  assert len(events) > 0
  print(f"PASS: macro/FOMC events surface even without Finnhub key ({len(events)} events)")


def test_nfp_lands_on_first_friday():
  """NFP release is always the first Friday of the month, not day-of-month=5.
  Pre-fix the function emitted NFP on the 5th, which is a Friday only ~14% of
  the time."""
  events = upcoming_catalysts('AAPL', days_out=180, now=_NOW)
  from datetime import datetime as _dt
  nfp_events = [e for e in events
                 if 'NFP' in (e.get('description') or '') and e.get('type') == 'macro_release']
  assert nfp_events, f"expected at least one NFP event in 180-day window; got events: " \
    f"{[e.get('description') for e in events]}"
  failures = []
  for e in nfp_events:
    dt = _dt.fromisoformat(e['date'])
    if dt.weekday() != 4:  # 4 == Friday
      failures.append(f"NFP {e['date']} weekday={dt.weekday()} (not Friday)")
    if dt.day > 7:
      failures.append(f"NFP {e['date']} day={dt.day} (not first week)")
  assert not failures, "NFP date errors:\n  " + "\n  ".join(failures)
  print(f"PASS: all {len(nfp_events)} NFP events fall on first Friday "
        f"({[e['date'] for e in nfp_events]})")


def test_summarize_for_analyst_renders_compactly():
  events = [
    {'type': 'earnings', 'date': '2026-08-01', 'ticker': 'AAPL',
     'description': 'AAPL earnings', 'expected_eps': 1.49, 'hour': 'amc',
     'impact': 'company-specific'},
    {'type': 'fomc', 'date': '2026-09-16',
     'description': 'FOMC interest rate decision', 'impact': 'rate-sensitive'},
  ]
  out = summarize_for_analyst(events)
  assert 'UPCOMING CATALYSTS' in out
  assert '2026-08-01' in out
  assert 'AAPL' in out
  assert 'FOMC' in out
  print(f"PASS: analyst summary renders")


def test_summarize_for_analyst_empty():
  assert summarize_for_analyst([]) == "No catalysts in window."
  print("PASS: empty catalyst list handled")


# ---- 10-K Risk Factor diff -------------------------------------------------

PRIOR_RISK = """We face competition from established technology companies in the
consumer electronics market, including but not limited to companies with
greater resources and established customer bases.

Our supply chain depends on third-party manufacturers concentrated primarily
in Asia. Disruptions to these manufacturing operations could materially
adversely affect our business, results of operations, and financial condition.

Cybersecurity incidents could disrupt our operations and harm our reputation.
We invest substantial resources in protecting our systems and customer data,
but no security measures are guaranteed to be effective."""


CURRENT_RISK = """We face competition from established technology companies in the
consumer electronics market, including but not limited to companies with
greater resources and established customer bases.

Geopolitical tensions with China could result in tariffs, export restrictions,
or other trade barriers that disrupt our access to manufacturing capacity,
critical components, or end-market demand in mainland China.

Our supply chain depends on third-party manufacturers concentrated primarily
in Asia. Disruptions to these manufacturing operations could materially
adversely affect our business, results of operations, and financial condition,
and recent geopolitical events have amplified this concentration risk.

Cybersecurity incidents could disrupt our operations and harm our reputation.
We invest substantial resources in protecting our systems and customer data,
but no security measures are guaranteed to be effective."""


def test_paragraph_split_filters_short():
  text = "Short.\n\nThis is a longer paragraph that contains more than the minimum number of characters required to be considered a real risk factor and not noise.\n\nNo."
  paras = _paragraph_split(text, min_chars=80)
  assert len(paras) == 1
  print(f"PASS: paragraph split filters fragments below min_chars")


def test_paragraph_split_handles_varied_separators():
  """Real 10-K text uses many paragraph separators: \\n\\n, \\n  \\n,
  \\n\\t\\n, and similar. Pre-fix the splitter handled only \\n\\n,
  collapsing multiple paragraphs into one when other whitespace appeared.

  Also exercises markers WITHOUT trailing whitespace (e.g. `•RiskNoSpace`
  and `2)NumberedNoSpace`) which the marker regex must also strip — pre
  the round-2 fix `\\s+` required trailing space, so no-space markers
  survived stripping and Jaccard-mismatched against differently-formatted
  prior filings."""
  text = (
    "We face competition from established players in the consumer electronics "
    "market, including companies with greater resources and established customer bases.\n\n"
    "Our supply chain depends on third-party manufacturers concentrated primarily in Asia. "
    "Disruptions could materially adversely affect our business.\n  \n"  # spaces between newlines
    "Cybersecurity incidents could disrupt our operations and harm our reputation. "
    "We invest substantial resources in protecting our systems and customer data.\n\t\n"  # tab between newlines
    "  - Bulleted: Geopolitical tensions with China could result in tariffs, export "
    "restrictions, or other trade barriers that disrupt our access to manufacturing capacity.\n\n"
    "1. Numbered: Foreign exchange exposure could materially affect our financial results "
    "as a significant share of revenue is generated outside the United States.\n\n"
    "•RiskNoSpace: this paragraph has a bullet with no trailing space and should still have "
    "its leading marker stripped to avoid false-positive diffs across filings.\n\n"
    "2)NumberedNoSpace: this paragraph uses a numbered marker without trailing space and "
    "should also be stripped so Jaccard scoring matches across formatting variants.\n"
  )
  paras = _paragraph_split(text, min_chars=80)
  assert len(paras) == 7, \
    f"expected 7 paragraphs (5 original + 2 no-space markers); got {len(paras)}"
  for p in paras:
    # Existing markers
    assert not p.startswith('- ') and not p.startswith('* ') \
      and not p.startswith('1.') and not p.startswith('2. '), \
      f"leading marker not stripped: {p[:30]}..."
    # No-space markers (round 2)
    assert not p.startswith('•') and not p.startswith('2)'), \
      f"no-space marker not stripped: {p[:30]}..."
  # Both no-space paragraphs should now read with their content right at the
  # start (no leading punctuation).
  assert any(p.startswith('RiskNoSpace:') for p in paras), \
    "•RiskNoSpace paragraph should have its bullet stripped"
  assert any(p.startswith('NumberedNoSpace:') for p in paras), \
    "2)NumberedNoSpace paragraph should have its number stripped"
  print(f"PASS: paragraph splitter handles {len(paras)} paragraphs and strips "
        "leading markers with OR without trailing whitespace")


def test_ngrams_jaccard_self_match():
  text = "supply chain disruption manufacturing Asia"
  s = _ngrams(text, n=3)
  assert _jaccard(s, s) == 1.0
  print("PASS: ngram jaccard self-match = 1.0")


def test_diff_detects_new_risk_paragraph():
  result = diff_risk_factors(CURRENT_RISK, PRIOR_RISK)
  assert 'error' not in result
  print(f"  new={result['new_risks_count']} removed={result['removed_risks_count']} "
        f"modified={result['modified_risks_count']} delta={result['paragraph_count_delta']}")
  assert result['new_risks_count'] >= 1, \
    f"should detect new geopolitical paragraph, got {result['new_risks_count']}"
  # The newly added paragraph mentions China/geopolitical
  new_text = ' '.join(result['new_risks']).lower()
  assert 'china' in new_text or 'geopolitical' in new_text
  print(f"PASS: diff detected new geopolitical risk paragraph")


def test_diff_detects_modified_supply_chain_paragraph():
  """The fixtures are constants, so the answer is knowable -- assert it.

  This used to print PASS on >= 1 and WARN on 0, and return None either way:
  a diff that stopped detecting modifications entirely reported the same
  green as one that worked. CURRENT_RISK and PRIOR_RISK are module constants,
  so there is nothing conditional about the expected result. Measured: the
  supply-chain paragraph, with its trailing "recent geopolitical events have
  amplified this concentration risk", scores 0.694 against its prior version
  -- inside the 0.5-0.85 modified band, and the only paragraph that is.
  """
  result = diff_risk_factors(CURRENT_RISK, PRIOR_RISK)
  assert result['modified_risks_count'] == 1, (
    f"expected exactly the supply-chain paragraph to read as modified, got "
    f"{result['modified_risks_count']}: {result.get('modified_risks')}")
  modified = result['modified_risks'][0]
  assert 'supply chain' in modified['current'].lower(), (
    f"the modified paragraph is not the supply-chain one: "
    f"{modified['current'][:120]!r}")
  assert 0.5 <= modified['similarity'] <= 0.85, (
    f"similarity {modified['similarity']} is outside the modified band; at "
    f"this score the paragraph should have been classified new or unchanged")
  print(f"PASS: diff detected {result['modified_risks_count']} modified paragraph(s)")


def test_diff_detects_no_removals_when_all_kept():
  result = diff_risk_factors(CURRENT_RISK, PRIOR_RISK)
  # All 3 prior paragraphs should match to current (none removed)
  assert result['removed_risks_count'] == 0, \
    f"prior was a subset, expected 0 removed, got {result['removed_risks_count']}"
  print("PASS: no false removals when prior is subset of current")


def test_diff_handles_empty_input():
  result = diff_risk_factors("", PRIOR_RISK)
  assert 'error' in result
  result2 = diff_risk_factors(PRIOR_RISK, "")
  assert 'error' in result2
  print("PASS: empty input returns error not crash")


def test_diff_paragraph_count_delta():
  result = diff_risk_factors(CURRENT_RISK, PRIOR_RISK)
  # current has 4 paragraphs, prior has 3, delta = +1
  assert result['paragraph_count_delta'] == 1
  print("PASS: paragraph count delta is correct")


# ---- Google Trends ---------------------------------------------------------





