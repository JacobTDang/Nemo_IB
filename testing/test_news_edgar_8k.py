"""EDGAR's current 8-K Atom feed, parsed from a made-up response."""
from __future__ import annotations

from datetime import datetime, timezone

import pytest

from news.sources import PartialFetch, SourceError, edgar_8k
from news.store import NewsStore

SINCE = datetime(2026, 12, 15, 14, 0, tzinfo=timezone.utc)

FEED = """<?xml version="1.0" encoding="ISO-8859-1" ?>
<feed xmlns="http://www.w3.org/2005/Atom">
<title>Latest Filings - Tue, 15 Dec 2026 10:20:00 EST</title>
<entry>
<title>8-K - Example Corp (0001234567) (Filer)</title>
<link rel="alternate" type="text/html" href="https://www.sec.gov/Archives/edgar/data/1234567/000123456726000123/0001234567-26-000123-index.htm"/>
<summary type="html"> &lt;b&gt;Filed:&lt;/b&gt; 2026-12-15 &lt;b&gt;AccNo:&lt;/b&gt; 0001234567-26-000123 &lt;b&gt;Size:&lt;/b&gt; 120 KB</summary>
<updated>2026-12-15T10:15:42-05:00</updated>
<category scheme="https://www.sec.gov/" label="form type" term="8-K"/>
<id>urn:tag:sec.gov,2008:accession-number=0001234567-26-000123</id>
</entry>
<entry>
<title>8-K/A - Other Holdings Inc (0000999888) (Filer)</title>
<link rel="alternate" type="text/html" href="https://www.sec.gov/Archives/edgar/data/999888/000099988826000009/0000999888-26-000009-index.htm"/>
<summary type="html"> &lt;b&gt;Filed:&lt;/b&gt; 2026-12-15 &lt;b&gt;AccNo:&lt;/b&gt; 0000999888-26-000009</summary>
<updated>2026-12-15T10:16:01-05:00</updated>
<id>urn:tag:sec.gov,2008:accession-number=0000999888-26-000009</id>
</entry>
</feed>""".encode("iso-8859-1")


@pytest.fixture(autouse=True)
def identity(monkeypatch):
    monkeypatch.setattr("news.sources.http.identity",
                        lambda: "Test Tester test@example.com")


def fetch(body, calls=None):
    def get(url, **kwargs):
        if calls is not None:
            calls.append((url, kwargs))
        return body
    return edgar_8k.fetch(SINCE, get=get)


def test_the_source_is_named_and_polled_every_minute():
    source, = edgar_8k.SOURCES
    assert (source.name, source.interval_s) == ("edgar_8k", 60)


def test_entries_map_to_raw_items():
    first, second = fetch(FEED)
    assert first.source == "edgar_8k"
    assert first.headline == "8-K - Example Corp (0001234567) (Filer)"
    assert first.source_id == \
        "urn:tag:sec.gov,2008:accession-number=0001234567-26-000123:cik=0001234567"
    assert first.url.endswith("0001234567-26-000123-index.htm")
    assert first.published_raw == "2026-12-15T10:15:42-05:00", "the zone is kept"
    assert "AccNo:" in first.body
    assert list(first.tickers) == [], "the feed carries a CIK, not a ticker"
    assert second.headline.startswith("8-K/A - Other Holdings")


def test_the_request_asks_for_8k_filings_and_carries_the_sec_identity():
    calls = []
    fetch(FEED, calls)
    url, kwargs = calls[0]
    assert url == "https://www.sec.gov/cgi-bin/browse-edgar"
    assert kwargs["params"]["type"] == "8-K"
    assert kwargs["params"]["output"] == "atom"
    assert kwargs["params"]["action"] == "getcurrent"
    assert "test@example.com" in kwargs["headers"]["User-Agent"]
    assert kwargs["headers"]["User-Agent"].startswith("Nemo news-recorder (")


def test_a_missing_sec_email_raises_naming_it(monkeypatch):
    monkeypatch.undo()
    monkeypatch.delenv("SEC_EMAIL", raising=False)
    with pytest.raises(ValueError, match="SEC_EMAIL"):
        edgar_8k.fetch(SINCE, get=lambda url, **kw: FEED)
    with pytest.raises(ValueError, match="SEC_EMAIL"):
        edgar_8k.SOURCES[0].check()


@pytest.mark.parametrize("body", [b"", b"<html>Request Rate Threshold Exceeded</html>",
                                  b"<feed xmlns='http://www.w3.org/2005/Atom'><entry>"])
def test_a_response_that_is_not_the_feed_raises(body):
    with pytest.raises(SourceError, match="edgar_8k"):
        fetch(body)


def test_an_empty_feed_is_zero_items():
    assert fetch(b"<feed xmlns='http://www.w3.org/2005/Atom'><title>t</title></feed>") == []


def test_a_title_that_does_not_fit_raises_and_keeps_the_others():
    broken = FEED.replace(b"8-K/A - Other Holdings Inc (0000999888) (Filer)",
                          b"Something else entirely")
    with pytest.raises(PartialFetch) as raised:
        fetch(broken)
    assert len(raised.value.items) == 1
    assert "title" in str(raised.value)


def test_a_form_that_is_not_an_8k_raises():
    other = FEED.replace(b"8-K/A - Other", b"10-Q - Other")
    with pytest.raises(PartialFetch, match="not an 8-K"):
        fetch(other)


def test_an_entry_without_an_id_raises():
    nameless = FEED.replace(
        b"<id>urn:tag:sec.gov,2008:accession-number=0000999888-26-000009</id>", b"")
    with pytest.raises(PartialFetch, match="id"):
        fetch(nameless)


# ------------------------------------------- one filing, several companies

JOINT_ID = "urn:tag:sec.gov,2008:accession-number=0000111111-26-000007"


def _joint_entry(company, cik):
    return (f'<entry><title>8-K - {company} ({cik}) (Filer)</title>'
            f'<link rel="alternate" type="text/html" '
            f'href="https://www.sec.gov/Archives/edgar/data/{int(cik)}/x-index.htm"/>'
            f'<updated>2026-12-15T10:15:42-05:00</updated><id>{JOINT_ID}</id></entry>')


JOINT_FEED = ('<?xml version="1.0" encoding="ISO-8859-1" ?>'
              '<feed xmlns="http://www.w3.org/2005/Atom">'
              + _joint_entry("Example Utility Co", "0000111111")
              + _joint_entry("Example Holdings Corp", "0000222222")
              + "</feed>").encode("iso-8859-1")


def test_each_company_of_a_joint_filing_is_its_own_item():
    """The feed lists a joint filing once per company, all under one accession
    number. The id must tell the companies apart."""
    first, second = fetch(JOINT_FEED)
    assert first.source_id != second.source_id
    assert first.source_id.startswith(JOINT_ID) and second.source_id.startswith(JOINT_ID)


def test_a_joint_filing_that_stays_in_the_feed_is_recorded_once(tmp_path):
    """With one id for both companies the store reads each as an edit of the
    other, on every poll. One filing became 11,104 rows in three days."""
    store = NewsStore(tmp_path / "news.db")
    store.init_schema()
    assert len(store.record(fetch(JOINT_FEED), recorded_at=SINCE)) == 2
    for _ in range(3):
        assert store.record(fetch(JOINT_FEED), recorded_at=SINCE) == []
    rows = store.items(SINCE, SINCE, SINCE, require={})
    assert [row["supersedes"] for row in rows] == [None, None]
