"""RSS and Atom feeds: the Federal Reserve and the White House.

Parsed from bytes with lxml, so a byte order mark (the Fed's feed has one) is
handled, and with entities and network access off. Fixtures are made up in the
shape of the feeds that answered on 2026-12-15.
"""
from __future__ import annotations

from datetime import datetime, timezone

import pytest
import yaml

from news.sources import PartialFetch, SourceError, rss

SINCE = datetime(2026, 12, 15, 14, 0, tzinfo=timezone.utc)

FED = "﻿".encode("utf-8") + b"""<?xml version="1.0" encoding="utf-8" ?>
<rss version="2.0"><channel>
<title>FRB: Press Release - All Releases</title>
<item>
  <title>Federal Reserve issues FOMC statement</title>
  <link>https://www.federalreserve.gov/newsevents/pressreleases/monetary20261216a.htm</link>
  <guid>https://www.federalreserve.gov/newsevents/pressreleases/monetary20261216a.htm</guid>
  <description><![CDATA[Recent indicators suggest that economic activity has been expanding.]]></description>
  <category>Monetary Policy</category>
  <pubDate>Wed, 16 Dec 2026 19:00:00 GMT</pubDate>
</item>
<item>
  <title>Board announces approval of application</title>
  <link>https://www.federalreserve.gov/newsevents/pressreleases/orders20261211a.htm</link>
  <pubDate>Fri, 11 Dec 2026 16:00:00 GMT</pubDate>
</item>
</channel></rss>"""

WHITE_HOUSE = b"""<?xml version="1.0" encoding="UTF-8"?>
<rss version="2.0" xmlns:dc="http://purl.org/dc/elements/1.1/"
     xmlns:content="http://purl.org/rss/1.0/modules/content/">
<channel><title>Briefings &amp; Statements</title>
<item>
  <title>Joint Statement on an Agreement</title>
  <link>https://www.whitehouse.gov/briefings-statements/2026/12/joint-statement/</link>
  <dc:creator>The White House</dc:creator>
  <pubDate>Mon, 14 Dec 2026 20:56:23 +0000</pubDate>
  <guid isPermaLink="false">https://www.whitehouse.gov/?p=56303</guid>
  <description><![CDATA[<p>On December 14, 2026, in Doral, Florida.</p>]]></description>
  <content:encoded><![CDATA[<div>long text</div>]]></content:encoded>
</item></channel></rss>"""

ATOM = b"""<?xml version="1.0" encoding="utf-8"?>
<feed xmlns="http://www.w3.org/2005/Atom">
  <title>Example</title>
  <entry>
    <title>Tariff schedule updated</title>
    <link rel="alternate" href="https://example.gov/tariff"/>
    <link rel="self" href="https://example.gov/tariff.atom"/>
    <id>urn:uuid:1111</id>
    <updated>2026-12-15T09:30:00-05:00</updated>
    <summary>The schedule changed.</summary>
  </entry>
</feed>"""


@pytest.fixture(autouse=True)
def identity(monkeypatch):
    monkeypatch.setattr("news.sources.http.identity", lambda: "Test Tester test@example.com")


def fetch(feed, body, calls=None):
    def get(url, **kwargs):
        if calls is not None:
            calls.append((url, kwargs))
        return body
    return rss.fetch(SINCE, feed=feed, get=get)


FED_FEED = next(f for f in rss.FEEDS if f.slug == "fed-press")
WH_FEED = next(f for f in rss.FEEDS if f.slug == "whitehouse-briefing")


# ------------------------------------------------------------------ the list

def test_each_feed_is_its_own_source_named_by_slug():
    names = {s.name: s.interval_s for s in rss.SOURCES}
    assert names == {"rss:fed-press": 60, "rss:whitehouse-briefing": 60}


def test_slugs_and_urls_are_unique():
    assert len({f.slug for f in rss.FEEDS}) == len(rss.FEEDS)
    assert len({f.url for f in rss.FEEDS}) == len(rss.FEEDS)


def test_the_fed_feed_is_the_one_the_daemon_config_names():
    with open("daemons/rss_feeds.yaml", encoding="utf-8") as handle:
        configured = {f["name"]: f["url"] for f in yaml.safe_load(handle)["feeds"]}
    assert FED_FEED.url == configured["Federal Reserve press releases"]


def test_no_sec_feed_is_here():
    """The 8-K feed is `edgar_8k`."""
    assert not any("sec.gov" in f.url for f in rss.FEEDS)


# ------------------------------------------------------------------- parsing

def test_an_rss_feed_with_a_byte_order_mark_parses():
    items = fetch(FED_FEED, FED)
    assert [i.headline for i in items] == [
        "Federal Reserve issues FOMC statement",
        "Board announces approval of application"]
    first = items[0]
    assert first.source == "rss:fed-press"
    assert first.source_id == first.url
    assert first.published_raw == "Wed, 16 Dec 2026 19:00:00 GMT"
    assert first.body.startswith("Recent indicators")
    assert items[1].source_id == items[1].url, "no guid falls back to the link"
    assert items[1].body is None


def test_a_white_house_item_keeps_its_guid_and_html_description():
    item, = fetch(WH_FEED, WHITE_HOUSE)
    assert item.source == "rss:whitehouse-briefing"
    assert item.source_id == "https://www.whitehouse.gov/?p=56303"
    assert item.published_raw == "Mon, 14 Dec 2026 20:56:23 +0000"
    assert "<p>" in item.body


def test_an_atom_feed_parses():
    item, = fetch(WH_FEED, ATOM)
    assert item.headline == "Tariff schedule updated"
    assert item.url == "https://example.gov/tariff"
    assert item.source_id == "urn:uuid:1111"
    assert item.published_raw == "2026-12-15T09:30:00-05:00"
    assert item.body == "The schedule changed."


def test_a_feed_with_no_items_is_zero_items():
    assert fetch(FED_FEED, b'<rss version="2.0"><channel><title>x</title></channel></rss>') == []


@pytest.mark.parametrize("body", [b"", b"not xml at all", b"<rss><channel>",
                                  b"<html><body>Page not found</body></html>"])
def test_a_body_that_is_not_a_feed_raises(body):
    with pytest.raises(SourceError, match="rss:fed-press"):
        fetch(FED_FEED, body)


def test_an_entry_without_a_title_raises_and_keeps_the_others():
    body = b"""<rss version="2.0"><channel>
      <item><title>Good</title><link>https://e.com/1</link></item>
      <item><link>https://e.com/2</link></item>
      <item><title>   </title></item>
      <item><title>Also good</title><link>https://e.com/4</link></item>
    </channel></rss>"""
    with pytest.raises(PartialFetch) as raised:
        fetch(FED_FEED, body)
    assert [i.headline for i in raised.value.items] == ["Good", "Also good"]
    assert "2 of 4" in str(raised.value)


def test_external_entities_are_not_resolved(tmp_path):
    secret = tmp_path / "secret.txt"
    secret.write_text("TOP-SECRET-CONTENT")
    body = (f'<?xml version="1.0"?><!DOCTYPE r [<!ENTITY x SYSTEM "file://{secret}">]>'
            f'<rss version="2.0"><channel><item><title>&x;</title>'
            f'<link>https://e.com</link></item></channel></rss>').encode()
    try:
        items = fetch(FED_FEED, body)
    except SourceError:
        return
    assert all("TOP-SECRET-CONTENT" not in (i.headline + (i.body or "")) for i in items)


def test_the_request_names_the_feed_and_carries_a_contact():
    calls = []
    fetch(FED_FEED, FED, calls)
    url, kwargs = calls[0]
    assert url == FED_FEED.url
    assert "test@example.com" in kwargs["headers"]["User-Agent"]


def test_a_failed_request_propagates():
    def get(url, **kwargs):
        raise SourceError("whitehouse.gov/briefings-statements/feed/: HTTP 404")

    with pytest.raises(SourceError, match="404"):
        rss.fetch(SINCE, feed=WH_FEED, get=get)
