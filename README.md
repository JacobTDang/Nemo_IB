# Nemo_IB

![Nemo IB in 31 seconds, as a trading terminal: an agent reads NVIDIA's 10-K, 10-Q and 8-Ks, its industry, suppliers, insiders, Congress trades and Treasury yields, then one weekday of the scheduled jobs runs on its own](docs/media/nemo-ib.gif)

This project has two parts. Five MCP servers read company, market, macro, and
alternative financial data from primary sources. Scheduled jobs record what was
known on each date.

## Homelab setup

```bash
git clone https://github.com/JacobTDang/Nemo_IB.git
cd Nemo_IB
cp .env.example .env          # SEC_EMAIL, FINNHUB_API_KEY, FRED_API_KEY
docker build -t nemo-data:local .

cd deploy
NEMO_MCP_TOKEN=$(openssl rand -hex 32) docker compose --env-file ../.env up -d
```

`SEC_EMAIL` is necessary. SEC fair access rules require a real contact address
in the User-Agent header. The servers refuse to call EDGAR without one. They do
not send a placeholder.

`--env-file ../.env` is also necessary. Each service declares only the keys that
its own code reads. Compose reads those values from a `.env` file beside the
compose file. That file is `deploy/.env`, and it is not the file at the top of
the repository. Without the flag, every credential becomes empty.

That failure is loud. The servers refuse to start without a token. The `/ready`
endpoint answers `503`. The `finnhub` and `fred` servers start without their
key, but `/ready` reports the missing key, the container stays unhealthy, and
every request fails with the name of the key.

Ports publish on `127.0.0.1` unless `NEMO_BIND_ADDR` gives a different address.
A missing variable therefore fails closed. It does not expose six servers to
the local network. On a homelab, set the variable to the Tailscale address of
the machine:

```bash
NEMO_BIND_ADDR=100.x.y.z NEMO_MCP_TOKEN=... docker compose --env-file ../.env up -d
```

To build for a different architecture than the build host:

```bash
docker buildx build --platform linux/amd64 -t nemo-data:amd64 --load .
NEMO_IMAGE=nemo-data:amd64 NEMO_TARGET_ARCH=amd64 docker compose --env-file ../.env up -d
```

Each server carries a memory limit. The limits total 3.2GB for the five
servers. [`deploy/README.md`](deploy/README.md) gives the measurements behind
those numbers. It also covers what persists, log retention, authentication, and
the problems that a passing test suite does not find.

The scheduled jobs post to Discord. `NEMO_DISCORD_SIGNALS_WEBHOOK_URL` is the
#signals channel. `NEMO_DISCORD_OPS_WEBHOOK_URL` is the #ops channel. Put both
values in the repository `.env`. The compose file passes each service only the
channel that service posts to. A run that finds nothing and does not fail
posts nothing. A missing value is a failed run with exit code 75. It names the
setting. The job still keeps the rows it already recorded.

The nemo bot answers `/portfolio`, `/status`, `/orders`, `/ticker`, and
`/ask` in Discord. It needs a Discord bot. Put its token in `NEMO_DISCORD_BOT_TOKEN` and the server ID in
`NEMO_DISCORD_GUILD_ID`. `/ask` runs Claude Code on the owner's own Claude
subscription. It also needs the token from `claude setup-token` in
`CLAUDE_CODE_OAUTH_TOKEN` and an agent token for the gateway in
`NEMO_MCP_BOT_TOKEN`. [`deploy/README.md`](deploy/README.md) gives the steps.

### Registering with an MCP client

The servers use streamable HTTP with a bearer token. Register one entry, for the
gateway:

```json
{
  "nemo": { "transport": "http", "url": "http://127.0.0.1:8815/mcp/" }
}
```

The gateway serves the tools of all six servers at one URL. It sends each call
to the server that serves the tool. It holds no data-source key. If a server
does not answer, the tool list fails and names that server.

Each server also answers on its own port, 8810 to 8816, for a client that needs
one server only. [`deploy/README.md`](deploy/README.md) lists the ports.

Each entry needs `Authorization: Bearer $NEMO_MCP_TOKEN`. The trailing slash on
`/mcp/` is necessary. Without the slash, the server answers `307`. Some clients
then drop the `Authorization` header across the redirect.

The `stdio` transport also works locally. Run
`python -m tools.web_search_server.web_search` with no argument. The image
serves HTTP.

## MCP servers

Six servers ship in the image. Together they serve **111 tools**.
They declare 114: the image hides `search`, `rag_search`, and `rag_ingest`. It
contains neither SearXNG nor the RAG stack.

`testing/test_readme_counts.py` checks every count on this page against the
registry of each server. A count that drifts fails the test suite.

| Server | Tools | Reads from | Needs |
|---|---:|---|---|
| `sec` | 48 | SEC EDGAR (XBRL, filing text) | `SEC_EMAIL` |
| `financial` | 20 | yfinance, local valuation models | — |
| `finnhub` | 14 | Finnhub | `FINNHUB_API_KEY` |
| `fred` | 5 | FRED | `FRED_API_KEY` |
| `altdata` | 9 | House Clerk, Senate eFD, USAspending, GovTrack, ATS boards, FinMind | `SEC_EMAIL` |
| `quiver` | 15 | QuiverQuant web app: congress trades, WSB mentions, lobbying, gov contracts, insiders, net worth, bills, election contributions, layoffs, revolving door, gov spending, patents, 13F holdings | — |

Three more servers exist in the repository and stay out of the image. They are
`alpaca` with 6 tools that place orders, `excel` with 3 tools, and `sentry` with
19 tools that read book state. A data-source host holds no positions. It must
not be able to trade.

One rule applies to every tool. A tool never states something about a company
that it did not read. A failed fetch reports the failure. It does not report an
outage as "this filer does not disclose it". When a filer tags no value for a
concept, the tool refuses and names the concept it looked for. It supplies no
substitute.

### `sec` — 48 tools

**Statements and metrics.** `get_revenue_base` `get_annual_revenue`
`get_ebitda_margin` `get_margin_breakdown` `get_capex_pct_revenue` `get_tax_rate`
`get_depreciation` `get_historical_fcf` `get_working_capital`
`get_working_capital_trends` `get_accruals_quality` `get_operating_leases`
`get_debt_maturity_schedule` `get_sbc_series` `track_segment_growth`
`get_segment_financials` `get_geographic_revenue` `get_contracted_revenue`

**Filing text.** `extract_mda` `extract_risk_factors` `extract_forward_signals`
`extract_guidance` `extract_litigation` `extract_customer_concentration`
`extract_8k_events` `extract_proxy_compensation` `extract_governance_data`
`extract_disclosure_data` `get_disclosures_names` `diff_10k`
`get_earnings_releases` `extract_earnings_release_sentiment`

**Ownership and structure.** `get_share_count_series` `get_buyback_history`
`get_shelf_activity` `get_public_float` `get_schedule_13d_filings`
`get_fund_holdings` `compare_fund_holdings` `list_known_funds`

**Company lookup.** `get_latest_filing` `get_company_filings_history`
`get_sic_code` `find_peers_by_sic` `get_foreign_filer_profile`
`get_supply_chain` `get_patent_filings` `get_urls_content`

This server handles foreign private issuers explicitly. A request for a 10-K
against a 20-F filer returns the form that the company files. Values carry their
reporting currency. TSM reports in TWD. A P/E ratio built on a USD price and TWD
earnings is wrong by approximately 30 times.

This server declares 51 tools and serves 48. The `search` tool needs SearXNG.
The `rag_search` and `rag_ingest` tools need the RAG stack. The `search` tool is
the important one to hide. It answers a missing SearXNG with an empty result
list and no error. To advertise it would make an absent container look like a
query that matched nothing.

### `financial` — 20 tools

`get_market_data` `get_price_history` `get_options_metrics` `get_short_interest`
`get_trading_metrics` `get_industry_etfs` `get_corporate_actions`
`extract_13f_holdings` `comparable_company_analysis` `calculate_dcf`
`calculate_scenario_dcf` `calculate_wacc` `calculate_lbo`
`calculate_credit_profile` `calculate_capital_returns` `get_historical_analogue`
`backtest_signal` `analyze_exposures` `record_thesis_evolution`
`get_thesis_evolution`

The calculators refuse a structure that they cannot model. They return no
number. An LBO with more debt than purchase price cannot be financed. To say so
is better than to report the 40x MOIC that this structure produces.

### `finnhub` — 14 tools

`get_company_news` `get_market_news` `get_company_profile` `get_company_peers`
`get_basic_financials` `get_financial_statements` `get_earnings_calendar`
`get_earnings_surprises` `get_forward_estimates` `get_analyst_recommendations`
`get_analyst_rating_trend` `get_ipo_calendar` `get_insider_transactions`
`get_insider_sentiment`

### `fred` — 5 tools

`get_macro_snapshot` `get_treasury_yields` `get_credit_spreads` `get_fred_series`
`search_fred`

A spread reported beside a curve comes from that same curve. The two values
therefore always agree.

### `altdata` — 9 tools

`get_taiwan_monthly_revenue` `get_job_postings_count` `get_government_contracts`
`get_policy_signals` `get_capex_announcements` `get_congress_trades`
`get_congress_holdings` `get_congress_leaderboard` `get_congress_coverage`

This server reads congressional disclosures from a local store. It does not
fetch them for each call. A separate job parses House Clerk PTR documents and
Senate eFD filings into SQLite once. One network round trip and one PDF parse
for each filing made every answer partial.

```bash
docker compose --env-file ../.env run --rm congress-sync \
  --house 2024 2025 2026 --senate --senate-annual
docker compose --env-file ../.env run --rm congress-sync --status
```

The sync job is safe to run again and safe to schedule. It fetches nothing that
it has already parsed.

These rows are transactions and year-covering snapshots. They are **not live
positions**. A member can file up to 45 days after a trade. An annual report
arrives months after the year that it covers. Approximately one third of the
holding rows are Excepted Investment Funds, and the law does not require a filer
to itemize their contents.

The store counts a filing that arrives as a scan in `coverage`. It drops no such
filing. Amounts stay as the ranges that the filings publish, under `amount_min`
and `amount_max`. The store computes no midpoint. Only the Senate reports
holdings.

### `quiver` — 15 tools

`get_quiver_congress_trades` `get_quiver_politician_trades`
`get_quiver_wsb_sentiment` `get_quiver_lobbying` `get_quiver_gov_contracts`
`get_quiver_ticker_snapshot` `get_quiver_insider_trades`
`get_quiver_congress_net_worth` `get_quiver_bills`
`get_quiver_election_contributions` `get_quiver_layoffs`
`get_quiver_revolving_door` `get_quiver_gov_spending`
`get_quiver_patent_search` `get_quiver_fund_holdings`

These read what quiverquant.com serves anonymous visitors: the congress-trading
dashboard, per-politician pages, the WallStreetBets dashboard, lobbying filings,
contract awards, the insider-trading dashboard, the legislation index, the
election-contributions dashboard, the layoffs and revolving-door dashboards, the
government-spending feed, the patent search, the 13F filers, and the site's
per-ticker JSON endpoints (price, insider trades, institutional holdings,
analyst forecast, ETF holders).

What one fetch yields, measured:

| Dataset | Rows | Notes |
|---|---|---|
| Bills | 32,887 | 118th and 119th Congress, title index only |
| Insider trades | ~1,800 | union of two embedded 1,000-row lists |
| Layoffs | 2,000 notices | 157,614 workers, 525 ticker-mapped, ~9 months |
| Revolving door | 1,500 registrations | ~3 weeks of filings, quarter named per row |
| Congress net worth | 494 | ranked, estimated from disclosures |
| Gov spending | 500 transactions | one month, $1.76B, every row ticker-tagged |
| Congress trades | ~300 | most recent, embedded |
| Lobbying | 100 filings + 200 spenders | |
| Gov contracts | 100 awards | |
| Election contributions | 200 | 100 PAC + 100 employee, 2026 cycle |
| WSB mentions | 596 tickers | 30-day series, dated 2025-02-21 |
| Patents | 100 per search | title/abstract match over recent grants |
| 13F filers | 100 | one fund's positions per call |
| Per-politician history | full | e.g. 212 for Pelosi |

Four of those dashboards render their tables in the browser, so the rows are
not in the HTML — they ship in a JSON script block, in a Plotly treemap, or
behind a POST-only search form. Those are where the data actually is, and the
client reads it from there rather than declaring the page empty.

Layoffs are state WARN notices, not a company's own announcement, and the link
from employer to ticker is Quiver's fuzzy match: every row carries its match
quality, and about 1,475 of 2,000 rows are unmatched and have no ticker at all.
Treating a fuzzy row as a company fact would attribute layoffs to the wrong
employer.

Insider trades come from two arrays on the dashboard — the latest filings and
the month's largest — which overlap by about 165 rows. The tool returns their
union and names which list each row came from. Two of those rows carry a
transaction date after the filing date; they are kept but flagged
`date_anomaly` and kept out of the reported date range.

Election contributions are also two lists, and deliberately not added together:
a company's PAC and its employees file separately, so a company can appear in
both and every row names which one it is. Each row carries the total and its
Democratic/Republican split as a number, which is what makes the lean
filterable.

There is no contracted API behind this. Each page is fetched and parsed, and a
parsed page is cached for fifteen minutes. A page that changes shape reports
reason=parse_failed rather than an empty answer, and a request that could not be
made at all reports success false with a machine-readable reason instead of a
zero.

Every response also says how complete it is, in the envelope and not only inside
the data. `coverage: full` is a page that holds the whole set for the question —
a politician's disclosed history, the bill index, all 494 members, one fund's
13F positions. `coverage: partial` is a surface that publishes a window: the
latest ~300 congressional trades, the latest 100 contract awards, the top donors
of a cycle still in progress, a 2,000-row slice of state layoff notices, the
last month of federal transactions, the first 100 patent matches. A quiet ticker
can fall outside such a window, and the field says so rather than letting an
empty result look like an answer.

A 13F position is a quarterly snapshot filed up to 45 days after the quarter
ends, so fund holdings are stale by construction and say nothing about trades
since; short positions are not disclosed at all, and the estimated amount bought
is derived from share change rather than reported. A patent is a filing rather
than a product.

Anonymous requests are rate limited at the edge, and the window is unpublished.
Requests are therefore spaced, and a 429 is retried once before it is reported,
so a loop over tickers slows down instead of returning a wrong answer. A ticker
Quiver does not cover reports reason=unknown_ticker; it is never handed back as
six empty sections.

The datasets overlap with the congressional store above, from a different source
and with a different lag. Members file up to 45 days after a trade, so a
transaction's filed date trails the date it names. The WSB mention series
carries data_horizon, the last date Quiver's Reddit scrape covers: it is dated
cross-sectional sentiment, not live chatter. One section of the ticker snapshot,
bulls and bears, needs QUIVER_SESSION_COOKIE and degrades by name in
degraded_sections without it.

## Automation

The jobs run the same image on a schedule. Every job is a batch job under the
`sync` profile. Therefore `docker compose up` starts none of them. A batch job
with `restart: unless-stopped` becomes a loop.

`news-recorder` is the one exception. It is not a job. It runs all the time. See
[The news record](#the-news-record).

```bash
cd deploy
docker compose --env-file ../.env run --rm research-daily --bootstrap   # first four nights
docker compose --env-file ../.env run --rm research-daily               # every night after
```

| Job | Does | When |
|---|---|---|
| `research-daily` | one session of prices per name, screens the universe, snapshots consensus, records short interest | `30 22 * * 1-5` |
| `research-scan` | ranks candidates net of trading cost and borrow, files the intended orders | `0 23 * * 1-5` |
| `research-copy` | records decisions for congressional stock purchases when the settings flag is on | `30 12 * * 1-5` |
| `research-quiver` | records QuiverQuant's congressional, insider, layoff, contract, spending and lobbying feeds, and three weekly lists | `30 6 * * *` |
| `research-watch` | sweeps EDGAR for Schedule 13D stakes taken in a company | `*/20 13-23 * * 1-5` |
| `research-score` | scores filed orders whose holding period has closed | `0 7 * * 6` |
| `research-announce` | earnings dates and the hour they landed, from Item 2.02 filings | `0 9 * * 6` |
| `research-seed` | reconstructs the quarters of consensus the vendor still serves | `0 8 1 * *` |
| `research-status` | reads the run log and the book, prints one screen, exits 1 when a job needs attention | `0 12 * * 1-5` |
| `congress-sync` | ingests congressional disclosures for the `altdata` server | `0 6 * * *` |

The scan has no default borrow rate. It refuses every short position that it
cannot price. It charges no short position nothing, because a short charged
nothing outranks every name that paid. Load rates with
`python -m research.borrow`, or declare one flat rate with
`research-scan --borrow-rate 0.03`. Until then the book holds long positions
only, and the scan reports that. [`deploy/README.md`](deploy/README.md) gives
the arithmetic.

`research-daily` also records FINRA's consolidated short interest, twice a
month, on the settlement dates FINRA publishes. It is a crowding count, not a
borrow rate, and the two are separate tables on purpose. A count says how many
shares are sold short and how many days of volume it would take to cover them.
It says nothing about what a lender charges to hold the position, so it does
not lift the refusal above. A name can be heavily shorted and cheap to borrow,
or barely shorted and expensive, and a store that read one as the other would
rank the most crowded trade as the cheapest short on the book. Load history with
`python -m research.short_interest --settlement 2026-10-30 --backfill
2026-11-11`, where the second date is the day FINRA published it: the module
refuses to infer that date, because a row stamped earlier than it was knowable
is lookahead.

Every job exits non-zero when a stage fails. The exit code is the only way that
a scheduler learns about the failure. Every job exits zero when it finds
nothing. Most nights it will find nothing. An alert on an empty night teaches
the operator to ignore the alert that matters.

The cron lines are in [`deploy/README.md`](deploy/README.md).
`testing/test_readme_counts.py` checks them against the compose file.

Each cron line appends its output to a log file in `/srv/nemo/logs`. When a
line fails, it prints the end of its log, and cron mails that output. Cron
cannot send mail on a host that has no mail transfer agent. A stock Ubuntu
cloud image has none. [`deploy/README.md`](deploy/README.md) gives the steps
to set up mail and to rotate the logs.

`research-status` shows the last run of every job, its state, and the open
book. It reads the store and writes nothing. It exits 1 when a job crashed,
failed, or is stale. Therefore cron can run it as a check. The `--json` flag
prints the same report for scripts.

```bash
docker compose --env-file ../.env run --rm research-status
```

### The `nemo` command

`nemo` answers "is this thing working" from a terminal. It needs one package,
python-dotenv, and nothing else outside the standard library. Install it into
the virtual environment once, from the repository root.

```bash
pip install python-dotenv==1.2.1
pip install --no-deps -e .
```

The `--no-deps` flag is necessary. Without it, pip installs every dependency of
the servers, torch included, which is several gigabytes.

| Command | Does |
|---|---|
| `nemo status` | prints the same screen as `research-status`, and exits 1 when a job needs attention |
| `nemo services` | prints every container, and exits 1 when a server is not running and healthy |
| `nemo logs <service>` | prints the last 200 lines of one service, and follows the log with `-f` |
| `nemo monitor` | prints the status screen and the services table on a loop |

`nemo --monitor` is the same command as `nemo monitor`. It refreshes every 30
seconds until Ctrl-C. The `--every` flag sets a different interval. A refresh
that fails prints the reason in place, and the next refresh runs.

`nemo status` reads the store in this process when `NEMO_PIT_DB` names a
readable file. Otherwise it runs `research-status` in a container, and it says
so on the error stream before it prints. The homelab keeps the store in a
volume that the host user cannot open, so the container is the only reader
there. The `--via local` and `--via docker` flags force one source.

`nemo services` asks compose for every container, and not only for the running
ones. A batch job that exited is on the table. A server with no container at
all is on the table as well, because a missing container is the fact that the
operator needs.

`nemo` finds the compose file from its own location, and not from the working
directory. Therefore it works from any subdirectory.
`python -m research.cli` runs the same command without the install.

The scan ranks on one earnings surprise. The constant SIGNAL_VARIANT in
`research/scanner.py` names it, and the scan ships with `ts`. The environment
does not set it. The `ts` variant
computes the surprise from the XBRL financials. The `ts_release` variant reads
diluted EPS from the 8-K earnings release on the day that it is filed. The
`ts_release_long_lag` variant uses that same release-timed surprise. It trades
only when the issuer's usual release-to-10-Q lag over the last four quarters is
7 calendar days or more. The `cs`
variant uses the recorded consensus. Every paper order records the variant that
produced it.

A replay over one year compared `ts` and `ts_release` on the same prints. The
release-timed entry earned 61 bps more per trade. The gain comes from prints
where the XBRL filing arrived a week or more after the release.
[`docs/replay_2026-09-03_release_timing.md`](docs/replay_2026-09-03_release_timing.md)
gives the numbers and the caveats.

The universe screen keeps one line per issuer. When two tickers share a CIK,
the more liquid line stays. The other line is excluded, and the record names
the line that stayed. A preferred, warrant, unit, or right is excluded by its
ticker suffix.

The paper book has two limits. No position is larger than 5% of the gross
target. Each night, before it decides, the scan records what the book is
worth. Closed trades count at their net, and open trades count at the last
close. When the book is 10% of the gross target below its peak, a switch trips.
A tripped switch stops the scan from filing orders until a person resets it
with a reason:

```bash
docker compose --env-file ../.env run --rm --entrypoint python research-scan \
  -m research.risk --reset --reason "why it is safe to trade again"
```

The switch does not reset itself when the book recovers. `nemo status` shows
the switch and the gate on every screen.

The gate is the test before real money. It needs 200 forward trades with fills
that a broker measured, a mean net above zero, and a t-statistic above the
threshold for six variants. The weekly score records the gate. The gate cannot
pass on modeled costs, so it reports "not passed" until measured fills exist.

The `research-fills` job measures those fills with an Alpaca paper account. It
sends each filed order to the opening auction of its session and records what
filled. Its report compares each fill with the open that the scoring assumes.
The same job also sends the congressional copy book's accepted purchases to
the same paper account. Copy fills land in `copy_fill` and never enter the
earnings gate or risk book. When `NEMO_COPY_TRADING` is off, the job sends no
new copy entry, but it still exits copy positions already held. The job runs
from its own image, because it can place orders. The data image cannot place
orders. Paper fills show the quoted spread at the open. They do not show the
price impact of the order.

### Congressional purchase decisions

The `research-copy` job records a separate paper book. The job is off by
default. When it is off, it writes no run row. The status screen shows `off`
and raises no alert for this job.

When it is on, the job reads the stock purchases that Nemo parsed in the last
7 days. It includes all members of the household. The job uses only filings
that Nemo parsed before the decision time. Each transaction gets one
`copy_order` row.
The row keeps the disclosed amount band, source dates, parse time, decision
time, and acceptance or rejection reason. All times are UTC.

The eligible universe supplies the issuer CIK. The job removes ticker
separators before comparison. Thus `BRK.B` can match `BRK-B`. The job permits
one open position per issuer. It rejects another purchase of that issuer in
the same run. An accepted decision uses one book slot until its hold period
ends, even before a fill exists.

The job rejects a purchase without a ticker, below the amount floor, or from
a member outside the list. It also rejects an old trade, an ineligible ticker,
an issuer already held, a duplicate issuer, or a purchase when the book is full.
The job measures trade age from the transaction date to the UTC parse date.
A missing House sync or a House sync older than three days fails the run.
A current sync without new purchases records an `ok` run.

The intended session is the first session on or after the decision date.
The scanner supplies the calendar. That calendar includes weekdays but does
not exclude exchange holidays. The hold period uses the same calendar.
The job records the dollar target. It sends no order. The `research-fills`
job sends the copy book's orders to the paper account and holds each entry
for `NEMO_COPY_HOLD_DAYS` sessions.

These settings go in the deployment environment file. Empty values use the
code defaults. Invalid values stop the job and identify the setting.

| Setting | Default | Meaning |
|---|---|---|
| `NEMO_COPY_TRADING` | `off` | Accepts only `on` or `off`, in any letter case. An unset value means `off`. |
| `NEMO_COPY_MIN_AMOUNT` | `15001` | Minimum disclosed amount floor in dollars. Accepts a nonnegative integer. |
| `NEMO_COPY_DOLLARS` | `5000` | Dollar target per trade. Accepts a positive integer. |
| `NEMO_COPY_HOLD_DAYS` | `20` | Sessions after the intended session before the position releases its book slot. Accepts a positive integer. |
| `NEMO_COPY_MAX_OPEN` | `10` | Maximum open copy positions. Accepts a positive integer. |
| `NEMO_COPY_MAX_TRADE_AGE_DAYS` | `45` | Maximum calendar days from the trade to the parse date. Accepts a nonnegative integer. |
| `NEMO_COPY_MEMBERS` | empty | Comma-separated full member names. Comparison ignores letter case. Empty means all members. |

### The record

`research-daily` writes one SQLite file on the `research-data` volume. Money
cannot buy back some of what that file holds. What analysts expected last
Tuesday is unrecoverable by Thursday. A company that delisted in March is gone
from the vendor by June. The vendor serves four quarters of consensus however
many quarters you request. Back up this file like a database that matters.

```
daily_bar          as-traded OHLCV, never overwritten
bar_revision       where a vendor's later disagreement goes, so the original
                   stands and the disagreement is still on the record
corporate_action   splits and dividends, dated to their own ex-date
universe_snapshot  who was eligible each day, and why the rest were not
consensus_snapshot what the street expected, and what the vendor reported
announcement       fiscal identity, the date the market learned, and whether it
                   landed before the open or after the close
borrow_rate        what it cost to be short, per name, as somebody quoted it
short_interest     how many shares were short on each settlement date, and
                   how many days of volume that would take to buy back
short_interest_revision
                   where FINRA's later count goes, so the first one stands
paper_order        decisions, with the session they were for and no fill price
copy_order         congressional purchase decisions, including rejection reasons
activist_filing    13D events with four timestamps, latency derived at read
book_equity        what the paper book was worth each night, and the limit
risk_event         each time the drawdown switch tripped or a person reset it
gate_check         the go/no-go gate as each weekly score found it
paper_fill         each earnings-book order sent to the paper broker, and what it filled
copy_fill          each copy-book order sent to the paper broker, and what it filled
run_log            every run, so a day the job did not run is visible
```

The record is append-only. Every row carries the date that it describes and the
time when the recorder wrote it. Every reader filters on both fields. That
filter is what stops a value learned today from becoming visible to a question
about last month.

The store keeps prices as the stock printed them. `auto_adjust=False` does not
mean unadjusted. It returns split-adjusted prices. The NVDA close for
2024-06-07 arrives as 120.89 against a real print of 1208.88. The recorder
converts the price back on the way in.

A reader rebuilds the adjustment from the corporate actions that the reader
could have known. Therefore a split announced in June cannot change what a May
reader computed.

### The news record

`news-recorder` runs all the time and keeps a second SQLite file, `news.db`, on
the `research-data` volume. The file holds headlines. Each headline carries the
time that the recorder first saw it.

The recorder polls five sources:

| Source | Reads | Every |
|---|---|---|
| `finnhub_general` | Finnhub general market news | 60 seconds |
| `rss:fed-press` | Federal Reserve press releases | 60 seconds |
| `rss:whitehouse-briefing` | White House briefings and statements | 60 seconds |
| `edgar_8k` | the EDGAR list of new 8-K filings | 60 seconds |
| `gdelt` | GDELT news on four fixed topics | 15 minutes |

The Treasury press feed does not answer, so the recorder does not poll it. A
feed that does not answer is not a source.

```
news_item   one row per headline: the source, the headline, the link, the time
            that the source published it (when it gives one), and the time
            that the recorder recorded it
news_label  one row per label: an impact (high, medium, low or unlabelled), the
            markets it can move, the classifier and its version, when it was
            made, whether it is live, and the error when the label failed
run_log     one row per poll, with the error text when the poll failed
```

The record is append-only. A trigger refuses every `UPDATE` and `DELETE`. A
source can change a headline later. The change becomes a new row that names the
row it replaces.

A reader gives a time, `known_at`. The reader sees only the rows that the
recorder wrote at or before that time. A time that the source published is
never a filter, because a source can publish an old item late.

A quiet hour and a dead source look the same in a list of headlines. Therefore
the poll log decides. A source has a gap when the time without a successful poll
is longer than two of its intervals plus 30 seconds. The time starts at the end
of one successful poll and stops at the end of the next one. A source covers a
span when it has no gap in the span. A read that requires a source with a gap
raises `NoRecord`. It never returns an empty list.

The container is `healthy` while every required source has a successful poll in
its last three intervals. `gdelt` is the one optional source. A reader can do
without it, and GDELT can refuse all requests from one address for hours. While
only `gdelt` is stale, the container stays `healthy`, the health check prints
`degraded` to the Docker health result (`docker inspect`, not `docker logs`), and
`news-api` answers `degraded` (see below). `nemo services` shows the container
with the servers.

A poll that fails is data. The recorder writes it to `run_log` and prints it. A
source that fails three polls in a row posts one card to the #ops channel. The
first good poll after that posts one more card. A poll that cannot read part of
a response still keeps the entries that it could read, and the poll counts as
failed.

When a GDELT poll gets HTTP 429 and no query gets an answer, the recorder waits
before it asks again. A single time-out or 5xx among the 429 answers does not
change this. The wait is 15 minutes, then 30, 60 and 120, and at most 240
minutes. The recorder still makes one `run_log` row for each poll. A poll that
it skips is a failed poll, and its error text says `skipped`. A poll that GDELT
does not refuse sets the wait back to 15 minutes. GDELT that stays down posts
one card to #ops, and not one card for each poll.

The recorder refuses to start when `SEC_EMAIL`, `FINNHUB_API_KEY` or
`NEMO_DISCORD_OPS_WEBHOOK_URL` is empty, or when a setting that the classifier
needs is empty. A worker that dies of any other error
stops the container, and `restart: unless-stopped` starts it again.

`NEWS_CLASSIFIER` in `.env` sets what writes the labels:

| Value | Labels | Needs |
|---|---|---|
| `groq` (the default) | Through Groq | `GROQ_API_KEY` |
| `openrouter` | Through one free OpenRouter model | `OPENROUTER_API_KEY` and `NEWS_OPENROUTER_MODEL` |
| `off` | None. The recorder records headlines only | No key |

Any other value refuses to start. To run without a key, set `off`. A key that is
missing never switches the classifier off, and one service never replaces the
other. `news-api` reads the same setting and puts it in its answers as
`classifier`, so an empty label feed is not read as quiet news. Both services get
the setting from the same `.env` line, so recreate both after a change:

```bash
cd deploy
docker compose --env-file ../.env up -d --force-recreate news-recorder news-api
```

```bash
cd deploy
docker compose --env-file ../.env up -d news-recorder
docker compose --env-file ../.env logs --tail 50 news-recorder
```

`NEWS_OPENROUTER_MODEL` must end in `:free`. The recorder refuses to start with
any other model, and it has no default model. OpenRouter lets one account make 20
requests a minute to free models. The daily limit is 1,000 requests, or 50 when
the account has bought less than 10 credits. All programs that use the account
share these limits. Therefore the recorder sends at most 12 requests a minute and
850 a day. Second attempts are in these numbers. Old items and `gdelt` items
together get at most 300 of the 850. An old item is one that has waited for more
than ten minutes. When the requests of the day are used, the recorder posts to the
#ops channel and writes no label until 00:00 UTC. The items stay in the queue.

The recorder labels every new headline. The classifier reads the headline
and returns an impact and the markets that the headline can move. A bad reply is
tried once more. After a second bad reply the item is `unlabelled` and leaves the
queue. It is never `low`. When the service refuses the
request (a bad key, a quota, an outage), the recorder writes no label, keeps the
item queued, waits, tries again, and posts to the #ops channel after the third refusal in a
row. Five rejected requests in a row, for example when the service removes the model,
are a refusal too. An item that fails four times while the service answers other
items is also `unlabelled`. Items from the last ten minutes go first, and those of
`gdelt` come after those of the other sources. Thus a fresh headline is not held
behind a burst. The recorder logs the queue depth
once a minute.

`news-api` serves the record on port 8817 with its own token, `NEMO_NEWS_TOKEN`.
It is read-only. Every answer from an endpoint carries `known_at`, Nemo's own
clock. A request
names the sources it cannot do without. When one of them has a gap in the span,
the answer is a 409 with the gap. It is never an empty list.
[`deploy/README.md`](deploy/README.md) lists the endpoints.

`GET /health` needs no token and has three answers:

| Answer | Meaning |
|---|---|
| 200 `ok` | Every source has a successful poll in its last three intervals |
| 200 `degraded` | Only an optional source (`gdelt`) is stale. The answer has a `stale` list that names it |
| 503 `stale` | A required source is stale. The `stale` list names every stale source |

The recorder cannot fetch a past hour. The record starts on the day that the
recorder starts. `research-backup` copies `news.db` every night, with `pit.db`.

## Tests

```bash
SKIP_NETWORK_TESTS=1 pytest testing/          # offline: no credentials, no network
NEMO_REQUIRE_SERVICES=1 pytest testing/       # everything gated must actually run
```

The offline run needs no credentials and no network. It must never fail. The
strict run turns a skipped gate into a failure, because a gate that cannot fail
is not a gate.

GitHub Actions runs the offline run on every pull request and on every push to
`main`. The `main` branch accepts a merge only after that run passes.

The deploy gate is `testing/test_http_transport.py`. It completes a real MCP
handshake and one live tool call against each server. A health check proves only
that the port is bound. A server whose MCP layer failed to start still answers
one.
