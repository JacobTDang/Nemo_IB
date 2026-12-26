# Running the data-source servers

Stateless by design. A request comes in, a response goes out, and nothing
survives the container.

## What persists and what does not

The servers keep nothing. The scheduled jobs keep everything. Two paths are
written at runtime by the servers:

| Path | What writes it | Growth |
|---|---|---|
| `/root/.edgar` | edgartools' filing cache | **2MB after a single filing**, unbounded across tickers |
| `/app/db_cache` | tool cache and session schema | slow, but unbounded |

Both are mounted as size-capped tmpfs, so they live in RAM, cannot grow past
their cap, and are freed when the container exits.

Two paths are deliberately **not** disposable, and both belong to the scheduled
jobs rather than to the servers.

`/app/data/congress.db` on the named volume `congress-data`, because rebuilding
it means re-fetching and re-parsing thousands of PDFs from the House Clerk --
slow, and rude to a public service.

`/app/data/pit.db` on `research-data`, which is the one thing here that cannot
be rebuilt at any price. Filings can be re-read from EDGAR at the cost of time;
what analysts expected on a past Tuesday cannot be recovered by Thursday, and
the vendor serves four quarters of consensus history however many are asked
for. See [The scheduled jobs](#the-scheduled-jobs).

`/app/data/news.db`, also on `research-data`, written by the always-on
`news-recorder`. It records headlines forward in time, each with the moment it
was recorded. A past hour cannot be recorded afterwards, so it cannot be rebuilt
either. See [The news recorder](#the-news-recorder).

Putting any of them in the tmpfs above would make its pipeline unusable, since every
restart would begin from nothing. Measured with the mounts in place: the image
layer stays untouched apart from the `/etc/resolv.conf` and `/etc/hosts` that
Docker manages itself.

The trade is that a cold container re-fetches filings from SEC. The in-process
throttle keeps that inside SEC's fair-access ceiling, and the cache still works
normally for the life of a session — it just does not outlive it.

## Registering with an MCP client

The servers speak streamable HTTP, so a client connects to them rather than
spawning them. Bring the stack up first, from `deploy/` — every command on this
page runs from there:

```bash
docker compose --env-file ../.env up -d
```

**`--env-file ../.env` is not optional.** Compose interpolates `${VAR}` from the
shell and from the `.env` beside the compose file — never from an `env_file:`
entry, and never from `../.env` on its own. Every service now names the keys it
gets instead of taking the whole file (see [Secrets](#secrets)), so without the
flag those names resolve to empty and the servers come up with no credentials
and no token. They say so — `/ready` answers 503 and `resolve_auth_token`
refuses to start — but the flag is what stops it happening.

Then point the client at the gateway, with `Authorization: Bearer $NEMO_MCP_TOKEN`
on every request. One entry serves all 111 tools:

```
nemo            http://<host>:8815/mcp/
```

The gateway (`tools.gateway`, the `nemo` service) forwards each call to the
server that serves the tool, over the compose network, with the operator token.
It holds no data-source key, so each server still holds only the keys its own
code reads. A server that does not answer makes the gateway's tool list fail
with that server's name, not shrink: a list four servers long would read to a
client as a smaller product rather than an outage. `testing/test_gateway.py`
fails when a server in the image is missing from the gateway's list.

Each server also answers on its own port, for a client that wants one server
only:

```
nemo-sec        http://<host>:8810/mcp/
nemo-financial  http://<host>:8811/mcp/
nemo-finnhub    http://<host>:8812/mcp/
nemo-fred       http://<host>:8813/mcp/
nemo-altdata    http://<host>:8814/mcp/
nemo-quiver     http://<host>:8816/mcp/
```

| Server | Port | Module | Tools |
|---|---|---|---|
| SEC EDGAR | 8810 | `tools.web_search_server.web_search` | 48 of 51 |
| Market data and modelling | 8811 | `tools.financial_modeling_engine.analysis_tools` | 20 |
| Finnhub | 8812 | `tools.news_agregator.finnhub_server` | 14 |
| FRED macro | 8813 | `tools.news_agregator.fred_server` | 5 |
| Alt data | 8814 | `tools.altdata_server.server` | 9 |
| QuiverQuant web | 8816 | `tools.quiver_server.server` | 15 |

111 tools served. The SEC server declares 51 and serves 48: `search`,
`rag_search` and `rag_ingest` are capability-gated and hidden, because this
image installs neither SearXNG nor the RAG stack -- the Dockerfile copies three
`agent/` modules and `agent.rag` is not among them.

Counts here are checked, not maintained: `testing/test_readme_counts.py` reads
each server's own registry and fails when a page disagrees with it. Run
`python -m tools.manifest` inside a container to see them for yourself, and
note it reports what *that* environment can serve. On a host that happens to
have SearXNG running, the SEC server serves 49.

**Register the URL with its trailing slash.** `Mount` only matches `/mcp/`, so
posting to `/mcp` answers `307` and every single call pays an extra round trip.

Gating `search` is the deliberate part. It returns an empty result list rather
than an error when SearXNG is missing, so advertising it would make an absent
container indistinguishable from a query that matched nothing. `rag_search` at
least raises.

stdio still works for local use -- swap `http` for `server` in the command.

### Health checks are not a deploy gate

`/health` reports that uvicorn bound the port and the app started, and nothing
else. A server whose MCP session manager never came up answers it. So does one
with no `SEC_EMAIL`, serving all 48 SEC tools, every one of which fails on its
first EDGAR call — nothing builds the SEC identity at startup, so that failure
does not arrive until a caller asks.

The compose healthcheck therefore reads `/ready`, which checks the MCP layer and
the credentials each server declares it cannot work without, and answers **503**
when either fails. The probe prints the body, so `docker inspect` names the
failing check rather than only reporting that one failed.

It deliberately does *not* answer 503 for a server that has simply not been
asked anything yet. That is true of every container for its first seconds and
of any server nobody queried today; gating the code on it would mark all five
unhealthy every morning, which is a signal nobody reads by the time it means
something. `last_success` stays in the body under `degraded`.

The deploy gate is still `testing/test_http_transport.py`, which completes a
real handshake and one live tool call against each server. A healthcheck can
only prove a server is not obviously broken.

## Building

```bash
docker build -t nemo-data:local .                                  # native, local testing
docker buildx build --platform linux/amd64 -t nemo-data:amd64 --load .   # for Proxmox
NEMO_IMAGE=nemo-data:amd64 NEMO_TARGET_ARCH=amd64 docker compose --env-file ../.env up -d
```

The image copies only the servers it serves, which means **a new top-level
module under `tools/` must be added to the `COPY` line explicitly** or it is
silently absent at runtime. `tools/mcp_http.py` was missed exactly this way on
its first run. The build-time import check now covers it, so the build fails
rather than the container.

A new top-level *package* is the same hazard twice over, because the build has
two stages and each names what it copies. `common/` — two files, no imports,
holding the `Secret` credential wrapper that `finnhub`, `fred` and `altdata`
all read a key through — has a `COPY` line in each.
`testing/test_server_dependencies_are_declared.py` now walks the shipped
servers' imports against both lists, so a package added to one and not the
other fails a test rather than a container.

Proxmox VE is x86-64 only, so a homelab image must be built for `linux/amd64`.
Building on Apple Silicon without `--platform` produces an arm64 image that will
not run there.

## Secrets

`FINNHUB_API_KEY`, `FRED_API_KEY`, `SEC_EMAIL`, `NAME`. Each service is handed
the keys the code it runs actually reads, and nothing else:

| Service | What it is handed |
|---|---|
| sec | `SEC_EMAIL`, `NAME` |
| financial | nothing — Yahoo takes no key and the calculators take arguments |
| finnhub | `FINNHUB_API_KEY` |
| fred | `FRED_API_KEY` |
| altdata | `CONGRESS_API_KEY`, `FINMIND_TOKEN` |
| quiver | `QUIVER_SESSION_COOKIE` |
| congress-sync | `SEC_EMAIL` |
| research-daily, research-seed, research-announce | `SEC_EMAIL`, `FINNHUB_API_KEY` |
| research-scan | `SEC_EMAIL` |
| research-watch | `SEC_EMAIL`, `NAME`, `FINNHUB_API_KEY` |
| research-score | nothing — it opens `pit.db` and calls no upstream |
| research-backup | nothing |
| research-quiver | nothing — Quiver's pages take no key |

`CONGRESS_API_KEY` and `FINMIND_TOKEN` are optional and currently unset, so
`get_policy_signals`, `get_government_contracts`, and
`get_taiwan_monthly_revenue` will degrade. They are still named in the compose
file: without those lines, filling them in in `.env` would change nothing, which
is a worse failure than an absent key.

`QUIVER_SESSION_COOKIE` is also optional and currently unset. It is not an API
key but a logged-in quiverquant.com browser session cookie: with it the
bulls/bears section of the ticker snapshot answers, without it that section
degrades and names itself. Everything else on that server answers anonymously.
Declared for the same reason as the two above.

The table is checked, not maintained. `testing/test_compose_env_minimality.py`
walks the import graph from the module each service runs and fails on any key
compose declares that no module in that graph reads.

### The claim this section used to make, and why it was false

It said *"No model credentials of any kind: every server here imports and runs
with none set, verified."* That was true of the **image** and false of the
**deployment**. `env_file: ../.env` was set on all twelve services, and
`env_file` cannot be filtered — it hands the container every line in the file.
Measured on `research-score`, a weekly job that opens `pit.db` and calls
nothing: eighteen keys arrived, including `ALPACA_LIVE_KEY` and
`ALPACA_LIVE_SECRET`.

The verification recipe below is the reason it went unnoticed for so long: it
greps the **image filesystem**, which is a genuinely different question, and it
passed throughout while the keys sat in `/proc/<pid>/environ` and in
`docker inspect` for all twelve containers.

To ask the other question — what a running container actually holds — ask the
container. Names only; never print the values:

```bash
docker inspect nemo-sec --format '{{range .Config.Env}}{{println .}}{{end}}' | cut -d= -f1 | sort
docker compose --env-file ../.env run --rm --entrypoint env research-score | cut -d= -f1 | sort
```

The four `ALPACA_*` keys are named by no service in the compose file, so they now
appear in neither. `OPENROUTER_API_KEY` and `GROQ_API_KEY` are named by
`news-recorder` and by no other service.

## Getting secrets onto the host

Nothing secret is in the image, and that is verifiable rather than assumed:
compose reads `.env` on the host at **run** time, the Dockerfile has no `ARG` and
never references `.env`, and `.dockerignore` excludes it so a careless
`COPY . .` cannot bake one into a layer. To check a specific key:

```bash
docker run --rm -e SEEK="$(grep '^FINNHUB_API_KEY=' .env | cut -d= -f2- | head -c 16)" \
  --entrypoint sh nemo-data:local -c 'grep -rlF "$SEEK" /app /etc /root /usr/local || echo CLEAN'
```

Search `/app /etc /root /usr/local`, never `/`: grepping `/` matches the
process's own `/proc/self/cmdline` and reports a leak that is not there. Check
the needle is non-empty first, too -- `grep -rl ""` matches every file in the
image. And note what this proves and what it does not: it answers "is the key in
a layer", never "does a container hold it". The two commands above are for that.

`.env` stays at the repo root rather than moving next to the compose file, which
is why every command here carries `--env-file ../.env`. `.dockerignore` excludes
`.env` at the context root and would not exclude `deploy/.env`; moving the file
in here to save a flag would put it back inside the build context.

So the secrets have to reach the host separately. Over the tailnet:

```bash
scp .env you@100.x.y.z:/srv/nemo/.env          # never over the public internet
ssh you@100.x.y.z 'chmod 600 /srv/nemo/.env'
```

**The bearer token is generated, not chosen.** 32 random bytes, once, on the
host that will run the stack:

```bash
openssl rand -hex 32
```

Where it lives is a real trade-off:

- **In the shell** (`NEMO_MCP_TOKEN=... docker compose --env-file ../.env up -d`)
  keeps it out of every file on disk. Interpolation happens at `up`, so
  containers keep their copy across a reboot -- but any later `up` or `restart`
  needs the variable present again, and forgetting it stops the
  stack rather than publishing it unauthenticated.
- **In `.env`** alongside the API keys survives unattended restarts and is one
  fewer thing to remember. It is also one more secret in a file, though that
  file already holds every API key, so the marginal exposure is small.

This second option only started working with `--env-file ../.env`. Under
`env_file:` the token had to be exported into the shell whatever the page said:
`env_file` delivers variables *into the container* and is never a source for
`${...}` interpolation, so `NEMO_MCP_TOKEN` in `.env` resolved to empty and the
server refused to start.

For a homelab that should come back up on its own, `.env` with `chmod 600` is
the pragmatic choice. The client end is not free either: a client configured
with `Authorization: Bearer ...` stores that header in its own config file in
plaintext, so that file is a secret on every machine you register from.

## Blockers hit while building this, and how they present

Each of these failed *after* a green test suite, so none of them is caught by
running the tests.

**`uv.lock` drifting from `pyproject.toml`.** The Dockerfile installs with
`uv sync --frozen`, which refuses a lockfile that disagrees with the project
file, so the build dies at the dependency step. It happens whenever a package
moves between dependency groups -- `pdfplumber` joining the `server` group for
the House PTR parser did it. `uv lock --check` says so in one line; run it
before building.

**A lazily-imported package missing from the `server` group.** The build-time
import check imports each server, so it only sees module-level imports. A
package imported inside a function -- `pdfplumber` in `fetch_house_ptr`,
`bs4` in `parse_senate_ptr` -- is invisible to it, the image builds clean, and
the ImportError arrives on the first real tool call in production.
`testing/test_server_dependencies_are_declared.py` walks every shipped file and
requires each third-party import to be declared, which is what closes this.

**A new top-level module under `tools/` not added to the `COPY` line.** Covered
in Building above; it is silently absent at runtime rather than a build error.

**The congressional store ships empty.** The volume persists but the image
contains no data, and the tools answer "no trades" for everything until it is
filled. They say so explicitly -- `store_empty: true` and the command to run --
rather than presenting an empty store as an empty record. After first boot:

```bash
docker compose --env-file ../.env run --rm congress-sync --house 2024 2025 2026 --senate --senate-annual
```

Roughly 40 minutes of throttled requests for a full backfill. Safe to re-run and
safe to cron; nothing already parsed is fetched twice.

## Known gaps in this image

- Congressional **holdings are Senate-only**. House annual reports are PDFs whose
  columns must be read geometrically from the header rectangles rather than from
  the extracted text, and that parser is not built. The tool description states
  the limit, so the gap is visible to a caller rather than silent.
- Since 2026-10-24 the Senate eFD site refuses the sync. Its Akamai bot
  protection answers the agreement request with HTTP 403. The sync does not
  retry this answer and reports it as bot protection, not as a rate limit.
  `get_congress_coverage` shows the last unblocked sync of each chamber. When
  that sync is more than 3 days old, each congressional tool that reads the
  chamber adds a `stale_chamber_sync` warning. Issue #173 holds the decision
  about a different Senate source.
- `analyze_exposures` and `get_thesis_evolution` read book state. The entrypoint
  creates the schema so the queries run rather than failing on a missing table.
  A data-source host holds no positions, so `analyze_exposures` answering with
  an empty book is the truthful answer. `get_thesis_evolution` names one thesis,
  and a book that does not hold it refuses rather than returning a null row.
- Employee count is not available from XBRL: no filer examined tags it, so it
  would need cover-page text extraction.

## The scheduled jobs

The scheduled services in the compose file are not servers. They bind no port, serve
nothing, and finish — so they sit under the `sync` profile and `docker compose
up` never starts them. A `restart: unless-stopped` batch job is a loop.

```bash
docker compose --env-file ../.env run --rm research-daily --bootstrap   # first four nights
docker compose --env-file ../.env run --rm research-daily               # every night after
docker compose --env-file ../.env run --rm research-scan
```

Do the steps in
[Where a cron line's output goes](#where-a-cron-lines-output-goes) before you
install these lines. Without them, cron discards the output of a failed job.

Cron lines, in the order they should run:

```cron
MAILTO=you@example.com
CRON_TZ=UTC
30 12 * * 1-5 cd /srv/nemo/deploy && { date -u; flock -n -E 99 /var/lock/nemo-research-copy.lock docker compose --env-file ../.env run --rm research-copy; } >> /srv/nemo/logs/research-copy.log 2>&1 || { rc=$?; tail -n 100 /srv/nemo/logs/research-copy.log; docker compose --env-file ../.env run --rm research-notify --job research-copy --log /srv/nemo/logs/research-copy.log --code $rc; }
30 22 * * 1-5 cd /srv/nemo/deploy && { date -u; flock -n -E 99 /var/lock/nemo-research-daily.lock docker compose --env-file ../.env run --rm research-daily; rc=$?; job=research-daily; if [ $rc -eq 0 ] || [ $rc -eq 75 ]; then flock -n -E 99 /var/lock/nemo-research-scan.lock docker compose --env-file ../.env run --rm research-scan; last=$?; if [ $last -ne 0 ]; then rc=$last; job=research-scan; fi; fi; [ $rc -eq 0 ]; } >> /srv/nemo/logs/research-daily.log 2>&1 || { tail -n 100 /srv/nemo/logs/research-daily.log; docker compose --env-file ../.env run --rm research-notify --job ${job:-research-daily} --log /srv/nemo/logs/research-daily.log --code ${rc:-1}; }
*/20 13-23 * * 1-5 cd /srv/nemo/deploy && { date -u; flock -n -E 99 /var/lock/nemo-research-watch.lock docker compose --env-file ../.env run --rm research-watch; } >> /srv/nemo/logs/research-watch.log 2>&1 || { rc=$?; tail -n 100 /srv/nemo/logs/research-watch.log; docker compose --env-file ../.env run --rm research-notify --job research-watch --log /srv/nemo/logs/research-watch.log --code $rc; }
 0  7 * * 6 cd /srv/nemo/deploy && { date -u; flock -n -E 99 /var/lock/nemo-research-score.lock docker compose --env-file ../.env run --rm research-score; } >> /srv/nemo/logs/research-score.log 2>&1 || { rc=$?; tail -n 100 /srv/nemo/logs/research-score.log; docker compose --env-file ../.env run --rm research-notify --job research-score --log /srv/nemo/logs/research-score.log --code $rc; }
 0  9 * * 6 cd /srv/nemo/deploy && { date -u; flock -n -E 99 /var/lock/nemo-research-announce.lock docker compose --env-file ../.env run --rm research-announce; } >> /srv/nemo/logs/research-announce.log 2>&1 || { rc=$?; tail -n 100 /srv/nemo/logs/research-announce.log; docker compose --env-file ../.env run --rm research-notify --job research-announce --log /srv/nemo/logs/research-announce.log --code $rc; }
 0  8 1 * * cd /srv/nemo/deploy && { date -u; flock -n -E 99 /var/lock/nemo-research-seed.lock docker compose --env-file ../.env run --rm research-seed; } >> /srv/nemo/logs/research-seed.log 2>&1 || { rc=$?; tail -n 100 /srv/nemo/logs/research-seed.log; docker compose --env-file ../.env run --rm research-notify --job research-seed --log /srv/nemo/logs/research-seed.log --code $rc; }
 0  6 * * * cd /srv/nemo/deploy && { date -u; flock -n -E 99 /var/lock/nemo-congress-sync.lock docker compose --env-file ../.env run --rm congress-sync; } >> /srv/nemo/logs/congress-sync.log 2>&1 || { rc=$?; tail -n 100 /srv/nemo/logs/congress-sync.log; docker compose --env-file ../.env run --rm research-notify --job congress-sync --log /srv/nemo/logs/congress-sync.log --code $rc; }
30  6 * * * cd /srv/nemo/deploy && { date -u; flock -n -E 99 /var/lock/nemo-research-quiver.lock docker compose --env-file ../.env run --rm research-quiver; } >> /srv/nemo/logs/research-quiver.log 2>&1 || { rc=$?; tail -n 100 /srv/nemo/logs/research-quiver.log; docker compose --env-file ../.env run --rm research-notify --job research-quiver --log /srv/nemo/logs/research-quiver.log --code $rc; }
15  3 * * * cd /srv/nemo/deploy && { date -u; flock -n -E 99 /var/lock/nemo-research-backup.lock docker compose --env-file ../.env run --rm research-backup; } >> /srv/nemo/logs/research-backup.log 2>&1 || { rc=$?; tail -n 100 /srv/nemo/logs/research-backup.log; docker compose --env-file ../.env run --rm research-notify --job research-backup --log /srv/nemo/logs/research-backup.log --code $rc; }
 0  4 * * * cd /srv/nemo/deploy && { date -u; docker container prune -f --filter until=24h --filter label=com.docker.compose.project=deploy && docker compose --env-file ../.env run --rm research-notify --job docker-prune --ok; } >> /srv/nemo/logs/docker-prune.log 2>&1 || { rc=$?; tail -n 100 /srv/nemo/logs/docker-prune.log; docker compose --env-file ../.env run --rm research-notify --job docker-prune --log /srv/nemo/logs/docker-prune.log --code $rc; }
0 12 * * 1-5 cd /srv/nemo/deploy && { date -u; docker compose --env-file ../.env run --rm research-status; } >> /srv/nemo/logs/research-status.log 2>&1 || { rc=$?; tail -n 100 /srv/nemo/logs/research-status.log; docker compose --env-file ../.env run --rm research-notify --job research-status --log /srv/nemo/logs/research-status.log --code $rc; }
```

### Congressional purchase decisions

The `research-copy` service runs at 12:30 UTC each weekday, after the
06:00 congress sync and before the 13:15 fills job. It records decisions
only and sends no order.

The service mounts `research-data` at `/app/data` and sets `NEMO_PIT_DB`
to `/app/data/pit.db`. It mounts `congress-data` at `/app/congress` and sets
`NEMO_CONGRESS_DB` to `/app/congress/congress.db`. The job opens the congress
database read-only. It does not create or migrate it. The mount is writable,
because SQLite must write the shared-memory file of a WAL database to read it.

Set these values in `/srv/nemo/.env`:

| Setting | Default | Meaning |
|---|---|---|
| `NEMO_COPY_TRADING` | `off` | Only `on` and `off` are permitted, in any letter case. Unset means `off`. |
| `NEMO_COPY_MIN_AMOUNT` | `15001` | Minimum disclosed amount floor, in dollars. Nonnegative integer. |
| `NEMO_COPY_DOLLARS` | `5000` | Dollar target for each purchase. Positive integer. |
| `NEMO_COPY_HOLD_DAYS` | `20` | Sessions after the intended session before a book slot opens. Positive integer. |
| `NEMO_COPY_MAX_OPEN` | `10` | Maximum open copy positions. Positive integer. |
| `NEMO_COPY_MAX_TRADE_AGE_DAYS` | `45` | Maximum days from the transaction date to the UTC parse date. Nonnegative integer. |
| `NEMO_COPY_MEMBERS` | empty | Comma-separated full names. Empty selects all members. Comparison ignores letter case. |

Empty settings use the code defaults. Invalid settings stop the job and name
the setting. The compose file passes these settings to `research-copy` and
`research-status`. It also passes `NEMO_COPY_TRADING` and `NEMO_COPY_HOLD_DAYS`
to `research-fills`, which sends the copy book's accepted purchases to the
paper account. When the flag is off, the decision job writes nothing and the
status screen shows `off`. The fills job still exits copy positions already
held. When the flag is on, the status screen monitors a weekday job.

The job reads the stock purchases that Nemo parsed in the 7 days before the
UTC decision time. It keeps accepted and rejected decisions in `copy_order`.
Accepted decisions reserve book slots until the hold period ends.
The scanner supplies the weekday calendar, which does not exclude holidays.
A House sync older than three days fails the run. A current House sync with
no new purchases records an `ok` run and writes no decisions. The decision
job itself still sends no order.

### QuiverQuant's feeds, recorded nightly

`research-quiver` runs at 06:30 UTC every day, after `congress-sync`. It
records seven of Quiver's feeds into `pit.db` — congressional trades, insider
trades, WARN layoff notices, contract awards, federal spending, lobbying
filings and revolving-door registrations — and once per ISO week three lists
that change slowly: congress net worth, corporate donations and the top
lobbying spenders.

Quiver publishes windows, not registers: the latest 300 congressional trades,
the latest 100 contract awards. A row that leaves the window is gone from
Quiver. The job keeps the first copy of each row with the time it was first
seen, and files a later change as a revision instead of overwriting it.

Each feed fails alone. A rate limit, a page that changed shape, or a feed that
parses no rows is named in the run and in #ops, the other feeds still record,
and the job exits non-zero. The status screen shows the two stages as
`quiver_feeds` and `quiver_lists`.

    docker compose --env-file ../.env run --rm research-quiver

### Where a cron line's output goes

Cron reports a failure in one way only: it mails the output of the line to
`MAILTO`. A stock Ubuntu cloud image has no mail transfer agent, so cron
discards the output. The system log then shows
`(CRON) info (No MTA installed, discarding output)`. The jobs run with `--rm`,
so Docker deletes their container logs too. `run_log` does not close the gap.
A job that fails before `start_run` writes no row, and `research-backup` and
`congress-sync` write no row at all.

Each line in the block above does two things:

- It appends all of its output, from both streams, to a log file in
  `/srv/nemo/logs`. A host with no mail still keeps the output.
- When the line fails, it prints the last 100 lines of that log. Cron mails
  only what a line prints, so cron mails only a failure. The same branch runs
  `research-notify` with the exit code of the line.

A job posts its own result to Discord from inside its process, after it
records its rows. A run that finds nothing and does not fail posts nothing.
`research-status` is the one daily check. It posts to #ops at 12:00 UTC on
weekdays, and it posts silently when nothing needs attention. A missing post
at that time means that cron did not run.

When a job exits with a non-zero code, it has already posted the failure and
printed `nemo-discord: failure reported` as the last line of its output.
`research-notify` reads that line and posts nothing. It posts the log tail
only when the line is not there: the process crashed before its post, the
kernel killed it, or Docker failed. `research-watch` posts only when its state
changes. The first failed pass notifies. A later failed pass in a row posts
nothing. The first good pass after a failure posts one silent line.

Two exit codes have a fixed meaning:

- 75: the job ran and recorded its rows, but its Discord post failed.
- 99: `flock` found the lock held, so the job did not start. `research-notify`
  posts one yellow warning, not a failure.

Set `NEMO_DISCORD_SIGNALS_WEBHOOK_URL` and `NEMO_DISCORD_OPS_WEBHOOK_URL` in
`/srv/nemo/.env`. A service receives only the channel its code posts to. A
missing value fails that run with exit code 75 and names the setting. Rows
already recorded stay recorded.

Each run writes the date as its first line. The lines after the last date line
come from the run that failed. If no line follows the date, the job printed
nothing: `flock` found the lock held. The mail shows only the end of the
output. The log keeps all of it.

The braces do not change the chain. The scan starts after the recorder exits
with 0 or 75. A recorder that exits with 75 recorded its rows, and only its
post failed. Any other code stops the chain, and the failure branch names
`research-daily`. When the scan fails, the failure branch names
`research-scan`. Each job keeps its own `flock`.

Do these steps once, as the user that owns the crontab, before you install the
lines.

1. Make the log directory with mode 755. logrotate refuses to rotate logs in a
   directory that a group other than root can write.

   ```bash
   mkdir -m 755 -p /srv/nemo/logs
   ```

2. Install a mail transfer agent. `msmtp-mta` is a small one. It sends the mail
   through an SMTP relay that you already use.

   ```bash
   sudo apt-get install -y msmtp-mta
   ```

3. Write the relay settings to `~/.msmtprc`. This file holds a password, so
   give it mode 600. msmtp refuses the file when other users can read it.

   ```text
   defaults
   auth on
   tls on
   tls_trust_file /etc/ssl/certs/ca-certificates.crt
   account relay
   host smtp.example.com
   port 587
   from you@example.com
   user you@example.com
   password the-relay-password
   account default : relay
   ```

   ```bash
   chmod 600 ~/.msmtprc
   ```

4. Set `MAILTO` at the top of the crontab, as the block above shows. Use an
   address that somebody reads.

5. Make sure that cron mail arrives. Add this line below `MAILTO`. Wait one
   minute, read the mail, and then remove the line.

   ```cron
   * * * * * echo "cron mail from $(hostname)"
   ```

   If no mail arrives, run `journalctl -u cron -n 20`. The text
   `No MTA installed` means that cron found no mail transfer agent.

6. Bound the logs. Write this to `/etc/logrotate.d/nemo`:

   ```text
   /srv/nemo/logs/*.log {
       weekly
       maxsize 10M
       rotate 8
       compress
       copytruncate
       missingok
       notifempty
   }
   ```

   Then examine it with `sudo logrotate -d /etc/logrotate.d/nemo`. This
   command shows what logrotate will do, and it changes nothing.

Each log keeps at most nine files: the current file and eight compressed
copies. logrotate runs once a day, so a log can grow past 10M for up to one
day. Keep `copytruncate`. A long run can still write to its log when logrotate
starts. If logrotate moves the file, that run writes to the old file, and its
failure prints the new, empty file. Then cron mails nothing.

### What a failed stage costs, and why the chain still uses `&&`

The recorder exits non-zero if **any** stage failed, and the cron line joins it
to the scan with `&&`, so a bad night costs that night's decisions as well. That
coupling is deliberate — a scan against a half-written store files a
permanently wrong book and logs it `ok` — but it means the blast radius of one
vendor hiccup is larger than it first looks.

The hiccup that matters is consensus, because that series accrues forward only:
Finnhub serves four quarters however many you ask for, so a night missed is a
night gone. A cold bootstrap here failed exactly that way on its first run — one
transient `HTTP 503` from Finnhub's edge, gone within twenty seconds, after
1.12M bars and 10,391 registrants had already been written successfully.

The fix is in the retry policy, which used to be backwards: `_fetch_bars`
retried three times with backoff, and the calendar fetch did not retry at all.
Both now do, and `FinnhubClient` retries any 5xx as well as a 429 — a 4xx is
still returned as it came, since a malformed request does not improve by being
repeated.

What is left is a genuine trade rather than a bug: a **sustained** vendor outage
still costs that night's scan, even though the scan does not need consensus to
run. It narrows candidates with it and falls back to sweeping the whole eligible
universe without it, which is slower and works — verified on a real run that
produced twenty candidates with the consensus stage failed and zero rows in the
table. Prising the two apart would mean the exit code no longer answering "is
this record fit to decide on", which is the question `&&` is asking. If you would
rather have the scan than the alert, run the two as separate cron lines and
accept that a half-written store gets scanned.

### The scan is long-only until somebody prices the borrow

`research-scan` refuses every short it cannot price a borrow on, and reports the
count as `borrow_unpriced`. That is deliberate. Being short is a position held
open and the stock loan bills for every calendar day of it — 23bp at a 3% rate
over a twenty-session hold, against a drift of a few tens of basis points — and
a short charged nothing outranks every name that paid. There is no default rate
because there is no free source for one.

Two ways to price it, and the first wins where both exist:

```bash
# a quote per name, from a broker file, dated like everything else in the store
python -m research.borrow --as-of 2026-08-31 --from-csv rates.csv \
  --units fraction --source ibkr

# one blanket assumption, made out loud and recorded on every row it priced
docker compose --env-file ../.env run --rm research-scan --borrow-rate 0.03
```

`--units` has no default on purpose: `3` and `0.03` are both plausible readings
of the same column and they differ by a hundred.

A broker publishes its short list for a date and you collect it the next
morning, so `--as-of` is usually yesterday. Add `--backfill` for that: it stamps
the rows at the end of the day they describe instead of now, and marks them
`backfilled` so a study can tell them from rates captured live. Without it the
rows are stamped now and a scan dated yesterday will not see them —
`date(recorded_at) <= as_of` is doing its job, and the loader warns rather than
reporting a silent success.

```bash
python -m research.borrow --as-of 2026-08-31 --from-csv rates.csv \
  --units percent --source ibkr --backfill
```

### Short interest is recorded, and still does not price a short

`research-daily` ends with FINRA's consolidated short interest, which needs no
key, no account and no configuration. It is a different fact from a borrow
rate: how many shares are sold short, the average daily volume behind them, and
the days of trading a covering trade would have to buy. That makes a name's
crowding visible, and it does not make its fee known, so the refusal above
stands. The two live in separate tables and a test pins the separation.

FINRA publishes twice a month, and publishes days after the settlement date.
Most nights therefore find nothing new, which is the ordinary result and not a
failure. To load history, name both dates: the settlement, and the day FINRA
published it.

```bash
docker compose --env-file ../.env run --rm --entrypoint python research-daily \
  -m research.short_interest --settlement 2026-10-30 --backfill 2026-11-11
```

The second date is required and is never inferred from the first. Rows loaded
this way are marked `backfilled`, and a scan dated before the publication day
does not see them — which is the same rule `date(recorded_at) <= as_of` applies
to everything else in the store.

### The book's limits, and the switch that stops it

Two limits, set by the owner before any forward result was read (issue #117).
No position is larger than 5% of the gross target: the scan spreads the gross
over twenty names, which is 5% each, but only by arithmetic, and the cap now
says so in code. And a drawdown switch: every night, before deciding, the scan
records what the paper book is worth in `book_equity`, closed trades at the net
scoring gives them and open ones marked at the last close with their whole
round trip already charged. When the book sits 10% of the gross target below
its peak, the switch trips.

A tripped switch makes `research-scan` file nothing and exit 1, which cron
mails to `MAILTO`; `research-status` at noon exits 1 and names it under
ATTENTION. It
does not re-arm when equity recovers, because a switch that re-arms on a bounce
trades straight through the drawdown it exists to stop. Re-arming is a
decision, and the record keeps who made it and why:

```bash
cd /srv/nemo/deploy
docker compose --env-file ../.env run --rm --entrypoint python research-scan \
  -m research.risk                                        # the switch, as JSON
docker compose --env-file ../.env run --rm --entrypoint python research-scan \
  -m research.risk --reset --reason "one name gapped; the rest are intact"
```

A reset measures the peak from the equity it was made at. Measured from the old
peak, a book still under water would trip again the next night. A reset is
refused while the switch is armed, because the only use for lowering an armed
peak is to stop it tripping when it should.

The go/no-go gate is recorded by the weekly score in `gate_check`: 200 forward
trades with measured fills, a mean net above zero, and a t-statistic above the
Bonferroni bar for the six variants tried. Measured means a broker filled it
(issue #116); until then the gate reads "not passed" with that reason, because
a gate that passed on modeled costs would be passing on the assumption it
exists to test.

### Measuring fills with a paper account

Every result the study has produced is net of a modeled cost: a spread
estimated from daily bars plus an impact term. The names that carry the
release-timed edge are the thin ones, where that estimate is least reliable,
and the release arm's median trade is about zero, so a cost error of a few tens
of basis points changes its sign. `research-fills` measures it (issue #116).

Each weekday before the opening auction closes to new orders it sends the legs
due that session to an Alpaca **paper** account as opening-auction market
orders in whole shares: entries for orders the scan filed for today, exits for
entries whose twenty sessions are up. The same run also sends the congressional
copy book's accepted purchases, sized in whole shares from the last close, and
exits them after `NEMO_COPY_HOLD_DAYS` sessions. Copy fills land in `copy_fill`
and never enter the earnings gate or risk book. After the open it collects what
filled for both books. `report` sets each earnings fill against the open the
scoring assumes, and shows the copy book separately. The weekly score feeds
earnings round trips filled on schedule into the go/no-go gate above, which
cannot pass without them.

It is its own image, because it is the one thing here that can place an order
and the data image must not be able to:

```bash
cd /srv/nemo
docker build --target fills -t nemo-fills:local .
```

Create a free Alpaca paper account, generate its keys, and add them to `.env`
as `ALPACA_PAPER_KEY` and `ALPACA_PAPER_SECRET`. Only the services that run
the fill image are handed them: `research-fills`, and the portfolio card and
bot below, which only read the account. The job never builds a live broker. Then add two lines to the same
crontab, under its `CRON_TZ=UTC` line:

```cron
15 13 * * 1-5 cd /srv/nemo/deploy && { date -u; flock -n -E 99 /var/lock/nemo-research-fills.lock docker compose --env-file ../.env run --rm research-fills submit; } >> /srv/nemo/logs/research-fills.log 2>&1 || { rc=$?; tail -n 100 /srv/nemo/logs/research-fills.log; docker compose --env-file ../.env run --rm research-notify --job research-fills --log /srv/nemo/logs/research-fills.log --code $rc; }
45 14 * * 1-5 cd /srv/nemo/deploy && { date -u; flock -n -E 99 /var/lock/nemo-research-fills.lock docker compose --env-file ../.env run --rm research-fills collect; } >> /srv/nemo/logs/research-fills.log 2>&1 || { rc=$?; tail -n 100 /srv/nemo/logs/research-fills.log; docker compose --env-file ../.env run --rm research-notify --job research-fills --log /srv/nemo/logs/research-fills.log --code $rc; }
```

13:15 UTC is before the auction's 09:28 ET cutoff in summer and winter time,
and 14:45 is after the 09:30 open in both. An entry the job missed is not sent a
day late, since that is a different trade from the one the book scores; an exit
sent late still goes, to flatten the position, and is left out of the
measurement. `nemo status` lists both jobs, and neither is raised until it has
run once.

```bash
docker compose --env-file ../.env run --rm research-fills report
```

Know what it cannot tell you. Paper fills are simulated from quotes: they
measure the quoted spread at the open, not the price impact of the order itself.
Only small live orders measure impact, and that is a decision for the owner, not
for this job.

### The paper portfolio in Discord

`research-portfolio` posts one card to #signals after the close each weekday.
The card shows the paper account's value and the change since the last close,
the cash, the open positions largest first with the book that holds each, and
each book's closed trades with their mean return. The two books share one
account. The card shows the trades of each book apart, and never adds the
returns of the two books together. The card posts silently. If the job cannot
read the account, it posts the error to #ops.

The job reads the paper account and the fill tables. It places no order. It
runs from the fill image, because only that image holds the paper keys. Add
this line to the same crontab:

```cron
15 21 * * 1-5 cd /srv/nemo/deploy && { date -u; flock -n -E 99 /var/lock/nemo-research-portfolio.lock docker compose --env-file ../.env run --rm research-portfolio; } >> /srv/nemo/logs/research-portfolio.log 2>&1 || { rc=$?; tail -n 100 /srv/nemo/logs/research-portfolio.log; docker compose --env-file ../.env run --rm research-notify --job research-portfolio --log /srv/nemo/logs/research-portfolio.log --code $rc; }
```

21:15 UTC is after the 16:00 ET close in summer and winter time.

The nemo bot answers four commands in Discord at any time:

- `/portfolio` shows the same card.
- `/status` shows the jobs, the book, the risk switch, and the gate, as
  `research-status` does.
- `/orders` shows the latest decision of each book and what each order did
  at the broker.
- `/ticker` shows what Nemo has on one ticker: the position, the latest
  signal, the orders, the earnings releases, the 13D filings, and the
  congressional trades.
- `/ask` sends a question to Claude Code, which answers it with the tools
  of the five servers, through the gateway. It runs on your own Claude
  subscription, not on an API key, so each question counts toward the usage
  limits of your plan. Only the owner of the bot can use it, because the
  subscription is for your own use only.

Only the person who asks sees the answer, and Discord shows the commands only
to the administrators of the server. The bot only reads. It connects out to
Discord, so nothing on the host listens for it. To start it:

1. In the Discord Developer Portal, create an application. On its **Bot**
   page, reset the token and copy it.
2. On its **OAuth2** page, make an install link with the `bot` and
   `applications.commands` scopes and no permissions. Open the link and add
   the bot to the server.
3. In Discord, turn on Developer Mode. Right-click the server and copy its ID.
4. Add the token and the ID to `/srv/nemo/.env` as `NEMO_DISCORD_BOT_TOKEN`
   and `NEMO_DISCORD_GUILD_ID`. The token is a secret. Do not print it or
   commit it.
5. Start the bot. It has its own profile, so `up -d` does not start it:

```bash
cd /srv/nemo/deploy
docker compose --env-file ../.env --profile bot up -d nemo-bot
```

After each deploy, run that command again, so that the bot uses the new image.
If a setting is missing, the bot stops and names the setting in
`docker compose --env-file ../.env logs nemo-bot`.

`/ask` needs two more settings. Without them, the other commands still work,
and `/ask` names the missing setting in its answer.

1. On your own computer, run `claude setup-token`. It opens your browser to
   sign in to your Claude account, then prints a token that is valid for one
   year. Add the token to `/srv/nemo/.env` as `CLAUDE_CODE_OAUTH_TOKEN`. The
   token is a secret. Do not print it or commit it. Do not add an Anthropic
   API key to `.env`: Claude Code uses an API key before the token, and the
   questions are then billed to the API.
2. Give the bot its own agent token for the gateway (see "One token per
   agent, and a budget each"). Put the token in `NEMO_MCP_BOT_TOKEN`, and add
   `nemo-bot:` followed by the same token to `NEMO_MCP_AGENT_TOKENS`. The
   servers then rate the bot like other agents, and you can withdraw the bot
   alone.
3. Apply both with `docker compose --env-file ../.env up -d`, then start the
   bot again with the command above.

### Seeing what happened, from a terminal

`research-status` reads the store and prints one screen. It writes nothing, so
it is safe to run at any time and safe beside a running job.

```bash
cd /srv/nemo/deploy
docker compose --env-file ../.env run --rm research-status
docker compose --env-file ../.env run --rm research-status --json   # for scripts
```

It answers the question the row counts cannot: **a job that ran and found
nothing writes no rows, and so does a job that did not run.** Only `run_log`
separates them, so the report reads the log. Five states matter:

| state | means |
|---|---|
| `never` | no run at all. Raised only when the store is older than that job's own tolerance. Until then the job is not due yet and shows `~`. A store with no runs is always raised |
| `running` | a run started and is younger than that job's run limit. The process is still working |
| `crashed` | a run started, did not finish, and is older than that job's run limit. The process died |
| `stale` | the last finished run is older than that job's own tolerance. A job that runs on weekdays counts weekdays, so a weekend does not make it stale |
| `failed` | the run finished and reported failure, with the reason |

`activist_watch` is expected to report `partial` every pass, because it watches
a time-bounded slice of the watchlist by design. The report knows that and does
not raise it. Every other job reporting `partial` is worth a look.

`daily_bars` is `partial` when the vendor does not answer, when the run loses
a batch, or when a write fails. Some names have bars earlier in the week but
no bar on the session. These names did not trade that day: a halt, a
delisting, or a thin name. They do not make the night `partial`. The run
writes each ticker and its last session in the `error` field, also on an `ok`
night. Only the vendor says that such a name did not trade, and one night
cannot show a bar that the vendor publishes late. Thus the run accepts this
answer only for a small number of names: at most 2 percent of the names that
have a bar. On the first two nights the number was 0.3 percent. If more names
have no bar, the cause can be a vendor that did not publish the day. The night
is then `partial`, or `failed` if no name has a bar, and backfill replays it.

The command exits `1` when anything needs attention, so it also works as a cron
healthcheck rather than only by eye. The cron block above carries the line, at
midday on a weekday, so a night that failed reaches the `MAILTO` inbox the
same day rather than the next time somebody looks.

For logs rather than state, `docker compose --env-file ../.env logs -f sec`
follows one server, and `docker compose --env-file ../.env ps` shows which
containers are up and healthy. Each server keeps 30MB of logs, three files of
ten.

#### `nemo`, so none of that has to be remembered

Every command above has to be typed from `/srv/nemo/deploy`, with the right
`--env-file`, in the right order, at 2am. `nemo` is the same commands behind
one name. It finds the compose file from its own location, so it works from
any directory on the host. Install it once, into a virtualenv of its own:

```bash
python3 -m venv /srv/nemo/.venv
/srv/nemo/.venv/bin/pip install python-dotenv==1.2.1
/srv/nemo/.venv/bin/pip install --no-deps -e /srv/nemo
sudo ln -s /srv/nemo/.venv/bin/nemo /usr/local/bin/nemo    # or put the bin on PATH
```

`--no-deps` is the part that matters. The project's dependency list is every
server's, torch included, and without the flag pip downloads several gigabytes
onto the host to run a status screen. The command imports only the standard
library and python-dotenv, which `research` uses to load `.env`.
`testing/test_cli.py` pins that import list, so the two install lines stay
sufficient (issue #122).

```bash
nemo status        # the screen above, exit 1 when a job needs attention
nemo services      # every container, the exited batch jobs included
nemo logs sec -f   # follow one server, `-n 500` for more scrollback
nemo --monitor     # both screens, repainted every 30 seconds, ctrl-c to stop
```

**On this host `nemo status` runs in a container, and says so on stderr before
it prints.** That is not a fallback, it is the only thing that can work: the
store is in the `research-data` volume, and the host user cannot open a volume.
So `nemo status` here is `docker compose --env-file ../.env run --rm
research-status` with the flags passed through, which is why it takes a couple
of seconds rather than being instant. On a laptop with a checkout and a
`db_cache/pit.db` on disk the same command reads the file in process instead.
`--via local` and `--via docker` force the choice when you want to be sure
which store you are looking at.

`nemo services` is the one worth knowing. It asks compose for every container
rather than the running ones, so a batch job that exited is on the table with
its exit status, and a server whose container is gone entirely gets a row
saying `missing` instead of quietly not being there. It exits non-zero unless
all six servers are running and healthy, so it doubles as a check.

### Memory, and why it never goes down

Python frees memory to its own allocator, not to the operating system. So a
container's RSS is a high-water mark: it rises to the largest thing the process
has ever done and stays there, even while idle.

Measured on the SEC server over a day of real use:

| | RSS |
|---|---:|
| after a day of mixed load | 861 MiB |
| after one round of heavy extraction | 934 MiB |
| after a second identical round | 933 MiB |
| after a third | 933 MiB |
| after a restart | 124 MiB |

The first round of a new workload raises the mark; repeating it does not. Memory
is reused rather than accumulated, so **this is not a leak and it does not need
watching**. A restart reclaims it, and nothing here requires one.

What it is not is *bounded*. The peak is whatever the largest thing anyone ever
asks for, and unlimited, a container that overruns takes the host's memory with
it — at which point the kernel OOM killer picks a victim, which on a shared
homelab is as likely to be something else as the offender. So each server now
carries a `mem_limit`, sized from these measurements with headroom:

```
sec 1500m · financial 512m · finnhub 512m · fred 256m · altdata 512m
```

That is 3.2GB for the whole stack, and a container that runs away now dies alone
and comes back under `restart: unless-stopped`. The batch jobs are unlimited by
design: they are transient, `research-daily --bootstrap` is the heaviest of them,
and capping a job that exits anyway buys nothing.

### The watcher sweeps a slice, not the universe

`research-watch` runs `--max-seconds 600` (set in the compose file, override it
on the command line for a one-off). A full sweep does not fit the interval it
runs on: 1,565 eligible names took over 40 minutes uncapped, against a `*/20`
timer, so two firings in three were refused by `flock` and exited non-zero —
which is how an operator learns to read a failing job as normal.

**The bound is a clock, not a ticker count.** Three measurements on one machine
in one afternoon put a ticker at **0.90s, then 3.0s, then 6.0s** — the rate got
worse as the sample got *smaller*, so the variable is EDGAR's throttle state and
not the work. Any fixed ticker cap sized against one of those numbers is wrong
on the other two.

A cursor (`job_cursor` in the store) records where each pass stopped, so the
next one resumes there instead of restarting at the head — otherwise a bounded
pass is the same blind spot with extra steps, permanently never reaching
whoever sorts last. A pass that does not finish reports `partial`, says what
stopped it and where the next one resumes, so rotating coverage is
distinguishable from stuck coverage in the run log.

On a slow day the cycle is simply longer, against a 13D that must be filed
within five days. That is the trade: coverage *rate* degrades, coverage
*completeness* does not.

Bounding is management, not a cure. The real answer is EDGAR's market-wide
current-filings feed — one request for the whole market rather than one per name
— which `research/activist_watch.py` names in its own docstring and does not
implement. The feed is live and returns Atom; see issue #82.

The cron line above passes neither, so the nightly book is long-only until you
decide otherwise. Commission and the long leg's financing are still not modelled
at all; both are small next to borrow over this horizon, and neither is zero.

### Why every line carries a `flock`, and why the last line exists

`docker compose run` takes no lock of its own. A pass that overruns its interval
— a `research-watch` sweep of the whole eligible universe against a `*/20` timer
— starts a second container against the same database. `flock -n` makes the
second exit non-zero immediately rather than queue behind the first, because a
run that is skipped silently is indistinguishable from one that never fired.

`--rm` is not a guarantee either. The removal happens in the compose **CLI**
after the container exits, so a host reboot mid-job kills the CLI and leaves the
container in `Exited` forever. These services set no `container_name`, so each
run creates a uniquely-named container and the orphans accumulate rather than
colliding. Each one keeps up to 30MB of json-file logs under
`/var/lib/docker/containers/` — the log cap is **per container**, so 30MB × N
orphans is unbounded in aggregate, which is exactly the growth the cap was
reasoned to prevent. Hence the daily prune.

The `--filter label=` is what keeps that prune off every other project's exited
containers on the same host. Its value is the compose project name, which
compose takes from this directory's name — which is why that line, alone among
the ones that do not need it, still starts with the `cd`.

A reboot mid-job does **not** block the next run, and that part is well built:
`start_run` in `research/pit_store.py` only INSERTs, and `missing_days` counts a
started-but-unfinished row as a gap. There is no lock file or run marker to go
stale.

### Both clocks are UTC, and the block above says so

Every service in the compose file sets `TZ=UTC`, written out rather than
interpolated. `research/daily_job._today()` is UTC unconditionally and
`python:3.12-slim` sets no `TZ` at all, so a container's local time used to be
UTC by accident; `${TZ:-UTC}` would have left the operator's environment able to
move it, which is the same mismatch by another route.

That pin stops inside the container. The cron lines run on the **host**, in
host-local time, and nothing in this repo can reach the host's crontab — which
is why the block opens with `CRON_TZ=UTC`. Vixie-derived crons (cronie on
RHEL-alikes, Debian's `cron`) read it and interpret every line below it as UTC.
If yours does not — `busybox` crond ignores it, and a systemd timer never sees
it — set the host itself to UTC with `timedatectl set-timezone UTC` and read the
times below as UTC either way.

The cost of getting it wrong is issue #28, and it is not a small one. On an
`America/New_York` host, 22:30 is 02:30 UTC the next day, so `as_of` is
tomorrow, `_fetch_bars` returns SPY through today, and the recorder concludes
the exchange was shut. Zero bars, `status="closed"`, exit 0, and `missing_days`
counting the night as covered — every night, indefinitely. The recorder now
refuses a session that has not happened yet rather than filing it as a holiday,
so this fails loudly now; pinning both clocks is what stops it arising.

`research-backup` gets the pin for a smaller reason of the same shape: it names
its files `pit-<date>.db` and `news-<date>.db` from the date, so a container an
hour the wrong side of midnight writes a name for a day nobody backed up and
the fourteen-file window of each store then keeps the wrong ones.

### Why the scan is chained to the recorder rather than timed after it

The first line runs two jobs, joined by `&&`. That used to be two lines thirty
minutes apart — `30 22` and `0 23` — which is a guess, not a dependency.

The recorder does 15+ yfinance batches with up to three retries at 5s and 10s
backoff, then screens all 10,388 registrants with one `sqlite3.connect()` per
name, then consensus. On the four `--bootstrap` nights it also pulls 730 days
for 3,000 of them. Overrunning half an hour there is close to certain, and
nothing about the second line noticed.

What a scan that starts early does is the part worth stating, because every
piece of it is behaving correctly. `universe_as_of` returns the last membership
row on or before the date, so a store without tonight's row answers with
yesterday's — which is exactly what a point-in-time read is for. `record_scan`
is append-only, so the book filed off that stale universe cannot be corrected
later; a re-run only reports `superseded`. Two right decisions, and between them
a permanently wrong book logged `status="ok"`.

The scanner now consults the run log and raises `RecorderNotRunning` rather than
filing that book, which turns a wrong record into a failed run. That is better
and it is not enough: a failed run every bootstrap night is still an outage.
`&&` is what makes "after" mean after — the scan cannot start until the recorder
has exited, and does not start at all if it exited non-zero.

Both halves keep their own `flock`. The chain holds the recorder's lock for the
whole evening, and the scan's lock is what stops a hand-started re-run against a
past date from opening a second container on the same database.

`research-announce` reads Item 2.02 filings for the announcement date and the
hour it landed, which is what decides whether the reaction is that session or
the next. It must run before `research-seed`, which dates each reconstructed
actual by the release where one is on record.

`research-watch` reports the detection latency accumulated so far on every
pass, not just what it recorded this time -- catching a filing quickly is the
reason for the twenty-minute timer, and a job that never says how quickly
cannot be judged.

Each job exits non-zero when a stage fails and zero when it merely finds
nothing. That distinction is the whole contract with cron — most nights the
watcher finds no 13D and the scanner finds no candidate, and a job that pages
on those is one nobody reads by the time it matters.

### The filing cache the jobs share with the servers

`research-watch`, `research-announce` and `research-seed` drive edgartools,
which caches every document it fetches under `/root/.edgar` — the same 512MB
tmpfs that reached 100% on the servers and made every SEC read fail with
`[Errno 28] No space left on device`. A pass over the whole eligible universe
is the shape of run that gets there.

Each of those jobs calls `filing_cache.prune_if_due` between names, on the same
`NEMO_FILING_CACHE_CAP_MB` and `NEMO_FILING_CACHE_INTERVAL_S` the servers read.
The pruner measures what the filesystem allocates, not the byte count written.
tmpfs charges whole pages, and edgartools writes three files per fetched object
— the body, a sub-kilobyte `.meta`, an empty `.lock` — so on a live cache the
page charge ran 1.39× the apparent size. Measured by `st_size`, a 400MB cap let
the mount reach 512MB without a single prune (issue #98). The one real pass
measured so far, the 8-K histories of 1,022 issuers, wrote 166MB in 23,000
files: a full sweep fits under the cap, and a burst that does not is evicted
rather than failed.

### The news recorder

`news-recorder` is a service, not a job. It is not under the `sync` profile,
so `docker compose up -d` starts it, and `restart: unless-stopped` starts it
again after a crash. It runs `python -m news.recorder` from the same image as
the servers. It publishes no port and holds no bearer token.

```bash
cd /srv/nemo/deploy
docker compose --env-file ../.env up -d news-recorder
docker compose --env-file ../.env logs --tail 50 news-recorder
```

It holds eight settings and no more: `SEC_EMAIL` and `NAME` (the EDGAR
User-Agent; no other source sends them, and every other host gets only the
User-Agent `Nemo news-recorder`), `FINNHUB_API_KEY`, `NEWS_CLASSIFIER`,
`GROQ_API_KEY`, `OPENROUTER_API_KEY` and `NEWS_OPENROUTER_MODEL` for the impact
labels (below), and `NEMO_DISCORD_OPS_WEBHOOK_URL` for its cards. It refuses to
start when `SEC_EMAIL`, `FINNHUB_API_KEY`, the webhook or a setting its classifier
needs is empty, and the log names the setting.
`NEMO_NEWS_DB` is fixed in the compose file at `/app/data/news.db`, on the
`research-data` volume.

**The classifier setting.** `NEWS_CLASSIFIER` is `groq` (the default),
`openrouter` or `off`. Any other value refuses to start and names the setting.

- `groq` needs `GROQ_API_KEY`.
- `openrouter` needs `OPENROUTER_API_KEY` and `NEWS_OPENROUTER_MODEL` (see
  "OpenRouter" below).
- `off` needs no key. The recorder polls and stores items as usual, starts no
  classifier thread, writes no label, and prints one line at start to say so.

`off` is the only way to run without a key: with `groq` or `openrouter` a missing
key refuses to start, and one service never replaces the other. `news-api` reads
the same setting. Both services get it from the same `.env` line, so recreate
both after a change:

```bash
# in ../.env:
#   NEWS_CLASSIFIER=openrouter
#   NEWS_OPENROUTER_MODEL=nvidia/nemotron-3.5-super-vl:free
docker compose --env-file ../.env up -d --force-recreate news-recorder news-api
```

A client of the API must know the new value before you set it. The trading agent
refuses an answer with a `classifier` that it does not know.

When you switch the classifier on after a long time with it off, the recorder
labels the whole backlog, and those labels are not live: each is made more than
ten minutes after its item was recorded. Groq gets the backlog at the rate limit
of 25 requests a minute. With OpenRouter it gets at most 300 requests a day,
and shares them with `gdelt`.

**OpenRouter.** The model id must end in `:free`, or the recorder refuses to
start. There is no default model. An alias (`~vendor/model-latest:free`), a router
(`openrouter/...`) and a preset (`@preset/...`) are refused, and the request names
one model and no fallback. The error shows the value only when it has the form of a
model id, so a key pasted there by mistake is not in the log. The key is the
account's own, so these limits are for everything that uses the account
([OpenRouter: limits](https://openrouter.ai/docs/api/reference/limits)):

| Limit | OpenRouter allows | The recorder uses |
|---|---|---|
| Requests a minute | 20 | at most 12 |
| Requests a UTC day | 1,000 (50 when less than 10 credits were ever bought) | at most 850, second attempts and failed requests included; at most 300 of them for the backlog and `gdelt` together |

Measured on 2026-12-15 to 2026-12-21, with each version of an item counted once:
300 to 420 new items on a weekday, 38 and 56 on the two days of the weekend, and
at most 19 in any 60 seconds. This leaves out the first start and one deploy that
recorded the 8-K feed again.

Why 12 a minute: the trading agent uses the same account, and it asks when news
breaks, which is when the recorder is busiest. A 429 for the agent is a missed trade,
so 8 of the 20 stay free for it. The items of that week, replayed at 12 a minute and
2 seconds a request, waited 80 seconds for a label at most, with the backlog busy too.

Why 850 a day: 150 of the 1,000 stay free, 100 for the trading agent (it uses about 20
on a usual day) and 50 for anything else on the account. Of the 850, new items of the four
sources that are not optional always have at least 550:
420 on a busy weekday and 130 second attempts. An item is asked for only when there
is room for both of its attempts.

The recorder counts each request in the table `classifier_request` before it sends
it, so a restart does not start the count again. When the 850 are used, it sends
nothing until 00:00 UTC: no label is written, the log and one #ops card say so, and
every item stays queued. Labels then go on, and a second card says so. A new item
that waited over midnight is part of the backlog, and its label is not live.
`gdelt` had no good poll in that week. It can bring up to 400 items in one poll, and
38,400 in a day. Its items use the 300 requests of the backlog and never the 550. On a
busy `gdelt` day the old backlog waits, and most `gdelt` items get no live label.

To see what is left of the day (it prints no key, and it uses no request of the
quota):

```bash
docker compose --env-file ../.env exec news-recorder python -c "
import os, httpx
key = os.environ['OPENROUTER_API_KEY']
data = httpx.get('https://openrouter.ai/api/v1/key',
                 headers={'Authorization': 'Bearer ' + key}).json()['data']
print(data['free_model_daily_requests'])"
```

A free model can be removed without notice. To test another, set
`NEWS_OPENROUTER_MODEL` and recreate the recorder. The model must accept
`"reasoning": {"enabled": false}`: one that must reason answers 400 to every
request, which is five rejected requests in a row (below).

**What it records.** Five sources, each polled on its own thread:
`finnhub_general`, `rss:fed-press`, `rss:whitehouse-briefing` and `edgar_8k`
every minute, and `gdelt` every fifteen minutes. Each poll writes one row to
`run_log`, whether it worked or not. A failed poll prints its error to the log.

**One retry.** The four sources that are polled every minute are asked once more, 5
seconds later in the same poll, when a request fails: a time-out, a network
error, a 404, a 5xx, or a body that is not a feed. The log gets one line that
ends `asking again in 5 s`. If the second request works, the poll is a good one.
If it fails too, the poll is a failed one with the second error. A refusal (401,
403, 429) is not asked again, and neither is `gdelt`.

**The coverage rule.** A source has a gap when it goes unobserved for longer than
two of its intervals plus 30 seconds. The time runs from the end of one good poll
to the end of the next one. The limit is 150 seconds for a source that is polled
every minute, and 1830 seconds for `gdelt`. One missed poll is usually not a gap:
it leaves about 120 seconds, and 145 seconds when the next poll has one time-out.
Two missed polls in a row usually are a gap, because they leave about 180 seconds.
The rule measures time and does not count polls: two missed polls after a good
poll that took 45 seconds leave only 135 seconds unobserved, and that is not a gap.
The same limit applies at both ends of a span, and in a live read to the time from
the last good poll to now.

`gdelt` is the one **optional** source: a reader can do without it (the trading
reader requires `finnhub_general`, `edgar_8k` and `rss:fed-press`), and GDELT
can answer HTTP 429 to every request from one address for hours. Each source
carries an `optional` flag in `news/sources/__init__.py`, and `/health` and
`--health` read it (see "How to check it" below).

**GDELT backoff.** A GDELT poll is four queries. When at least one gets HTTP 429
and none gets an answer, the recorder stops asking for a while. A single
time-out or 5xx among the 429 answers does not change this. A query that
returns articles, none, or entries that are partly malformed is an answer. The wait before the next request is 15
minutes (the next poll), then 30, 60, 120 and at most 240 minutes. A poll inside
the wait makes no request. It writes a `run_log` row with `items` 0 and an error
text that starts `SourceError: gdelt: poll skipped`, and it prints the same
text. No skipped poll is a success, so `coverage` shows the gap as it is. Any
poll that is not refused in this way sets the wait back to 15 minutes. The wait is in memory: a restart asks again at once, with one poll of
four requests.

**Labels.** One more thread in the same process labels every item that has no
label, from its headline alone, through Groq (`llama-3.1-8b-instant`, at most
25 requests a minute) or OpenRouter (the model you set, at most 12). A label holds an impact (`high`, `medium` or `low`), the
markets it can move (`MNQ`, `MGC` and the tickers the headline names), the
service and the model (`groq:...` or `openrouter:...`), and a
`classifier_version`: a hash of the prompt and the model. A new prompt is a new
version and the old labels stay.

The kinds of failure are not the same:

- **A reply that does not match the schema, or a request the service rejects** (400,
  413, 422: Groq can answer 400 `json_validate_failed` for one headline alone, and
  OpenRouter can answer 403 when a content filter declines one, as the HTTP status or
  inside the body of an HTTP 200)
  is about one item. It is tried once more. After the second failure the item
  gets the impact `unlabelled` and the error text, and it leaves the queue: it is not
  tried again. It is never `low`, so a
  reader that filters on impact cannot mistake a failure for quiet news.
- **A refusal from the service** is not about the item: a bad key (401, 403), no
  credit (402), a spent quota (429), an outage (5xx), a timeout or a network error.
  No label is written, and the item stays queued. The thread waits 5 seconds, then
  10, 20 and so on up to 5 minutes, and tries again. When the service asks for a
  longer wait, the thread waits that long, up to 5 minutes. The third refusal in a row posts
  one card to #ops. The first label written after that posts one more. One or
  two refusals post nothing. A green card follows only a red one that went out.
  If this wrote `unlabelled` for each item, one wrong key would fill the table
  with rows that nothing labels again.
- **One item that always fails.** A 5xx, a dropped connection, a time-out or an answer
  with no message can also be the fault of one headline. After such a failure the item
  goes behind the others. It gets a strike when the service has answered another item
  since its last strike. At the fourth strike it gets `unlabelled` and the error text, as
  after two bad replies. In an outage no item is answered, so no item gets a second strike and
  all stay queued. A bad key, a spent quota or a connection that was never made is
  never a strike. In a partial outage, when most but not all requests fail, some healthy
  items can also end as `unlabelled`.
- **Five rejected requests in a row** are a refusal too. When the service removes a
  model, it answers 404 to every headline, and each 404 looks like a fault of
  its item. The thread counts the 4xx that it takes for item failures since the
  last HTTP 200. The fifth is a refusal, with the status and the reason in
  the error, and so is each one after it, until the service accepts a request. At most
  two items get `unlabelled` before it stops. To fix it, set a new model in
  `NEWS_OPENROUTER_MODEL`, or for Groq in `news/classifier.py`. The items stay
  queued and are labelled after that.

**The order.** A label made more than ten minutes after its item was recorded has
`live` set to 0, and readers skip it unless they ask. A GDELT poll can bring
hundreds of items, which is 16 minutes of work at 25 requests a minute. So the
thread does not go oldest first:

1. Items recorded in the last ten minutes go first, newest first. A Fed headline
   that arrives in the middle of a GDELT burst is labelled next, and is live.
2. Items of an optional source (`gdelt`) from the last ten minutes go next, newest
   first, when no such item of another source waits.
3. Older items of all sources, the backlog, go oldest first, when no item from the
   last ten minutes waits.
4. With OpenRouter the backlog and the optional source together get at most 300
   requests a UTC day, because the daily quota is for fresh items of the other
   sources first. The log then says once how many items are held until 00:00 UTC.
   Fresh items of the other sources are still labelled.

The first start on a database that was recorded before the classifier existed
labels that whole backlog, and none of those labels is live. The thread keeps
the items to label in memory, each as its id, its source, its headline and its
time, never its body. It reads only new ones after the first pass. It is the only writer of
labels and commits one label per transaction, so label ids grow in commit order.

The thread prints `classifier: queue depth N` to the log at the start and then
once a minute. N is the number of items that wait for a label. A number that
grows for an hour means the thread cannot keep up with the sources, or that it
is in a backoff.

**Feeds that do not answer are not polled.** The Treasury press feed in
`daemons/rss_feeds.yaml` (`home.treasury.gov/rss/press`) answered 404 on
2026-12-15, and the site names no other feed. The White House briefing-room
feed also answered 404; its briefings and statements feed answers, so the
recorder polls that one. Add a feed in `news/sources/rss.py`, and check with one
`curl` that it answers first.

**What #ops shows.** One red card when a source fails its third poll in a row,
with the source name and the last error. One green card on its first good poll
after that. A card that Discord refuses is printed to the log and sent again at
the next poll, so an outage in Discord delays a card and never drops it. A
restart in the middle of an outage does not post a second red card: the
recorder reads the run log to see how many polls had already failed. A source
that stays down posts that one red card and no more: the skipped polls of the
GDELT backoff are failed polls, and they add no card.

**How to check it.** `docker compose ps` and `nemo services` show the recorder as
`healthy` while every required source has a successful poll in its last three
intervals. The check is `python -m news.recorder --health`. It exits 1 when a
required source is stale. It prints every stale source to stderr, so
`docker inspect --format '{{json .State.Health}}' nemo-news-recorder` shows which
one. When only an optional source (`gdelt`) is stale, it exits 0 and prints a line
that starts `degraded: optional source`, so the container stays `healthy` and the
health result still says what is wrong. The line is in the Docker health result
that `docker inspect` shows, and not in `docker compose logs`. A recorder that is
running and not recording is `unhealthy`; it is not restarted on its own. To see every source's last poll:

```bash
docker compose --env-file ../.env exec news-recorder python -c "
import sqlite3
db = sqlite3.connect('file:/app/data/news.db?mode=ro', uri=True)
for row in db.execute('select source, max(ended_at), count(*) from run_log group by source'):
    print(row)"
```

**The record cannot be fetched again.** `news.db` starts on the day the
recorder starts. A source serves its latest items only, so an hour in which the
recorder was down is a gap in `run_log`, and a reader that requires that source
for that hour gets `NoRecord`. That is correct: the gap is the truth.

### The news API

`news-api` serves `news.db` over HTTP on port 8817, bound like the servers
(`NEMO_BIND_ADDR`), behind its own bearer token, `NEMO_NEWS_TOKEN`. It is not the
MCP token: the trading agent holds this one and no other. It refuses to start
without a token of at least 24 characters.

```bash
export NEMO_NEWS_TOKEN=$(openssl rand -hex 32)   # or put it in ../.env
docker compose --env-file ../.env up -d news-api
curl -s -H "Authorization: Bearer $NEMO_NEWS_TOKEN" \
  "http://127.0.0.1:8817/news/coverage?from=2026-12-15T14:00:00Z&to=2026-12-15T15:00:00Z"
```

**Read-only.** The app opens `news.db` with `mode=ro` and `query_only`, so no
request can write a headline or a label. The volume is still mounted writable.
SQLite in WAL mode needs to write the `-shm` file to read at all, and a
read-only mount would fail every read.

**Every answer from an endpoint has `classifier`**: `groq`, `openrouter` or `off`, from
`NEWS_CLASSIFIER`, the setting the recorder reads. A 401 from the token check and
a 404 or 405 from the router are not answers from an endpoint and carry neither
`classifier` nor `known_at`. This top-level `classifier` is not the `classifier`
inside each label, which is the id of the model that wrote that label. `off` means the recorder writes no label. Read an
empty `/news/labels`, or a `/news` with no label on its items, as "nothing was
labelled", never as quiet news. `/health` stays 200 with the classifier off: it
reports the sources, and the classifier is a choice and not a fault. The API
refuses to start when the setting is none of the three.

**Every answer from an endpoint has `known_at`**: Nemo's UTC clock when the query ran. A caller
that reads as of a time gives its own `known_at`. The API echoes it as `as_of`
and refuses it (400) when it is later than Nemo's clock. A time with no
timezone is refused too. The API never guesses a zone.

| Endpoint | Takes | Returns |
|---|---|---|
| `GET /news` | `from`, `to`, `known_at`, `require`; optional `min_impact`, `markets`, `classifier_version`, `live_only` | Items recorded in the span and by `known_at`, oldest first, each with its newest visible label, and the coverage of every source |
| `GET /news/labels` | `after`, `since`, `require`; optional `min_impact`, `markets`, `classifier_version`, `live_only`, `limit` | Labels with an id above `after`, in id order, each with its item. `more`, `next_after`, the coverage of every source from `since` to now, and `last_item_recorded_at` and `last_labelled_at` |
| `GET /news/coverage` | `from`, `to` | Per source: interval, polls, gaps |
| `GET /health` | nothing, and no token | See "`/health` answers" below |

**`/health` answers.** A source is stale when it has no successful poll in its
last three intervals. A failed poll never keeps a source fresh.

| Status | `status` | When | Body |
|---|---|---|---|
| 200 | `ok` | No source is stale | `sources`: each source and its last successful poll |
| 200 | `degraded` | Only optional sources (`gdelt`) are stale | `stale` and `sources` |
| 503 | `stale` | A required source is stale | `stale` only |
| 503 | `unreadable` | The database cannot be read | `known_at` and `classifier` only; the cause goes to the log only |

Each entry of `stale` has `source`, `interval_s`, `last_success` (`null` when the
source never had one) and `optional`. A 503 `stale` lists every stale source, the
optional ones too, so the list is complete. The container healthcheck passes on
200, so a `degraded` API is `healthy`: the status and the list in the body are
where to see it, and `docker inspect` shows that body. Every answer carries
`known_at` and `classifier`.

`require` is a comma-separated list of sources the caller cannot do without, for
example `finnhub_general,edgar_8k,rss:fed-press`. It is required, and an unknown
name is a 400. A required source with a gap in the span (see "The coverage rule"
above) makes the answer **409**,
with the source and the gap. It is never an empty list. A source that is not
required is reported in `coverage` and never blocks. GDELT is optional, slow and
fails often, so a caller should not require it.

`/news/labels` is the live feed. The caller keeps the last label id it stored
and sends it as `after`. `since` is the `known_at` of its previous call, so the
coverage check runs over the time since then. `last_item_recorded_at` and
`last_labelled_at` come from all items and all labels, not only the ones that
passed the filters. When the first keeps moving and the second does not, the
classifier is stuck. `limit` is 500 unless set, and at most 1000; `more` is true
when another matching label waits past this page.

`next_after` is the highest label id the read went through, whether the label
matched the filters or not. Send it as `after` on the next call, and not the id
of the last label returned. A poller with `min_impact=high` that gets no labels
back still gets a `next_after` past the low ones it was shown, so it does not
read them again. It equals `after` when nothing new was scanned. The read stops
before a label that is not yet knowable, so the cursor never jumps one.

An option that the endpoint does not take is a 400, and so is one given twice.
`min_impct=high` would otherwise run unfiltered and look like a quiet answer.
`min_impact` keeps that level and above, and it always keeps `unlabelled`.
`live_only` is true unless the caller sends `false`; a label made long after its
item is not live (see the recorder section above).

### Backing up `research-data`

`research-daily` writes to `research-data`, a named volume holding two SQLite
files: `pit.db` and `news.db`. It survives `docker compose down` and container replacement, and it is
the only thing here that cannot be rebuilt: the filings can be re-read from
EDGAR at the cost of time, but what analysts expected on a past Tuesday is
gone, and the vendor serves four quarters of consensus history however many you
ask for.

This page said that and the compose file said that, and for a long time nothing
acted on it. There was no backup anywhere in the repo — one `docker compose
down -v` or `docker system prune --volumes` and the only copy was gone.

`research-backup` is that copy. It runs at 03:15 daily, in the cron block above.

**It uses SQLite's online backup API, not `cp`.** A plain copy of a live SQLite
file reads pages while they are being written and restores torn; there is no
obviously quiet window to copy in either, with six jobs on a schedule and the
13D watcher running every twenty minutes through the session. The API — reached
here from Python, and the same one the `sqlite3` CLI's `.backup` dot-command
drives — takes a consistent snapshot of a database that is being written to.

It copies both files each night: `pit.db` to `pit-<UTC date>.db` and `news.db`
to `news-<UTC date>.db`. Each file has its own window of the last fourteen
copies, so pruning one never touches the other.

Backups land on a **host path**, `/srv/nemo/backups` by default and
`NEMO_BACKUP_DIR` if you want another. Deliberately not a named volume: a named
volume is destroyed by the same `docker compose down -v` this exists to survive.
The job keeps the last fourteen and deletes the rest, because host disk is the
one place here nothing else bounds.

It checks each source before it writes anything. The source must exist, must not
be empty, must be a SQLite file, and must pass `PRAGMA quick_check`. A source
that fails any check gets no copy, and no older copy of it is deleted. The other
file is still copied. The job exits 1 and posts the file name to #ops. A mistyped
mount gives an empty `/app/data`, and a backup job whose failure mode is a
valid-looking zero-row database is worse than no backup at all. A copy is written
under a temporary name and renamed, so a copy that failed half way never counts
in the window of fourteen.

**Copy it off the host.** A backup on the machine that dies is not a backup:

```bash
rsync -a --delete /srv/nemo/backups/ you@100.x.y.z:/srv/backups/nemo/   # over the tailnet
```

#### Restoring

The volume is only readable through a container, so the restore goes through one
too. Stop everything that writes first — a restore into a live database is the
torn copy problem again, from the other end:

```bash
cd /srv/nemo/deploy
docker compose --env-file ../.env down          # servers; the jobs are already --rm

# Check the copy before trusting it. A backup nobody has read is a hypothesis.
docker run --rm -v /srv/nemo/backups:/backups --entrypoint python nemo-data:local \
  -c "import sqlite3; db=sqlite3.connect('/backups/pit-2026-08-26.db'); \
print(db.execute('PRAGMA integrity_check').fetchone()[0]); \
print(db.execute('select count(*) from daily_bar').fetchone()[0], 'bars')"

# Then put it back, at the path NEMO_PIT_DB points at inside the volume.
docker run --rm -v deploy_research-data:/app/data -v /srv/nemo/backups:/backups \
  --entrypoint cp nemo-data:local /backups/pit-2026-08-26.db /app/data/pit.db

docker compose --env-file ../.env up -d
```

**`deploy_research-data`, not `research-data`.** Compose prefixes volume names
with the project name, which it takes from this directory. `docker run` does no
such prefixing, and `-v research-data:` would silently create a new empty volume
and restore into it — a restore that reports success and changes nothing. Run
`docker volume ls` and use the name it prints.

`--entrypoint` on both, because the image's entrypoint creates the session
schema before running the command and neither of these wants that.

To restore `news.db`, check `news-<date>.db` and copy it to `/app/data/news.db`
in the same way. Stop the recorder first, because it writes all the time.
`docker compose down` stops it with the other services.

`cp` is correct **here** and wrong in the backup direction: nothing is writing
the file during a restore, which is the entire difference.

`congress-sync` writes to `congress-data`, which is reconstructible from the
public record — expensively, but reconstructible. It is not backed up for that
reason.

### A cold store needs four bootstrap nights

The nightly ask is capped at 3,000 names, because asking for all 10,388 SEC
registrants at once earns a rate limit; the rest arrive on a rotating slice
that covers the list in about four runs. Without `--bootstrap` each of those
names gets one session and eligibility needs sixty, so the universe would take
a couple of hundred days to fill instead of four.

## Authentication

Two layers. The network one does most of the work.

### Private network

Put the host on a Tailscale or WireGuard overlay and bind the published ports
to its tailnet address rather than every interface:

```yaml
ports: ["100.x.y.z:8810:8080"]
```

Nothing is then reachable from the internet or from the untrusted LAN — only
from devices you have enrolled. Tailscale is per machine, not per project: one
install gives the box a tailnet IP and every service on it becomes reachable by
port. If other projects live on the same host they need no separate setup, and
`--advertise-routes` turns one node into a subnet router for the whole LAN.

### Bearer token

Defence in depth, and the only mechanism every MCP client can use — a header
needs no client-side implementation, where OAuth needs both an interactive flow
and code in the client.

```bash
export NEMO_MCP_TOKEN=$(openssl rand -hex 32)
docker compose --env-file ../.env up -d
```

Then register the gateway, `http://<host>:8815/mcp/`, in the client, with the
header `Authorization: Bearer $NEMO_MCP_TOKEN`.

The news API uses its own token, `NEMO_NEWS_TOKEN`, in the same way and with the
same 24-character minimum. See [The news API](#the-news-api).

**A server with no token refuses to start.** Defaulting to open means one
forgotten variable silently publishes every tool while the running server looks
perfectly healthy. If a deployment is genuinely reachable only through a tunnel
you control, set `MCP_ALLOW_UNAUTHENTICATED=1` and it will start with a warning
— the point is that running open has to be stated rather than defaulted into.

Tokens shorter than 24 characters are refused: a guessable token is worse than
none because it looks like security.

`/health` is exempt so the container healthcheck works without credentials. It
reports liveness only and never returns data.

### One token per agent, and a budget each

For a fleet of agents rather than one operator (issue #108), give each agent
its own named token. Withdrawing one then withdraws that agent alone; with a
single shared token it meant rotating every agent's. On the host:

```bash
echo "NEMO_MCP_AGENT_TOKENS=grok-1:$(openssl rand -hex 32),grok-2:$(openssl rand -hex 32)" >> /srv/nemo/.env
echo "NEMO_MCP_RATE_LIMIT_PER_MINUTE=60" >> /srv/nemo/.env
```

The shell generates the tokens as it writes the line; `.env` itself runs no
commands. Then `docker compose --env-file ../.env up -d` to apply, and again
after deleting a name from that line to withdraw the agent. The operator's `NEMO_MCP_TOKEN` keeps
working beside them and is never limited.

Each agent sends its own token as `Authorization: Bearer <token>`. Every agent
request is logged with its name (`[mcp_http] grok-2 POST /mcp/`), which the
access log alone cannot say for a fleet. Through the gateway, the name is in the
gateway's log (`docker logs nemo-gateway`), and the server behind it logs the
call as the operator's. An agent over its budget gets `429`
with a `Retry-After` in seconds, and the refusal is logged by name. The budget
exists because every agent shares one `SEC_EMAIL` identity and one set of
vendor keys: an agent stuck in a loop would otherwise spend the SEC's rate
limit for all of them.

A malformed list stops the servers at start, naming the entry by position and
never printing a token: a missing `name:`, a token under 24 characters, a name
used twice, a token shared by two agents, or an agent holding the operator's
token.

Where the agents run decides how they reach the host. Agents on machines you
control join the tailnet, and the address above works unchanged; Tailscale's
ephemeral auth keys suit containers that come and go. Agents on a hosted
platform you do not control need a public HTTPS address in front of the ports,
such as a Cloudflare Tunnel or a reverse proxy with its own TLS certificate.
Never publish the raw ports: the servers speak plain HTTP, and the token would
cross the internet readable.

The memory limits above were first measured with one client. On 2026-10-22,
three MCP sessions ran through the gateway at the same time, one for each
agent. Each session called twelve SEC, market and macro tools for two tickers:
72 calls in 55 seconds, from a fresh start. The SEC server reached 1,201 MiB
of its 1,500 MiB limit. Each other service stayed below 30 percent of its
limit. Three agents fit. Before you add more agents, measure again or
increase the SEC server's limit.

### Why not OAuth

The MCP specification defines an OAuth 2.1 flow, and it is right for a
multi-user service. For one person it means running an auth server and debugging
redirect URIs to authenticate exactly one identity.

Blast radius argues the same way. These six servers are read-only — Alpaca is
deliberately excluded — so a leaked token exposes market-data queries against
free-tier keys, not money and not trades. The one genuine harm is SEC identity
misuse getting `SEC_EMAIL` rate-limited. A rotatable token behind a private
network is proportionate to that; an OAuth server is not.

## Logs

Container logs are capped at 30MB per container — `max-size: 10m`,
`max-file: 3` — and rotated by Docker itself. Size-based rather than time-based
on purpose: a daily reset does not bound the worst case, because a runaway loop
fills the disk long before midnight.

This matters more than it looks. Docker writes container logs to the **host**
disk under `/var/lib/docker/containers/`, outside the tmpfs mounts that bound
everything else, and the default json-file driver has no limit at all.

Per **container**, not per service, and that distinction is the whole reason the
cron block ends in a prune. The six servers are one long-lived container each,
so 30MB each is the end of it. Every `docker compose run --rm` makes a new one,
and an orphan left behind by a reboot keeps its 30MB — so the aggregate is
bounded only by how many orphans accumulate. See
[the cron block](#why-every-line-carries-a-flock-and-why-the-last-line-exists).

The scheduled jobs run with `--rm`, so Docker deletes their container logs with
the container. Their output stays in `/srv/nemo/logs` on the host, and
logrotate bounds it. See
[Where a cron line's output goes](#where-a-cron-lines-output-goes).

By default a request logs as `POST /mcp/ 200 OK` and nothing about the payload.
To see what a tool actually returned:

```bash
MCP_LOG_RESPONSES=1 docker compose --env-file ../.env up -d
docker logs nemo-fred
```

```
[mcp_http] 200 /mcp/ -> event: message
data: {"jsonrpc":"2.0","id":1,"result":{"content":[{"type":"text","text":"{\"curve\": {\"10Y\": 4.69 ...
```

Bodies are truncated at `MCP_LOG_RESPONSE_CHARS` (default 4000) because an MD&A
extract runs to 80KB. Off by default for the same reason the cap exists.
`/health` is never logged — it fires every thirty seconds forever and its body
carries nothing.
