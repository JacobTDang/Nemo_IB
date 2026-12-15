# News Recorder and News API Implementation Plan

**Goal:** A forward, point-in-time record of timestamped headlines in `news.db`, kept by an always-on `news-recorder` service. Phase 2 adds Groq impact labels, a read-only `news-api` on port 8817 with a bearer token, and the nightly backup of `news.db`.

**Spec:** `docs/superpowers/specs/2026-12-15-data-layer-design.md` in the auto-trader repository (sections "Point-in-time rules", "Components: Nemo_IB", "Failure handling", "Testing", "Build order"), with the review changes listed under "Spec changes folded in" below.

**Branches:** Phase 1 is branch `news-recorder`, PR base `main`. Phase 2 is branch `news-api`, cut from `news-recorder`, PR base `news-recorder`.

**Tech stack:** Python 3.12, sqlite3 (WAL), httpx, stdlib `xml.etree`, starlette and uvicorn (already in the image through `mcp`), pytest. No new dependency (see "Dependency findings").

## Global constraints

- Every time is UTC (`datetime.now(timezone.utc)`), stored as `YYYY-MM-DDTHH:MM:SS.ffffffZ` (fixed width, so text order is time order).
- Point in time: rows are never updated or deleted (triggers refuse both). Every read takes `known_at`.
- Fail loud: no swallowed exception, no empty list for a failed call, no default for a missing key.
- Mock data only in tests. No network in tests: every fetch takes an injectable `get`.
- `README.md` stays in Simplified Technical English. `testing/test_readme_counts.py` and `testing/test_readme_env_vars.py` must pass. Compose env stays minimal (`testing/test_compose_env_minimality.py`).
- Do not touch `daemons/*` or `state/events_store.py`.
- Commits say what changed and why. No attribution lines.
- Offline suite: `SKIP_NETWORK_TESTS=1 .venv/bin/python -m pytest testing/ -q --ignore=testing/output -p no:cacheprovider`. Lint: `ruff check .` (CI pins `uvx ruff@0.15.14 check .`).

## Spec changes folded in (from review, 2026-12-15)

1. A span `[from, to]` is covered for a source when no gap between its consecutive successful polls is longer than 2 x that source's interval. The polls considered are the last success before `from` and every success up to `to` (clamped to `known_at`). `/news` and `/news/labels` take a required `require` parameter (comma list of sources). Only a required source can cause 409. The response reports coverage for every source.
2. Every `/news` and `/news/labels` response carries a top-level `known_at`: Nemo's UTC clock when the query ran. For `/news` the caller's `known_at` stays required, must be `<=` Nemo's now, and is echoed as `as_of`.
3. `GET /news/labels?after=<label_id>&min_impact=&markets=&require=` returns `{known_at, labels: [{label_id, item, label}]}` ordered by `label_id`, committed rows only. The classifier is the only label writer and writes one label per transaction, so ids grow in commit order. Documented and tested.
4. `news_label.live` is true when `labelled_at - recorded_at <= 10 min`. `/news` takes optional `classifier_version` and `live_only`. A re-label of old items by a newer classifier is `live = false` and is excluded from reads unless the caller asks for it.

Choices where the review text leaves room (reported in the PR):

- `live_only` defaults to **true**. A read that does not say otherwise never sees a re-label. `live_only=false` asks for them.
- `require` must name at least one known source. An unknown name or an empty list is 400, not a silent skip of the coverage check.
- Each RSS feed is its own source (`rss:<slug>`), so coverage and #ops cards name the feed that failed.
- `unlabelled` passes every `min_impact` and `markets` filter, so a classifier failure is never read as low impact. An item with no label at all is excluded when a filter is set.
- `news_label` gets a nullable `error` column, for the "labelled `unlabelled` with the error" rule.

## Dependency findings

- `feedparser`, `pyyaml`, `openai` and `ollama` are in `pyproject.toml` but not in the `server` group the image installs (`--only-group server`). The daemons cannot be imported in the image either: `daemons/` is not copied, and each daemon imports `feedparser` at module level, `news_watcher` installs signal handlers on import, and the fetch code in `gdelt_poller.py` and `rss_aggregator.py` returns `[]` or a bozo flag on failure, which the adapter rules forbid.
- So the adapters reuse the daemons' endpoints, parameters, parsing rules and tests of the same shapes, but fetch with `httpx` and parse with `xml.etree`. They reuse `tools.web_search_server.sec_series._require_identity`, `tools.news_agregator.finnhub_utils.get_api_key` and `research.discord_post`. A test pins that every non-excluded feed in `daemons/rss_feeds.yaml` is in the adapter's list.
- Phase 2 needs `openai` and `ollama` in the image for `agent.groq_template`. Task 2.4 checks whether adding both (already pinned in the main dependency list) to the `server` group re-locks cleanly. If it does not, Phase 2 stops there and reports it.

## File structure

| File | Phase | Responsibility |
|---|---|---|
| `news/__init__.py` | 1 | Package marker. |
| `news/store.py` | 1, 2 | `NewsStore`: schema, `record`, `label`, `items`, `log_poll`, `coverage`, `NoRecord`; Phase 2 adds `labels_after`. |
| `news/sources/__init__.py` | 1 | `RawItem`, `Source`, `SourceError`, `PartialFetch`, `all_sources()`. |
| `news/sources/http.py` | 1 | `get()`: one `httpx` call that raises `SourceError` without the URL's secrets. |
| `news/sources/finnhub_general.py`, `rss.py`, `edgar_8k.py`, `gdelt.py` | 1 | One adapter each. |
| `news/recorder.py` | 1, 2 | `poll_once`, `FailureWatch`, ops cards, thread loops, `main`. |
| `news/classifier.py`, `news/limiter.py` | 2 | Groq labels. |
| `news/api.py` | 2 | Starlette app, bearer auth, `/news`, `/news/labels`, `/news/coverage`, `/health`. |
| `research/backup_job.py` | 2 | Also copies `news.db`. |
| `Dockerfile`, `deploy/docker-compose.yml`, `.env.example`, `README.md`, `deploy/README.md` | 1, 2 | Wiring and docs. |
| `testing/test_news_*.py` | 1, 2 | Tests. |

---

# Phase 1: store, sources, recorder

## Task 1.1: Store schema, `record`, supersedes, append-only

**Files:** create `news/__init__.py`, `news/store.py`, `testing/test_news_store.py`.

- [ ] Write failing tests: `NewsStore(path).init_schema()` creates `news_item`, `news_label`, `run_log` in WAL mode. `record([RawItem])` returns the new ids and stamps `recorded_at` (UTC, fixed width). Re-recording an unchanged item writes nothing. The same `source_id` with a new headline or URL adds a row with `supersedes` naming the previous row, and both rows stay. No `source_id` means the id is a hash of URL + headline. A duplicate inside one batch writes once. `UPDATE` and `DELETE` on all three tables raise `sqlite3.IntegrityError`.
- [ ] Write failing tests for `parse_published`: an ISO string with an offset, an RFC 2822 date, a GDELT `20261215T101500Z`, and epoch seconds all give UTC. A naive timestamp and a string that does not parse give `None`. `published_raw` always keeps the source's text.
- [ ] Run, see them fail. Implement. Run, see them pass.
- [ ] Commit `Add the news store: items, supersedes, append-only`.

## Task 1.2: Labels and as-of reads

- [ ] Write failing tests: an item recorded after `known_at` is invisible. A label with `labelled_at > known_at` is invisible while its item is visible. `label()` rejects an unknown impact and an empty `classifier_version`. `live` is true when `labelled_at - recorded_at <= 10 min`. The newest visible label wins (`labelled_at`, then `id`). `min_impact` keeps `>=` and keeps `unlabelled`; an item with no visible label is dropped when a filter is set. `markets` matches on the label's list and keeps `unlabelled`. `classifier_version` pins labels to one version. `live_only` (default true) hides non-live labels, so the newest live label shows. Items come oldest first. `published_utc` is never used as a filter.
- [ ] Implement `label()` and the as-of part of `items()`. `items()` takes `require` as a required keyword with no default (a call without it is a `TypeError`); the coverage check lands in Task 1.3.
- [ ] Commit `Add labels and as-of reads to the news store`.

## Task 1.3: Run log, coverage and `NoRecord`

- [ ] Write failing tests for `log_poll` and `coverage(source, start, end, interval_s=, known_at=)`: covered with polls every interval; a gap longer than 2 x interval between consecutive successes is a gap with its bounds; a failed poll (`error` set) does not count; a poll ended after `known_at` does not count; the last success before `from` counts; no poll before `from` and the first success more than 2 x interval after `from` is a leading gap; no success at all is one gap for the whole span; the trailing gap runs to `to` (clamped to `known_at`). A zero-length span (`from == to`) is covered when the last success is within 2 x interval.
- [ ] Write failing tests for `items(..., require={source: interval_s})`: raises `NoRecord` naming the source and span when a required source has a gap, and answers when only an unrequired source has one. `NoRecord` carries `source`, `start`, `end`, `gaps`.
- [ ] Write failing tests for `trailing_failures(source)` and `last_success(source, known_at=None)`.
- [ ] Implement. Commit `Add run log, coverage and NoRecord to the news store`.

## Task 1.4: Source interface and HTTP helper

**Files:** `news/sources/__init__.py`, `news/sources/http.py`, `testing/test_news_sources_base.py`.

- [ ] Write failing tests: `http.get` raises `SourceError` on a transport error, a timeout and a non-200 status, and the message holds the status or exception type and the host, never the query string or a header. `PartialFetch` is a `SourceError` that carries the valid items. `collect(entries, parse)` returns all items, or raises `PartialFetch` with the good items and a count of the bad ones. `all_sources()` returns unique names and a positive interval for each.
- [ ] Implement. Commit `Add the news source interface`.

## Task 1.5: `finnhub_general`

- [ ] Write failing tests against a recorded response (fixture in the test file): fields map to `RawItem` (`id` to `source_id`, `related` to tickers, epoch `datetime` to `published_raw`); a response that is not a list raises; an item without `headline` or `id` raises `PartialFetch` and keeps the good items; the key goes in the `X-Finnhub-Token` header and never in the URL or an error; a missing `FINNHUB_API_KEY` raises naming it.
- [ ] Implement with `finnhub_utils.get_api_key()`. Commit `Add the Finnhub general news source`.

## Task 1.6: `rss` (including Fed, Treasury, White House)

- [ ] Write failing tests: RSS 2.0 and Atom parse (title, link, description or summary, pubDate or updated, guid or id); XML that does not parse raises; a root element that is neither raises; an entry without a title raises `PartialFetch`; the feed list holds the Federal Reserve, Treasury and White House feeds; every feed in `daemons/rss_feeds.yaml` is in the list unless named in a documented exclusion set (the two SEC feeds that `edgar_8k` or no market use covers, and a feed whose host is gone); slugs are unique.
- [ ] Implement. Commit `Add RSS sources including the Fed, Treasury and White House`.

## Task 1.7: `edgar_8k`

- [ ] Write failing tests with a recorded Atom response: title splits to form, company and CIK; `id` is the accession and becomes `source_id`; `updated` keeps its offset in `published_raw`; the User-Agent carries the SEC identity; a missing `SEC_EMAIL` raises naming it; malformed XML raises.
- [ ] Implement. Commit `Add the EDGAR 8-K source`.

## Task 1.8: `gdelt`

- [ ] Write failing tests with a recorded JSON response: articles map to items (`seendate` to `published_raw`, `title` to headline, no `source_id`); an article returned by two queries is one item with both tickers; `{}` is zero articles, not an error; a non-JSON body (GDELT's rate-limit text) raises; a failed query raises `PartialFetch` and keeps the other queries' items; queries are the three topics plus the watchlist; the timespan grows with `since`; requests are spaced 5 s apart through an injectable sleep.
- [ ] Implement. Commit `Add the GDELT source`.

## Task 1.9: Recorder

**Files:** `news/recorder.py`, `testing/test_news_recorder.py`.

- [ ] Write failing tests for `poll_once`: success logs one `run_log` row with the new-row count and records the items; an exception from `fetch` is logged as `error` and the poll still returns; a `PartialFetch` records its good items and logs the error; a store failure propagates.
- [ ] Write failing tests for `FailureWatch`: no card at 1 or 2 failures; one `down` card at the 3rd; none at the 4th; a failed post leaves it armed and the next failure retries; one `recovered` card on the first success after `down`, none after a failure run that never reached 3; state starts from the run log (`trailing_failures`). The card text names the source and error and never holds a webhook URL.
- [ ] Write failing tests for `main`: refuses to start naming `SEC_EMAIL`, `FINNHUB_API_KEY` or `NEMO_DISCORD_OPS_WEBHOOK_URL` when unset; a worker thread that dies stops the process with a non-zero code; the loop polls each source at its own interval and stops on the stop event (fake clock and fake sources).
- [ ] Implement with `research.discord_post.ops_message` and `deliver("ops", ...)`. Commit `Add the news recorder loop and #ops cards`.

## Task 1.10: Wiring and docs

- [ ] Write failing tests: the Dockerfile copies `news/` in both stages and imports `news.recorder` at build; compose has `news-recorder` (always on, `restart: unless-stopped`, no `sync` profile, `mem_limit`, `TZ`, volume `research-data`, tmpfs caps) with only keys its code reads; `test_compose_env_minimality` knows `news` as first-party and `news-recorder` posts to #ops; `testing/test_server_dependencies_are_declared.py` scans `news/`.
- [ ] Edit `Dockerfile`, `deploy/docker-compose.yml`, `.env.example` (`NEMO_NEWS_DB` is set in compose only), `README.md` (a short section; Simplified Technical English), `deploy/README.md` (what it records, the #ops cards, the first query to check it works, the backup note).
- [ ] Run the whole offline suite and `ruff check .`. Commit `Wire the news recorder into the image, compose and docs`.
- [ ] Mutation check: remove the 2 x interval rule, the `recorded_at <= known_at` filter, the label `labelled_at <= known_at` filter, the append-only triggers and the 3-in-a-row threshold one at a time; each must fail a named test. Restore each.
- [ ] Push, open the PR against `main`.

---

# Phase 2: labels, API, backup

Branch `news-api` from `news-recorder` in `.claude/worktrees/news-api`.

## Task 2.1: `labels_after`

- [ ] Write failing tests: returns labels with `id > after` ordered by id, each with its item; filters `min_impact`, `markets`, `classifier_version`, `live_only` (default true); a label inside an uncommitted writer transaction is invisible to a second connection and shows after commit; ids grow in commit order when the classifier writes one label per transaction (documented in the docstring and pinned by a test that interleaves two write transactions).
- [ ] Implement. Commit `Add labels_after to the news store`.

## Task 2.2: Limiter and classifier

- [ ] Write failing tests with a stub model: valid JSON gives a label with `impact`, `markets` (`MNQ`, `MGC`, tickers) and the `classifier` and `classifier_version` (prompt hash); output that does not match the schema is retried once, then written as `unlabelled` with the error; a second call after a prompt change writes a new version and keeps the old label; the limiter paces at 25 requests a minute and its constant equals `daemons.news_watcher.MATERIALITY_RPM`; a missing `GROQ_API_KEY` raises naming it and is not swallowed.
- [ ] Implement `news/classifier.py` on `agent.groq_template.GroqModel` (as `Materiality_Classifier` is) with a new prompt and schema, and `news/limiter.py`. Commit `Add the Groq impact classifier for news items`.

## Task 2.3: Classifier loop in the recorder

- [ ] Write failing tests: every item with no label is labelled once, oldest first; one label per transaction; the loop survives a classifier failure (the label is `unlabelled`) and a store failure stops the process like any worker.
- [ ] Implement as one more thread in `news.recorder`. Commit `Label new news items in the recorder`.

## Task 2.4: Image and compose for the classifier

- [ ] Check `uv lock` with `openai` and `ollama` added to the `server` group. If the lock changes only those two entries, keep it and copy `agent/groq_template.py` and `agent/Materiality_Classifier.py`. If not, stop and report.
- [ ] Add `GROQ_API_KEY` to `news-recorder` in compose. Update the tests that pin the Dockerfile and the server group. Commit.

## Task 2.5: News API

**Files:** `news/api.py`, `testing/test_news_api.py`.

- [ ] Write failing tests with Starlette's `TestClient`: 401 without or with a wrong token on `/news`, `/news/labels`, `/news/coverage`; `/health` needs no token; `NEMO_NEWS_TOKEN` shorter than 24 characters or unset refuses to start; `/news` without `known_at` or `require` is 400; naive or bad timestamps are 400; `known_at` later than Nemo's now is 400; an unknown or empty `require` is 400; a required source with a gap is 409 with its name and span; an optional source with a gap answers 200 and is reported; every response carries `known_at` (Nemo's clock, injectable in tests) and `/news` echoes `as_of`; `/news/labels` returns only labels after `after`, ordered; `/health` is 200 only when every source had a successful poll in its last 3 intervals and 503 naming the source otherwise; the app opens `news.db` read-only (a write attempt through the app's connection fails).
- [ ] Implement with `tools.mcp_http.BearerAuthMiddleware` (exempt `/health`). Commit `Add the news API`.

## Task 2.6: Compose, docs and backup

- [ ] Write failing tests: `research.backup_job` copies `news.db` beside `pit.db` with the same empty-file refusal and 14-file window per store; a missing `news.db` is named; compose has `news-api` on `${NEMO_BIND_ADDR}:8817`, read-only volume, `NEMO_NEWS_TOKEN`, healthcheck on `/health`; `NEMO_NEWS_TOKEN` is in `.env.example` and named in `deploy/README.md`.
- [ ] Implement. Update `README.md` and `deploy/README.md`. Run the offline suite and `ruff check .`. Commit.
- [ ] Mutation check: drop the `require` filter on 409, the `live_only` default, the token check, the `known_at <= now` check; each must fail a named test.
- [ ] Push, open the PR with base `news-recorder`.
