"""The news recorder runs from the image the compose file names.

Checked here, because a recorder that imports in the test suite and not in the
image builds clean and then dies on its first start: the Dockerfile copies
directories one by one, and the image ships neither `daemons/` nor `agent/`.
"""
from __future__ import annotations

import pathlib
import re

import pytest
import yaml

REPO = pathlib.Path(__file__).resolve().parent.parent
DOCKERFILE = (REPO / "Dockerfile").read_text()
COMPOSE = yaml.safe_load((REPO / "deploy" / "docker-compose.yml").read_text())
SERVICES = COMPOSE["services"]


def test_the_base_stage_copies_news_and_the_runtime_stage_carries_it():
    assert re.search(r"^COPY news/ \./news/$", DOCKERFILE, re.M)
    assert re.search(r"^COPY --from=base /app/news /app/news$", DOCKERFILE, re.M)


def test_the_build_imports_the_classifier():
    block = DOCKERFILE.split("RUN python -c", 1)[1].split("\n\n", 1)[0]
    assert "'news.classifier'" in block


def test_the_build_imports_the_recorder_and_every_adapter():
    block = DOCKERFILE.split("RUN python -c", 1)[1].split("\n\n", 1)[0]
    for module in ("news.recorder", "news.sources.finnhub_general",
                   "news.sources.rss", "news.sources.edgar_8k",
                   "news.sources.gdelt"):
        assert f"'{module}'" in block, f"the build does not import {module}"


def test_nothing_in_news_imports_what_the_image_does_not_ship():
    """`daemons/` and `agent/` are not in the image, and `feedparser`, `yaml`,
    `openai` and `ollama` are not installed."""
    banned = ("daemons", "agent", "feedparser", "yaml", "openai", "ollama", "groq")
    pattern = re.compile(
        r"^\s*(?:from|import)\s+(" + "|".join(banned) + r")\b", re.M)
    for path in (REPO / "news").rglob("*.py"):
        found = pattern.findall(path.read_text())
        assert not found, f"{path.relative_to(REPO)} imports {found}"


@pytest.fixture(scope="module")
def recorder():
    return SERVICES["news-recorder"]


def test_the_recorder_is_always_on(recorder):
    assert recorder["restart"] == "unless-stopped"
    assert "profiles" not in recorder, "a profile would keep `up -d` from starting it"
    assert recorder["mem_limit"]
    assert "ports" not in recorder


def test_the_recorder_runs_the_module_from_the_shared_image(recorder):
    assert recorder["image"] == "${NEMO_IMAGE:-nemo-data:local}"
    assert recorder["entrypoint"] == ["python", "-m", "news.recorder"]


def test_the_recorder_holds_only_the_keys_it_reads(recorder):
    assert set(recorder["environment"]) == {
        "TZ", "NEMO_NEWS_DB", "SEC_EMAIL", "NAME", "FINNHUB_API_KEY",
        "GROQ_API_KEY", "NEMO_DISCORD_OPS_WEBHOOK_URL"}


def test_the_recorder_writes_news_db_to_the_volume_the_backup_reads(recorder):
    from research import backup_job

    path = recorder["environment"]["NEMO_NEWS_DB"]
    assert str(backup_job.NEWS_SOURCE) == path
    assert "research-data:/app/data" in recorder["volumes"]
    assert path.startswith("/app/data/")
    backup = SERVICES["research-backup"]
    assert "research-data:/app/data" in backup["volumes"]
    assert str(backup_job.SOURCE).startswith("/app/data/")


def test_the_recorder_has_time_to_finish_a_poll_before_it_is_killed(recorder):
    """A GDELT poll is four requests five seconds apart, each with a time-out."""
    grace = recorder["stop_grace_period"]
    assert grace.endswith("s") and int(grace[:-1]) >= 30


def test_the_recorder_is_healthy_only_while_every_source_is_being_polled(recorder):
    check = recorder["healthcheck"]
    assert check["test"] == ["CMD", "python", "-m", "news.recorder", "--health"]
    assert int(check["start_period"].rstrip("s")) >= 120, \
        "the first poll of every source, GDELT's spaced requests included"
