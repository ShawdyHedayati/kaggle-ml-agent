"""NFR-006: secrets never reach run artifacts (#24).

Fake keys are set in the environment, then the harness runs offline and with a
Gemini planner that fails while carrying the key in its error. No file in the run
folder may contain a key. Uses the linear runner, so it needs no network.
"""

import sys
import types
from pathlib import Path

import pytest
from pydantic_ai.exceptions import ModelHTTPError

from kaggle_ml_agent.agents import workflow_harness as harness
from kaggle_ml_agent.agents.models import RunConfig

FAKE_SECRETS = {
    "GEMINI_API_KEY": "AIzaFAKE-gemini-key-0123456789",  # pragma: allowlist secret
    "KAGGLE_KEY": "fake-kaggle-key-abcdef0123456789",  # pragma: allowlist secret
    "KAGGLE_API_TOKEN": "fake-kaggle-token-9876543210",  # pragma: allowlist secret
}


@pytest.fixture
def fake_keys(monkeypatch):
    for name, value in FAKE_SECRETS.items():
        monkeypatch.setenv(name, value)
    return FAKE_SECRETS


def _leaks(run_dir: Path) -> list[str]:
    """Every (file, secret name) pair where a fake key shows up in the run folder."""
    found = []
    for path in sorted(p for p in run_dir.rglob("*") if p.is_file()):
        text = path.read_bytes().decode("utf-8", errors="replace")
        found += [f"{path.name}: {name}" for name, value in FAKE_SECRETS.items() if value in text]
    return found


@pytest.mark.integration
def test_offline_run_writes_no_secrets(cars_csv, tmp_path, fake_keys):
    config = RunConfig(dataset=str(cars_csv), target="price")

    result = harness.run(config, tmp_path, None, runner="linear")

    assert result.status == "completed"
    assert _leaks(result.run_dir) == []


@pytest.mark.integration
def test_unexpected_planner_error_with_a_key_is_logged_by_class_only(
    cars_csv, tmp_path, monkeypatch, fake_keys
):
    async def leaky(*args, **kwargs):
        raise RuntimeError(f"request failed for key={fake_keys['GEMINI_API_KEY']}")

    monkeypatch.setattr(harness, "_gemini_plan", leaky)
    config = RunConfig(dataset=str(cars_csv), target="price", provider="gemini")

    result = harness.run(config, tmp_path, None, runner="linear")

    assert result.status == "failed"
    assert result.summary["message"] == "Unexpected RuntimeError during plan."
    assert _leaks(result.run_dir) == []


@pytest.mark.integration
def test_provider_http_error_body_with_a_key_stays_out(cars_csv, tmp_path, monkeypatch, fake_keys):
    # Real `_gemini_plan`, with the Google client swapped for offline fakes and the
    # planner raising an HTTP error whose body echoes the key.
    class FakeProvider:
        def __init__(self, api_key):
            self.api_key = api_key

        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc):
            return False

    models = types.ModuleType("pydantic_ai.models.google")
    models.GoogleModel = lambda name, provider: object()
    providers = types.ModuleType("pydantic_ai.providers.google")
    providers.GoogleProvider = FakeProvider
    monkeypatch.setitem(sys.modules, "pydantic_ai.models.google", models)
    monkeypatch.setitem(sys.modules, "pydantic_ai.providers.google", providers)

    async def http_error(*args, **kwargs):
        raise ModelHTTPError(
            status_code=500, model_name="gemini-test", body={"key": fake_keys["GEMINI_API_KEY"]}
        )

    monkeypatch.setattr(harness, "agenerate_plan", http_error)
    config = RunConfig(dataset=str(cars_csv), target="price", provider="gemini")

    result = harness.run(config, tmp_path, None, runner="linear")

    assert result.status == "failed"
    assert result.summary["failure_class"] == "model"
    assert result.summary["message"] == "Gemini planning failed with HTTP 500."
    assert _leaks(result.run_dir) == []
