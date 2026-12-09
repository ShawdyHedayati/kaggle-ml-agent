import json
from pathlib import Path

import pytest
from google.genai.models import AsyncModels
from google.genai.types import Candidate, Content, FinishReason, GenerateContentResponse, Part

from kaggle_ml_agent.agents.models import RunConfig, TaskType
from kaggle_ml_agent.agents.plan_generator import ProfileInput, offline_plan
from kaggle_ml_agent.cli import (
    DEFAULT_ROOT,
    SNAPSHOT_FILE,
    RunLocation,
    build_parser,
    main,
    run_location,
)


def test_mandatory_flags_parse():
    args = build_parser().parse_args(
        ["--dataset", "d.csv", "--provider", "ollama", "--max-iterations", "5"]
    )
    assert args.dataset == "d.csv" and args.provider == "ollama" and args.max_iterations == 5


def test_dataset_is_required():
    with pytest.raises(SystemExit):
        build_parser().parse_args([])


def test_main_runs_offline(cars_csv, tmp_path, capsys):
    state_file = tmp_path / "demo" / SNAPSHOT_FILE
    args = ["--dataset", str(cars_csv), "--target", "price", "--state-file", str(state_file)]
    assert main(args) == 0
    out = capsys.readouterr().out
    assert "run demo: completed" in out
    assert "Ridge" in out
    assert (tmp_path / "demo" / "report.md").exists()


@pytest.mark.parametrize(
    ("runner", "configured_model", "expected_model"),
    [
        ("linear", "", "gemini-flash-latest"),
        ("graph", "gemini-test-pinned", "gemini-test-pinned"),
    ],
)
def test_main_runs_gemini_offline_with_mocked_response(
    cars_csv, tmp_path, monkeypatch, runner, configured_model, expected_model
):
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.setenv("GEMINI_MODEL", configured_model)
    profile = ProfileInput(
        target_column="price",
        task_type=TaskType.REGRESSION,
        numeric_columns=[],
        categorical_columns=[],
        n_rows=48,
    )
    proposal = offline_plan(profile, RunConfig(dataset=str(cars_csv)))
    proposal.cv.scoring = ["neg_root_mean_squared_error", "neg_mean_absolute_error", "r2"]
    invalid = proposal.model_copy(update={"baseline": "DummyClassifier"})
    replies = [invalid, proposal] if runner == "graph" else [proposal]
    prompts = []

    async def generate_content(self, *, model, contents, config):
        assert model == expected_model
        last = contents[-1]
        if isinstance(last, dict):
            prompts.append(last["parts"][0]["text"])
        else:
            prompts.append(last.parts[0].text)
        reply = replies.pop(0)
        return GenerateContentResponse(
            candidates=[
                Candidate(
                    content=Content(role="model", parts=[Part(text=reply.model_dump_json())]),
                    finish_reason=FinishReason.STOP,
                )
            ]
        )

    monkeypatch.setattr(AsyncModels, "generate_content", generate_content)
    state_file = tmp_path / "gemini" / SNAPSHOT_FILE
    args = ["--dataset", str(cars_csv), "--target", "price", "--state-file", str(state_file)]

    assert main([*args, "--provider", "gemini", "--runner", runner]) == 0
    assert not replies
    assert "Target column: price" in prompts[0]
    if runner == "graph":
        assert "DummyClassifier" in prompts[1]
        assert "Round 1" in prompts[1]
    summary = json.loads(state_file.with_name("summary.json").read_text(encoding="utf-8"))
    assert summary["provider"] == "gemini"
    assert summary["planner_model"] == expected_model
    assert summary["plan"]["scoring"][0] == "neg_root_mean_squared_error"


def test_main_reports_missing_gemini_key(cars_csv, tmp_path, capsys, monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "")
    state_file = tmp_path / "no-key" / SNAPSHOT_FILE
    args = ["--dataset", str(cars_csv), "--target", "price", "--state-file", str(state_file)]
    assert main([*args, "--provider", "gemini"]) == 4
    assert "Set GEMINI_API_KEY" in capsys.readouterr().out
    summary = json.loads(state_file.with_name("summary.json").read_text(encoding="utf-8"))
    assert summary["failure_class"] == "configuration"


def test_main_exit_code_when_target_missing(cars_csv, tmp_path, capsys):
    state_file = tmp_path / "ask" / SNAPSHOT_FILE
    assert main(["--dataset", str(cars_csv), "--state-file", str(state_file)]) == 3
    assert "--target" in capsys.readouterr().out


def test_main_resumes_a_paused_run_with_the_answer(cars_csv, tmp_path, capsys):
    args = ["--dataset", str(cars_csv), "--state-file", str(tmp_path / "ask" / SNAPSHOT_FILE)]
    assert main(args) == 3
    assert f"--state-file {tmp_path / 'ask' / SNAPSHOT_FILE}" in capsys.readouterr().out
    assert main([*args, "--target", "price"]) == 0
    assert "completed" in capsys.readouterr().out


def test_main_refuses_to_reuse_a_run(cars_csv, tmp_path, capsys):
    args = ["--dataset", str(cars_csv), "--target", "price"]
    args += ["--state-file", str(tmp_path / "r1" / SNAPSHOT_FILE)]
    assert main(args) == 0
    assert main(args) == 4
    assert "already exists" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("value", "root", "run_id"),
    [
        ("artifacts/demo/scratchpad.json", Path("artifacts"), "demo"),
        ("runs/abc123/scratchpad.json", Path("runs"), "abc123"),
        ("demo/scratchpad.json", Path("."), "demo"),
    ],
)
def test_state_file_maps_to_store_root_and_run_id(value, root, run_id):
    args = build_parser().parse_args(["--dataset", "d.csv", "--state-file", value])
    location = run_location(args.state_file)
    assert location == RunLocation(root, run_id)
    assert location.snapshot_path == root / run_id / SNAPSHOT_FILE


def test_omitted_state_file_means_new_run():
    args = build_parser().parse_args(["--dataset", "d.csv"])
    location = run_location(args.state_file)
    assert location == RunLocation(DEFAULT_ROOT, None)
    assert location.snapshot_path is None


@pytest.mark.parametrize(
    "value",
    [
        "artifacts/state.json",  # store only knows scratchpad.json
        "scratchpad.json",  # no run folder
        "./scratchpad.json",
        "artifacts/../scratchpad.json",
    ],
)
def test_bad_state_file_is_a_usage_error(value, capsys):
    with pytest.raises(SystemExit) as exc:
        build_parser().parse_args(["--dataset", "d.csv", "--state-file", value])
    assert exc.value.code == 2
    assert "--state-file" in capsys.readouterr().err


def test_main_loads_a_dotenv_without_overriding(cars_csv, tmp_path, monkeypatch):
    import os

    (tmp_path / ".env").write_text(
        "KMA_FROM_DOTENV=yes\nKMA_ALREADY_SET=dotenv\n", encoding="utf-8"
    )
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("KMA_FROM_DOTENV", raising=False)
    monkeypatch.setenv("KMA_ALREADY_SET", "shell")
    state_file = tmp_path / "env" / SNAPSHOT_FILE
    try:
        main(["--dataset", str(cars_csv), "--target", "price", "--state-file", str(state_file)])
        assert os.environ["KMA_FROM_DOTENV"] == "yes"
        assert os.environ["KMA_ALREADY_SET"] == "shell"
    finally:
        os.environ.pop("KMA_FROM_DOTENV", None)


def test_runner_defaults_to_linear_and_accepts_graph():
    assert build_parser().parse_args(["--dataset", "d.csv"]).runner == "linear"
    args = build_parser().parse_args(["--dataset", "d.csv", "--runner", "graph"])
    assert args.runner == "graph"
