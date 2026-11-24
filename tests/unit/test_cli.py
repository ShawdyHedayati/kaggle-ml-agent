from pathlib import Path

import pytest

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


def test_main_exit_code_when_target_missing(cars_csv, tmp_path, capsys):
    state_file = tmp_path / "ask" / SNAPSHOT_FILE
    assert main(["--dataset", str(cars_csv), "--state-file", str(state_file)]) == 3
    assert "--target" in capsys.readouterr().out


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
