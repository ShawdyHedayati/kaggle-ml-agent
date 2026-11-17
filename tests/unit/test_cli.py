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


def test_main_runs_offline(cars_csv):
    assert main(["--dataset", str(cars_csv), "--target", "price"]) == 0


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
