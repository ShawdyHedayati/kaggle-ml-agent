import pytest

from kaggle_ml_agent.cli import build_parser, main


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
