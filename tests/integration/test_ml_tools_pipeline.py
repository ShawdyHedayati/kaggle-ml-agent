"""Sprint 1 goal: the deterministic pipeline runs end to end with no graph and no LLM."""

import pytest

from kaggle_ml_agent.agents.models import TaskType
from kaggle_ml_agent.ml_tools import registry
from kaggle_ml_agent.ml_tools.diagnostics import diagnose
from kaggle_ml_agent.ml_tools.eda import load_csv, profile_dataset
from kaggle_ml_agent.ml_tools.framing import infer_task
from kaggle_ml_agent.ml_tools.metrics import evaluate
from kaggle_ml_agent.ml_tools.modeling import build_baseline, search_and_fit
from kaggle_ml_agent.ml_tools.preprocessing import build_preprocessor, split_data

CANDIDATES = [
    ("Ridge", {"alpha": [0.1, 1.0, 10.0]}),
    ("RandomForest", {"n_estimators": [50], "max_depth": [5, None]}),
]


def _run(path):
    df = load_csv(path)
    framing = infer_task(profile_dataset(df, target="price"))
    split = split_data(df, framing)
    pre = build_preprocessor(framing.numeric_columns, framing.categorical_columns)
    reports = {}
    for name, grid in [(build_baseline(framing.task_type), None), *CANDIDATES]:
        reports[name] = evaluate(search_and_fit(split, pre, name, grid), split)
    return framing, split, reports


@pytest.mark.integration
def test_fixture_pipeline_end_to_end(cars_csv):
    framing, split, reports = _run(cars_csv)

    assert framing.task_type is TaskType.REGRESSION
    assert split.summary.random_state == 42
    assert set(reports) == {"DummyRegressor", "Ridge", "RandomForest"}
    for report in reports.values():
        assert {m.name for m in report.metrics} == {"mae", "rmse", "r2"}
    assert reports["Ridge"].value("mae") < reports["DummyRegressor"].value("mae")


@pytest.mark.integration
def test_fixture_pipeline_is_reproducible(cars_csv):
    _, _, first = _run(cars_csv)
    _, _, second = _run(cars_csv)

    assert {k: v.model_dump() for k, v in first.items()} == {
        k: v.model_dump() for k, v in second.items()
    }


@pytest.mark.integration
def test_every_sprint1_tool_is_registered():
    expected = {
        "load_csv",
        "coerce_numeric_columns",
        "profile_dataset",
        "infer_task",
        "build_preprocessor",
        "split_data",
        "build_baseline",
        "search_and_fit",
        "evaluate",
        "feature_importances",
        "diagnose",
    }
    assert expected <= set(registry.list_tools())


@pytest.mark.integration
def test_fixture_diagnostics_compare_candidates(cars_csv):
    _, _, reports = _run(cars_csv)
    baseline = reports.pop("DummyRegressor")

    result = diagnose(baseline, list(reports.values()))

    assert result.metric == "r2"
    assert result.best in {"Ridge", "RandomForest"}
    assert all(d.beats_baseline for d in result.candidates)
    # The fixture is tiny, so the verdict must say the test set is too small to trust.
    assert not result.trustworthy
    assert any("test rows" in r for r in result.reasons)
