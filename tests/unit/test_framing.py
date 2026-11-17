import pandas as pd
import pytest

from kaggle_ml_agent.agents.models import TaskType
from kaggle_ml_agent.ml_tools import registry
from kaggle_ml_agent.ml_tools.eda import load_csv, profile_dataset
from kaggle_ml_agent.ml_tools.framing import infer_task


def _profile(y, **extra):
    n = len(y)
    return profile_dataset(
        pd.DataFrame({"x": [i % 4 for i in range(n)], "y": y, **extra}), target="y"
    )


def test_registered():
    assert "infer_task" in registry.list_tools()


def test_fixture_is_regression(cars_csv):
    result = infer_task(profile_dataset(load_csv(cars_csv), target="price"))

    assert result.task_type is TaskType.REGRESSION
    assert not result.needs_confirmation
    assert result.categorical_columns == ["make", "fuel"]


@pytest.mark.parametrize(
    ("y", "task", "confirm"),
    [
        (["a", "b", "c"] * 10, TaskType.CLASSIFICATION, False),
        ([0, 1] * 15, TaskType.CLASSIFICATION, False),
        ([1, 2, 3, 4, 5] * 6, TaskType.CLASSIFICATION, True),
        ([i * 1.5 for i in range(30)], TaskType.REGRESSION, False),
    ],
)
def test_framing_rules(y, task, confirm):
    result = infer_task(_profile(y))

    assert result.task_type is task
    assert result.needs_confirmation is confirm
    assert result.reason and result.evidence


def test_override_resolves_ambiguity():
    result = infer_task(_profile([1, 2, 3, 4, 5] * 6), task=TaskType.REGRESSION)

    assert result.task_type is TaskType.REGRESSION
    assert not result.needs_confirmation
    assert "user chose" in result.reason


@pytest.mark.parametrize(
    ("y", "task", "message"),
    [
        (["a", "b"] * 15, TaskType.REGRESSION, "not numeric"),
        ([i * 1.5 for i in range(30)], TaskType.CLASSIFICATION, "distinct values"),
    ],
)
def test_override_must_fit_target(y, task, message):
    with pytest.raises(ValueError, match=message):
        infer_task(_profile(y), task=task)


@pytest.mark.parametrize(
    ("y", "message"),
    [
        ([7] * 30, "single value"),
        ([f"${i}" for i in range(30)], "coerce_numeric_columns"),
        ([f"id-{i}" for i in range(30)], "not supported targets"),
    ],
)
def test_unsupported_targets_are_refused(y, message):
    with pytest.raises(ValueError, match=message):
        infer_task(_profile(y))


def test_no_target_selected():
    profile = profile_dataset(pd.DataFrame({"x": [1, 2], "y": [1.0, 2.5]}))

    with pytest.raises(ValueError, match="No target selected"):
        infer_task(profile)


def test_no_features_left():
    df = pd.DataFrame({"row_id": range(1, 31), "y": [i * 1.5 for i in range(30)]})

    with pytest.raises(ValueError, match="No usable feature columns"):
        infer_task(profile_dataset(df, target="y"))
