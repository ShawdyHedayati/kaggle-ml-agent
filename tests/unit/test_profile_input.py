"""Building the planner input from Area C's real profile and framing (ADR 0003)."""

from __future__ import annotations

import pandas as pd
import pytest

from kaggle_ml_agent.agents.models import Decision, RunConfig, TaskType
from kaggle_ml_agent.agents.plan_generator import is_imbalanced, offline_plan, profile_input_from
from kaggle_ml_agent.agents.supervisors import review_plan
from kaggle_ml_agent.ml_tools.eda import profile_dataset
from kaggle_ml_agent.ml_tools.framing import infer_task


def _churn() -> pd.DataFrame:
    # 100 rows, 11 positive: the same 11% split as the spike.
    return pd.DataFrame(
        {
            "monthly_charge": [float(20 + i % 50) for i in range(100)],
            "plan_tier": ["basic", "pro", "max", "basic"] * 25,
            "churned": ["yes" if i < 11 else "no" for i in range(100)],
        }
    )


def _houses() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "sqft": [float(800 + 13 * i) for i in range(60)],
            "neighborhood": ["north", "south", "east"] * 20,
            "price": [float(100_000 + 1_731 * i) for i in range(60)],
        }
    )


def test_classification_profile_carries_over():
    profile = profile_dataset(_churn(), target="churned")
    planner_input = profile_input_from(profile, infer_task(profile))

    assert planner_input.task_type is TaskType.CLASSIFICATION
    assert planner_input.target_column == "churned"
    assert planner_input.n_rows == 100
    assert planner_input.n_classes == 2
    assert planner_input.minority_class_fraction == pytest.approx(0.11)
    assert is_imbalanced(planner_input)


def test_regression_profile_carries_over():
    profile = profile_dataset(_houses(), target="price")
    planner_input = profile_input_from(profile, infer_task(profile))

    assert planner_input.task_type is TaskType.REGRESSION
    assert planner_input.numeric_columns == ["sqft"]
    assert planner_input.categorical_columns == ["neighborhood"]
    assert not is_imbalanced(planner_input)


def test_plan_from_real_profile_passes_plan_gate():
    config = RunConfig(dataset="churn.csv")
    profile = profile_dataset(_churn(), target="churned")
    planner_input = profile_input_from(profile, infer_task(profile))

    review = review_plan(offline_plan(planner_input, config), planner_input, config)

    assert review.decision is Decision.ACCEPT


def test_unconfirmed_framing_is_refused():
    # A 1 to 5 rating could be classes or a count, so infer_task asks to confirm it.
    df = pd.DataFrame({"x": [float(i) for i in range(40)], "stars": [i % 5 + 1 for i in range(40)]})
    profile = profile_dataset(df, target="stars")
    framing = infer_task(profile)
    assert framing.needs_confirmation

    with pytest.raises(ValueError, match="confirm"):
        profile_input_from(profile, framing)


def test_mismatched_target_is_refused():
    churn = profile_dataset(_churn(), target="churned")
    houses = profile_dataset(_houses(), target="price")

    with pytest.raises(ValueError, match="doesn't match"):
        profile_input_from(churn, infer_task(houses))
