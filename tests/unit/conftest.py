"""Shared fixtures for the Area A planner and gate tests."""

from __future__ import annotations

import csv

import pytest

from kaggle_ml_agent.agents.models import RunConfig, TaskType
from kaggle_ml_agent.agents.plan_generator import ProfileInput


@pytest.fixture
def config():
    return RunConfig(dataset="churn.csv")


@pytest.fixture
def churn_profile():
    return ProfileInput(
        target_column="churned_next_30d",
        task_type=TaskType.CLASSIFICATION,
        numeric_columns=["monthly_charge", "tenure_months"],
        categorical_columns=["plan_tier", "device_type"],
        n_rows=48213,
        minority_class_fraction=0.11,
    )


@pytest.fixture
def house_profile():
    return ProfileInput(
        target_column="sale_price",
        task_type=TaskType.REGRESSION,
        numeric_columns=["sqft", "year_built"],
        categorical_columns=["neighborhood"],
        n_rows=1460,
    )


@pytest.fixture
def churn_csv(tmp_path):
    path = tmp_path / "churn.csv"
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["customer_id", "monthly_charge", "plan_tier", "churned_next_30d"])
        w.writerow(["c1", "42.0", "basic", "0"])
    return path
