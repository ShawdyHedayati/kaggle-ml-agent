"""Tests for the offline planner and the plan schema."""

from __future__ import annotations

import pytest

from kaggle_ml_agent.agents.llm_models import ExecutionPlan
from kaggle_ml_agent.agents.models import RunConfig
from kaggle_ml_agent.agents.plan_generator import generate_plan, offline_plan


def test_offline_plan_is_deterministic(churn_profile, config):
    """NFR-4. Same input, same plan, every time."""
    assert offline_plan(churn_profile, config) == offline_plan(churn_profile, config)


def test_classification_always_stratifies(churn_profile, config):
    """The thing the Sprint 0 spike caught the models getting wrong."""
    plan = offline_plan(churn_profile, config)
    assert plan.cv.strategy == "StratifiedKFold"
    assert plan.split.stratify is True


def test_regression_does_not_stratify(house_profile, config):
    plan = offline_plan(house_profile, config)
    assert plan.cv.strategy == "KFold"
    assert plan.split.stratify is False


def test_baseline_matches_task(churn_profile, house_profile, config):
    """FR-007."""
    assert offline_plan(churn_profile, config).baseline == "DummyClassifier"
    assert offline_plan(house_profile, config).baseline == "DummyRegressor"


def test_scaling_reason_is_true(churn_profile, config):
    """FR-010 wants the reason recorded, and it should match the decision."""
    plan = offline_plan(churn_profile, config)
    assert plan.preprocessing.apply_scaling is True
    assert "distance" in plan.preprocessing.scaling_reason


def test_split_seed_comes_from_config(churn_profile):
    """The plan records the seed the run was configured with, not a literal."""
    plan = offline_plan(churn_profile, RunConfig(dataset="x.csv", seed=7))
    assert plan.split.random_state == 7
    assert plan.split.test_size == 0.2


def test_search_budget_is_capped(churn_profile, config):
    """Calibration FR-4.1."""
    assert offline_plan(churn_profile, config).cv.max_param_combinations <= 10


def test_live_provider_not_implemented_yet(churn_profile):
    live = RunConfig(dataset="x.csv", provider="gemini-3.8-flash")
    with pytest.raises(NotImplementedError):
        generate_plan(churn_profile, live)


def test_plan_schema_refuses_an_estimator_outside_the_allowlist(churn_profile, config):
    """NFR-003. The validators have to refuse bad values, not just accept good ones."""
    plan = offline_plan(churn_profile, config)
    bad = plan.model_dump()
    bad["candidates"][0]["estimator"] = "XGBoost"
    with pytest.raises(ValueError):
        ExecutionPlan.model_validate(bad)


def test_plan_schema_refuses_a_fold_count_outside_the_calibration(churn_profile, config):
    plan = offline_plan(churn_profile, config)
    bad = plan.model_dump()
    bad["cv"]["n_splits"] = 7
    with pytest.raises(ValueError):
        ExecutionPlan.model_validate(bad)


def test_plan_schema_refuses_an_oversized_search_budget(churn_profile, config):
    plan = offline_plan(churn_profile, config)
    bad = plan.model_dump()
    bad["cv"]["max_param_combinations"] = 50
    with pytest.raises(ValueError):
        ExecutionPlan.model_validate(bad)


def test_offline_plan_puts_f1_first_on_imbalanced_data(churn_profile, config):
    plan = offline_plan(churn_profile, config)
    assert plan.cv.scoring[0] == "f1_macro"
    assert "accuracy" in plan.cv.scoring
