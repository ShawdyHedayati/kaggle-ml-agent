"""Tests for the Area A planner and supervisor gates."""

from __future__ import annotations

import csv

import pytest

from kaggle_ml_agent.agents.llm_models import ExecutionPlan
from kaggle_ml_agent.agents.models import Decision, RunConfig, TaskType
from kaggle_ml_agent.agents.plan_generator import ProfileInput, generate_plan, offline_plan
from kaggle_ml_agent.agents.supervisors import review_plan, review_pre_execution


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


# --- offline planner -------------------------------------------------------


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


# --- plan gate -------------------------------------------------------------


def test_plan_gate_accepts_the_offline_plan(churn_profile, house_profile, config):
    """The offline planner should never make a plan its own gate rejects."""
    churn = offline_plan(churn_profile, config)
    house = offline_plan(house_profile, config)
    assert review_plan(churn, churn_profile, config).decision is Decision.ACCEPT
    assert review_plan(house, house_profile, config).decision is Decision.ACCEPT


def test_plan_gate_catches_unstratified_cv_on_imbalanced_data(churn_profile, config):
    """The spike finding, as a test."""
    plan = offline_plan(churn_profile, config)
    plan.cv.strategy = "KFold"
    review = review_plan(plan, churn_profile, config)
    assert review.decision is Decision.REVISE
    assert any("StratifiedKFold" in r for r in review.recommendations)


def test_plan_gate_catches_unstratified_split(churn_profile, config):
    plan = offline_plan(churn_profile, config)
    plan.split.stratify = False
    assert review_plan(plan, churn_profile, config).decision is Decision.REVISE


def test_plan_gate_allows_plain_kfold_on_balanced_data(churn_profile, config):
    """Stratification is the fix for imbalance, so a 50/50 target is fine."""
    balanced = churn_profile.model_copy(update={"minority_class_fraction": 0.48})
    plan = offline_plan(balanced, config)
    plan.cv.strategy = "KFold"
    plan.split.stratify = False
    assert review_plan(plan, balanced, config).decision is Decision.ACCEPT


def test_plan_gate_catches_mismatched_baseline(house_profile, config):
    plan = offline_plan(house_profile, config)
    plan.baseline = "DummyClassifier"
    review = review_plan(plan, house_profile, config)
    assert review.decision is Decision.REVISE
    assert any("DummyRegressor" in r for r in review.recommendations)


def test_plan_gate_counts_the_grid_not_the_parameters(house_profile, config):
    """Two parameters with four values each is 16 fits, not 2."""
    plan = offline_plan(house_profile, config)
    plan.candidates[1].param_grid = {
        "n_estimators": [50, 100, 200, 400],
        "max_depth": [5, 10, 20, None],
    }
    review = review_plan(plan, house_profile, config)
    assert review.decision is Decision.REVISE
    assert "16 combinations" in review.evidence[0]


def test_plan_gate_catches_missing_scaling(house_profile, config):
    plan = offline_plan(house_profile, config)
    plan.preprocessing.apply_scaling = False
    assert review_plan(plan, house_profile, config).decision is Decision.REVISE


def test_plan_gate_catches_a_seed_that_does_not_match_the_run(house_profile, config):
    """NFR-4. A plan with its own seed breaks reproducibility."""
    plan = offline_plan(house_profile, config)
    plan.split.random_state = 999
    review = review_plan(plan, house_profile, config)
    assert review.decision is Decision.REVISE
    assert any("999" in e for e in review.evidence)


def test_plan_gate_catches_classification_metrics_on_regression(house_profile, config):
    plan = offline_plan(house_profile, config)
    plan.cv.scoring = ["accuracy", "f1_macro"]
    assert review_plan(plan, house_profile, config).decision is Decision.REVISE


def test_plan_gate_rejects_once_the_budget_is_spent(churn_profile, config):
    """FR-008 wants exhausted revisions to be a terminal outcome."""
    plan = offline_plan(churn_profile, config)
    plan.cv.strategy = "KFold"
    review = review_plan(plan, churn_profile, config, iteration=config.max_iterations)
    assert review.decision is Decision.REJECT
    assert any("budget" in e for e in review.evidence)


# --- pre-execution gate ----------------------------------------------------


def test_accepts_a_good_plan(churn_profile, churn_csv, config):
    review = review_pre_execution(churn_csv, offline_plan(churn_profile, config))
    assert review.decision is Decision.ACCEPT
    assert review.gate == "pre_execution"


def test_rejects_missing_file(churn_profile, tmp_path, config):
    review = review_pre_execution(tmp_path / "nope.csv", offline_plan(churn_profile, config))
    assert review.decision is Decision.REJECT


def test_rejects_a_directory(churn_profile, tmp_path, config):
    review = review_pre_execution(tmp_path, offline_plan(churn_profile, config))
    assert review.decision is Decision.REJECT


def test_revises_when_target_missing(house_profile, churn_csv, config):
    """Fixable, so revise rather than reject. ask_user supplies the name."""
    review = review_pre_execution(churn_csv, offline_plan(house_profile, config))
    assert review.decision is Decision.REVISE
    assert "sale_price" in review.evidence[0]


def test_suggests_a_case_fix(churn_profile, churn_csv, config):
    plan = offline_plan(churn_profile, config)
    plan.framing.target_column = "CHURNED_NEXT_30D"
    review = review_pre_execution(churn_csv, plan)
    assert review.decision is Decision.REVISE
    assert "case" in review.recommendations[0]


def test_flags_target_in_excluded(churn_profile, churn_csv, config):
    plan = offline_plan(churn_profile, config)
    plan.framing.excluded_columns = ["churned_next_30d"]
    review = review_pre_execution(churn_csv, plan)
    assert review.decision is Decision.REVISE


def test_flags_unknown_excluded_column(churn_profile, churn_csv, config):
    plan = offline_plan(churn_profile, config)
    plan.framing.excluded_columns = ["not_a_real_column"]
    review = review_pre_execution(churn_csv, plan)
    assert review.decision is Decision.REVISE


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
