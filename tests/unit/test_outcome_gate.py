"""Tests for the outcome gate."""

from __future__ import annotations

from kaggle_ml_agent.agents.models import Decision, TaskType
from kaggle_ml_agent.agents.plan_generator import offline_plan
from kaggle_ml_agent.agents.supervisors import EvaluationInput, MetricInput, review_outcome


def _regression(estimator, r2, mae=10.0, rmse=15.0):
    return EvaluationInput(
        estimator=estimator,
        task_type=TaskType.REGRESSION,
        n_test=292,
        metrics=[
            MetricInput(name="mae", value=mae),
            MetricInput(name="rmse", value=rmse),
            MetricInput(name="r2", value=r2),
        ],
    )


def _classification(estimator, balanced):
    return EvaluationInput(
        estimator=estimator,
        task_type=TaskType.CLASSIFICATION,
        n_test=9643,
        metrics=[
            MetricInput(name="accuracy", value=0.89),
            MetricInput(name="balanced_accuracy", value=balanced),
            MetricInput(name="f1_macro", value=0.6),
        ],
    )


def _house_results():
    """Ridge and RandomForest from the offline plan, both beating the mean."""
    return [_regression("Ridge", 0.71), _regression("RandomForest", 0.82)]


def test_outcome_gate_accepts_a_good_regression_run(house_profile, config):
    plan = offline_plan(house_profile, config)
    review = review_outcome(_house_results(), _regression("DummyRegressor", 0.0), plan, config)
    assert review.decision is Decision.ACCEPT
    assert any("RandomForest" in e for e in review.evidence)


def test_outcome_gate_accepts_a_good_classification_run(churn_profile, config):
    plan = offline_plan(churn_profile, config)
    candidates = [
        _classification("LogisticRegression", 0.71),
        _classification("RandomForest", 0.68),
    ]
    review = review_outcome(candidates, _classification("DummyClassifier", 0.5), plan, config)
    assert review.decision is Decision.ACCEPT


def test_outcome_gate_catches_no_better_than_baseline(churn_profile, config):
    """On an 11% class, a model that only predicts the majority ties the dummy."""
    plan = offline_plan(churn_profile, config)
    candidates = [
        _classification("LogisticRegression", 0.5),
        _classification("RandomForest", 0.5),
    ]
    review = review_outcome(candidates, _classification("DummyClassifier", 0.5), plan, config)
    assert review.decision is Decision.REVISE
    assert any("doesn't beat" in e for e in review.evidence)


def test_outcome_gate_catches_negative_r2(house_profile, config):
    """FR-6.1 names R2 below 0 as a retry."""
    plan = offline_plan(house_profile, config)
    candidates = [_regression("Ridge", -0.4), _regression("RandomForest", -0.1)]
    review = review_outcome(candidates, _regression("DummyRegressor", -0.2), plan, config)
    assert review.decision is Decision.REVISE
    assert any("below 0" in e for e in review.evidence)


def test_outcome_gate_retries_on_a_step_error(house_profile, config):
    plan = offline_plan(house_profile, config)
    review = review_outcome(
        _house_results(),
        _regression("DummyRegressor", 0.0),
        plan,
        config,
        errors=["RandomForest fit raised MemoryError"],
    )
    assert review.decision is Decision.REVISE
    assert any("MemoryError" in e for e in review.evidence)


def test_outcome_gate_rejects_once_the_budget_is_spent(house_profile, config):
    plan = offline_plan(house_profile, config)
    candidates = [_regression("Ridge", -0.4), _regression("RandomForest", -0.1)]
    review = review_outcome(
        candidates,
        _regression("DummyRegressor", 0.0),
        plan,
        config,
        iteration=config.max_iterations,
    )
    assert review.decision is Decision.REJECT
    assert any("budget spent" in e for e in review.evidence)


def test_outcome_gate_catches_a_planned_model_with_no_result(house_profile, config):
    plan = offline_plan(house_profile, config)
    review = review_outcome(
        [_regression("RandomForest", 0.82)], _regression("DummyRegressor", 0.0), plan, config
    )
    assert review.decision is Decision.REVISE
    assert any("Ridge was planned" in e for e in review.evidence)


def test_outcome_gate_catches_a_model_that_was_not_planned(house_profile, config):
    """A result for a model the plan never asked for doesn't get counted."""
    plan = offline_plan(house_profile, config)
    candidates = [*_house_results(), _regression("Lasso", 0.9)]
    review = review_outcome(candidates, _regression("DummyRegressor", 0.0), plan, config)
    assert review.decision is Decision.REVISE
    assert any("Lasso was evaluated but isn't in the plan" in e for e in review.evidence)


def test_outcome_gate_catches_the_wrong_baseline(house_profile, config):
    plan = offline_plan(house_profile, config)
    review = review_outcome(_house_results(), _regression("Ridge", 0.0), plan, config)
    assert review.decision is Decision.REVISE
    assert any("DummyRegressor" in r for r in review.recommendations)


def test_outcome_gate_catches_a_missing_metric(house_profile, config):
    plan = offline_plan(house_profile, config)
    ridge = _regression("Ridge", 0.71)
    ridge.metrics = [m for m in ridge.metrics if m.name != "rmse"]
    review = review_outcome(
        [ridge, _regression("RandomForest", 0.82)],
        _regression("DummyRegressor", 0.0),
        plan,
        config,
    )
    assert review.decision is Decision.REVISE
    assert any("no rmse" in e for e in review.evidence)


def test_outcome_gate_catches_a_blank_metric_with_no_reason(house_profile, config):
    """FR-014: unavailable is fine with a reason, never silently blank."""
    plan = offline_plan(house_profile, config)
    ridge = _regression("Ridge", 0.71)
    ridge.metrics[0] = MetricInput(name="mae", value=None)
    review = review_outcome(
        [ridge, _regression("RandomForest", 0.82)],
        _regression("DummyRegressor", 0.0),
        plan,
        config,
    )
    assert review.decision is Decision.REVISE
    assert any("blank with no reason" in e for e in review.evidence)


def test_outcome_gate_allows_a_blank_metric_with_a_reason(churn_profile, config):
    """A dummy that never predicts one class has no defined precision, and says so."""
    plan = offline_plan(churn_profile, config)
    dummy = _classification("DummyClassifier", 0.5)
    dummy.metrics.append(
        MetricInput(
            name="precision_macro",
            value=None,
            unavailable_reason="undefined for classes ['1'] (never predicted or not in test set)",
        )
    )
    candidates = [
        _classification("LogisticRegression", 0.71),
        _classification("RandomForest", 0.68),
    ]
    assert review_outcome(candidates, dummy, plan, config).decision is Decision.ACCEPT


def test_outcome_gate_catches_a_result_for_the_wrong_task(house_profile, config):
    plan = offline_plan(house_profile, config)
    candidates = [_regression("Ridge", 0.71), _classification("RandomForest", 0.8)]
    review = review_outcome(candidates, _regression("DummyRegressor", 0.0), plan, config)
    assert review.decision is Decision.REVISE
    assert any("evaluated as classification" in e for e in review.evidence)


def test_outcome_gate_reads_area_c_evaluation_report_fields(house_profile, config):
    """Same shape as Area C's EvaluationReport.model_dump(), so no renaming."""
    report = {
        "estimator": "RandomForest",
        "task_type": "regression",
        "n_test": 292,
        "metrics": [
            {"name": "mae", "value": 9.1, "unavailable_reason": None},
            {"name": "rmse", "value": 13.2, "unavailable_reason": None},
            {"name": "r2", "value": 0.82, "unavailable_reason": None},
        ],
        "cv_scores": {"mae": {"mean": 9.4, "std": 0.6, "folds": [8.9, 9.3, 10.0]}},
    }
    forest = EvaluationInput.model_validate(report)
    plan = offline_plan(house_profile, config)
    review = review_outcome(
        [_regression("Ridge", 0.71), forest], _regression("DummyRegressor", 0.0), plan, config
    )
    assert review.decision is Decision.ACCEPT


def test_outcome_gate_catches_no_candidate_with_a_compare_metric(house_profile, config):
    plan = offline_plan(house_profile, config)
    candidates = _house_results()
    for c in candidates:
        c.metrics[2] = MetricInput(name="r2", value=None, unavailable_reason="needs 2+ test rows")
    review = review_outcome(candidates, _regression("DummyRegressor", 0.0), plan, config)
    assert review.decision is Decision.REVISE
    assert any("No candidate has a r2" in e for e in review.evidence)


def test_outcome_gate_catches_a_baseline_with_no_compare_metric(house_profile, config):
    plan = offline_plan(house_profile, config)
    dummy = _regression("DummyRegressor", 0.0)
    dummy.metrics[2] = MetricInput(name="r2", value=None, unavailable_reason="needs 2+ test rows")
    review = review_outcome(_house_results(), dummy, plan, config)
    assert review.decision is Decision.REVISE
    assert any("Baseline DummyRegressor has no r2" in e for e in review.evidence)
