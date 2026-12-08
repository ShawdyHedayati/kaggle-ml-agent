"""Tests for the outcome gate."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from kaggle_ml_agent.agents.models import Decision, TaskType
from kaggle_ml_agent.agents.plan_generator import offline_plan
from kaggle_ml_agent.agents.supervisors import (
    CVScoreInput,
    DevelopmentReviewInput,
    EvaluationInput,
    MetricInput,
    offline_summary,
    review_outcome,
)


def test_development_review_input_rejects_final_metrics():
    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        DevelopmentReviewInput.model_validate(
            {"estimator": "Ridge", "cv_scores": {}, "metrics": [{"name": "r2", "value": 1.0}]}
        )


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
        cv_scores={"r2": CVScoreInput(mean=r2, std=0.01, folds=[r2, r2, r2])},
    )


def _classification(estimator, f1, accuracy=0.89):
    return EvaluationInput(
        estimator=estimator,
        task_type=TaskType.CLASSIFICATION,
        n_test=9643,
        metrics=[
            MetricInput(name="accuracy", value=accuracy),
            MetricInput(name="f1_macro", value=f1),
        ],
        cv_scores={
            "f1_macro": CVScoreInput(mean=f1, std=0.01, folds=[f1, f1, f1]),
            "accuracy": CVScoreInput(mean=accuracy, std=0.01, folds=[accuracy, accuracy, accuracy]),
        },
    )


def _house_results():
    """Ridge and RandomForest from the offline plan, both beating the mean."""
    return [_regression("Ridge", 0.71), _regression("RandomForest", 0.82)]


def test_outcome_gate_accepts_a_good_regression_run(house_profile, config):
    plan = offline_plan(house_profile, config)
    review = review_outcome(_house_results(), _regression("DummyRegressor", 0.0), plan, config)
    assert review.decision is Decision.ACCEPT
    assert any("RandomForest" in e for e in review.evidence)


def test_development_cv_locks_winner_when_final_test_ranking_disagrees(house_profile, config):
    """Changing final scores cannot change the development-selected winner."""
    from kaggle_ml_agent.agents.supervisors import CVScoreInput

    plan = offline_plan(house_profile, config)
    ridge = _regression("Ridge", 0.95)
    forest = _regression("RandomForest", 0.20)
    ridge.cv_scores = {"r2": CVScoreInput(mean=0.62, std=0.02, folds=[0.60, 0.64, 0.62])}
    forest.cv_scores = {"r2": CVScoreInput(mean=0.80, std=0.03, folds=[0.78, 0.82, 0.80])}
    baseline = _regression("DummyRegressor", 0.0)
    baseline.cv_scores = {"r2": CVScoreInput(mean=0.0, std=0.01, folds=[-0.01, 0.0, 0.01])}

    summary = offline_summary([ridge, forest], baseline, plan)

    assert summary.best_model == "RandomForest"
    assert summary.best_score == 0.20


def test_outcome_gate_accepts_a_good_classification_run(churn_profile, config):
    plan = offline_plan(churn_profile, config)
    candidates = [
        _classification("LogisticRegression", 0.71),
        _classification("RandomForest", 0.68),
    ]
    review = review_outcome(candidates, _classification("DummyClassifier", 0.47), plan, config)
    assert review.decision is Decision.ACCEPT


def test_outcome_gate_catches_no_better_than_baseline(churn_profile, config):
    """On an 11% class, a model that only predicts the majority ties the dummy."""
    plan = offline_plan(churn_profile, config)
    candidates = [
        _classification("LogisticRegression", 0.47),
        _classification("RandomForest", 0.47),
    ]
    review = review_outcome(candidates, _classification("DummyClassifier", 0.47), plan, config)
    assert review.decision is Decision.REJECT
    assert any("doesn't beat" in e for e in review.evidence)


def test_outcome_gate_catches_negative_r2(house_profile, config):
    """FR-6.1 names R2 below 0 as a retry."""
    plan = offline_plan(house_profile, config)
    candidates = [_regression("Ridge", -0.4), _regression("RandomForest", -0.1)]
    review = review_outcome(candidates, _regression("DummyRegressor", -0.2), plan, config)
    assert review.decision is Decision.REJECT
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
    assert review.decision is Decision.REJECT
    assert any("MemoryError" in e for e in review.evidence)


def test_outcome_gate_rejects_failed_final_evaluation(house_profile, config):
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
    assert any("doesn't beat" in e for e in review.evidence)


def test_outcome_gate_catches_a_planned_model_with_no_result(house_profile, config):
    plan = offline_plan(house_profile, config)
    review = review_outcome(
        [_regression("RandomForest", 0.82)], _regression("DummyRegressor", 0.0), plan, config
    )
    assert review.decision is Decision.REJECT
    assert any("Ridge was planned" in e for e in review.evidence)


def test_outcome_gate_catches_a_model_that_was_not_planned(house_profile, config):
    """A result for a model the plan never asked for doesn't get counted."""
    plan = offline_plan(house_profile, config)
    candidates = [*_house_results(), _regression("Lasso", 0.9)]
    review = review_outcome(candidates, _regression("DummyRegressor", 0.0), plan, config)
    assert review.decision is Decision.REJECT
    assert any("Lasso was evaluated but isn't in the plan" in e for e in review.evidence)


def test_outcome_gate_catches_the_wrong_baseline(house_profile, config):
    plan = offline_plan(house_profile, config)
    review = review_outcome(_house_results(), _regression("Ridge", 0.0), plan, config)
    assert review.decision is Decision.REJECT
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
    assert review.decision is Decision.REJECT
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
    assert review.decision is Decision.REJECT
    assert any("blank with no reason" in e for e in review.evidence)


def test_outcome_gate_allows_a_blank_metric_with_a_reason(churn_profile, config):
    """A dummy that never predicts one class has no defined precision, and says so."""
    plan = offline_plan(churn_profile, config)
    dummy = _classification("DummyClassifier", 0.47)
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
    assert review.decision is Decision.REJECT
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
        c.cv_scores.pop("r2")
    review = review_outcome(candidates, _regression("DummyRegressor", 0.0), plan, config)
    assert review.decision is Decision.REJECT
    assert any("No candidate has a r2" in e for e in review.evidence)


def test_outcome_gate_catches_a_baseline_with_no_compare_metric(house_profile, config):
    plan = offline_plan(house_profile, config)
    dummy = _regression("DummyRegressor", 0.0)
    dummy.metrics[2] = MetricInput(name="r2", value=None, unavailable_reason="needs 2+ test rows")
    review = review_outcome(_house_results(), dummy, plan, config)
    assert review.decision is Decision.REJECT
    assert any("Baseline DummyRegressor has no r2" in e for e in review.evidence)


def test_outcome_gate_grades_imbalanced_data_on_f1_not_accuracy(churn_profile, config):
    """Tommy's accuracy trap. 89% accuracy from always guessing the big class."""
    plan = offline_plan(churn_profile, config)
    candidates = [
        _classification("LogisticRegression", 0.47, accuracy=0.89),
        _classification("RandomForest", 0.47, accuracy=0.90),
    ]
    dummy = _classification("DummyClassifier", 0.47, accuracy=0.89)
    review = review_outcome(candidates, dummy, plan, config)
    assert review.decision is Decision.REJECT
    assert any("f1_macro" in e for e in review.evidence)


def test_outcome_gate_grades_balanced_data_on_accuracy(churn_profile, config):
    balanced = churn_profile.model_copy(update={"minority_class_fraction": 0.48})
    plan = offline_plan(balanced, config)
    candidates = [
        _classification("LogisticRegression", 0.7, accuracy=0.74),
        _classification("RandomForest", 0.7, accuracy=0.71),
    ]
    dummy = _classification("DummyClassifier", 0.35, accuracy=0.52)
    review = review_outcome(candidates, dummy, plan, config)
    assert review.decision is Decision.ACCEPT
    assert any("accuracy 0.740" in e for e in review.evidence)


def test_outcome_gate_catches_a_model_that_swings_across_folds(house_profile, config):
    """Tommy's example: 0.90 on one fold and 0.60 on another."""
    plan = offline_plan(house_profile, config)
    forest = _regression("RandomForest", 0.82)
    forest.cv_scores = {"r2": CVScoreInput(mean=0.75, std=0.15, folds=[0.90, 0.60, 0.75])}
    review = review_outcome(
        [_regression("Ridge", 0.71), forest], _regression("DummyRegressor", 0.0), plan, config
    )
    assert review.decision is Decision.REJECT
    assert any("swings across folds" in e for e in review.evidence)
    assert any("regularization" in r for r in review.recommendations)


def test_outcome_gate_allows_small_fold_variation(house_profile, config):
    plan = offline_plan(house_profile, config)
    forest = _regression("RandomForest", 0.82)
    forest.cv_scores = {"r2": CVScoreInput(mean=0.8, std=0.03, folds=[0.78, 0.84, 0.79])}
    review = review_outcome(
        [_regression("Ridge", 0.71), forest], _regression("DummyRegressor", 0.0), plan, config
    )
    assert review.decision is Decision.ACCEPT


def test_outcome_gate_does_not_fail_on_a_train_test_gap(house_profile, config):
    """Tommy: a tree at 0.85 test beats a linear model at 0.68, gap or not."""
    plan = offline_plan(house_profile, config)
    forest = _regression("RandomForest", 0.85)
    forest.cv_scores = {"r2": CVScoreInput(mean=0.84, std=0.02, folds=[0.83, 0.86, 0.84])}
    ridge = _regression("Ridge", 0.68)
    review = review_outcome([ridge, forest], _regression("DummyRegressor", 0.0), plan, config)
    assert review.decision is Decision.ACCEPT
    assert any("RandomForest" in e for e in review.evidence)


def test_outcome_gate_will_not_compare_on_an_unreported_metric(churn_profile, config):
    """#22. A loss like log_loss is lower-is-better and evaluate doesn't report it."""
    plan = offline_plan(churn_profile, config)
    plan.cv.scoring = ["neg_log_loss", "accuracy", "f1_macro"]
    candidates = [
        _classification("LogisticRegression", 0.71),
        _classification("RandomForest", 0.68),
    ]
    review = review_outcome(candidates, _classification("DummyClassifier", 0.47), plan, config)
    assert review.decision is Decision.REJECT
    assert any("Can't compare on log_loss" in e for e in review.evidence)


def test_outcome_gate_compares_on_roc_auc_when_the_plan_does(churn_profile, config):
    plan = offline_plan(churn_profile, config)
    plan.cv.scoring = ["roc_auc", "accuracy", "f1_macro"]
    forest = _classification("RandomForest", 0.5)
    forest.metrics.append(MetricInput(name="roc_auc", value=0.81))
    forest.cv_scores["roc_auc"] = CVScoreInput(mean=0.80, std=0.02, folds=[0.79, 0.81, 0.80])
    ridge = _classification("LogisticRegression", 0.5)
    ridge.metrics.append(MetricInput(name="roc_auc", value=0.74))
    ridge.cv_scores["roc_auc"] = CVScoreInput(mean=0.70, std=0.02, folds=[0.69, 0.71, 0.70])
    dummy = _classification("DummyClassifier", 0.47)
    dummy.metrics.append(MetricInput(name="roc_auc", value=0.5))
    review = review_outcome([ridge, forest], dummy, plan, config)
    assert review.decision is Decision.ACCEPT
    assert any("RandomForest at roc_auc 0.810" in e for e in review.evidence)
