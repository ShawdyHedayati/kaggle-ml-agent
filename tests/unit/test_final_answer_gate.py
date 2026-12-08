"""Tests for the final answer gate and the offline summary."""

from __future__ import annotations

import pytest

from kaggle_ml_agent.agents.models import Decision, SupervisorReview, TaskType
from kaggle_ml_agent.agents.plan_generator import offline_plan
from kaggle_ml_agent.agents.supervisors import (
    CVScoreInput,
    EvaluationInput,
    MetricInput,
    offline_summary,
    review_final_answer,
)

ACCEPTED = SupervisorReview(gate="outcome", decision=Decision.ACCEPT)


def _regression(estimator, r2):
    return EvaluationInput(
        estimator=estimator,
        task_type=TaskType.REGRESSION,
        n_test=292,
        metrics=[
            MetricInput(name="mae", value=10.0),
            MetricInput(name="rmse", value=15.0),
            MetricInput(name="r2", value=r2),
        ],
        cv_scores={"r2": CVScoreInput(mean=r2, std=0.01, folds=[r2, r2, r2])},
    )


def _classification(estimator, f1, accuracy):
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


def _house(house_profile, config):
    plan = offline_plan(house_profile, config)
    candidates = [_regression("Ridge", 0.71), _regression("RandomForest", 0.82)]
    return plan, candidates, _regression("DummyRegressor", 0.0)


def _churn(churn_profile, config):
    # The spike's 11% split: the dummy wins on accuracy and loses on F1.
    plan = offline_plan(churn_profile, config)
    candidates = [
        _classification("LogisticRegression", 0.51, accuracy=0.89),
        _classification("RandomForest", 0.86, accuracy=0.95),
    ]
    return plan, candidates, _classification("DummyClassifier", 0.47, accuracy=0.89)


def test_offline_summary_passes_the_gate_on_regression(house_profile, config):
    plan, candidates, baseline = _house(house_profile, config)
    summary = offline_summary(candidates, baseline, plan)

    review = review_final_answer(summary, candidates, baseline, plan, ACCEPTED, config)

    assert summary.best_model == "RandomForest"
    assert review.decision is Decision.ACCEPT


def test_offline_summary_leads_with_f1_on_imbalanced_data(churn_profile, config):
    plan, candidates, baseline = _churn(churn_profile, config)
    summary = offline_summary(candidates, baseline, plan)

    review = review_final_answer(summary, candidates, baseline, plan, ACCEPTED, config)

    assert summary.headline_metric == "f1_macro"
    assert "F1" in summary.text
    assert review.decision is Decision.ACCEPT


def test_gate_catches_the_accuracy_trap(churn_profile, config):
    """Tommy's accuracy trap, in the report: same run, but headlined on accuracy."""
    plan, candidates, baseline = _churn(churn_profile, config)
    summary = offline_summary(candidates, baseline, plan).model_copy(
        update={"headline_metric": "accuracy", "best_score": 0.95, "baseline_score": 0.89}
    )

    review = review_final_answer(summary, candidates, baseline, plan, ACCEPTED, config)

    assert review.decision is Decision.REVISE
    assert any("Always guessing the common class" in e for e in review.evidence)


def test_gate_catches_the_wrong_best_model(house_profile, config):
    plan, candidates, baseline = _house(house_profile, config)
    summary = offline_summary(candidates, baseline, plan).model_copy(
        update={"best_model": "Ridge", "best_score": 0.71, "text": "Ridge did best."}
    )

    review = review_final_answer(summary, candidates, baseline, plan, ACCEPTED, config)

    assert review.decision is Decision.REVISE
    assert any("RandomForest has the highest r2" in e for e in review.evidence)


def test_gate_catches_a_score_that_doesnt_match(house_profile, config):
    plan, candidates, baseline = _house(house_profile, config)
    summary = offline_summary(candidates, baseline, plan).model_copy(update={"best_score": 0.92})

    review = review_final_answer(summary, candidates, baseline, plan, ACCEPTED, config)

    assert review.decision is Decision.REVISE
    assert any("results say 0.820" in e for e in review.evidence)


def test_gate_allows_rounding(house_profile, config):
    plan, candidates, baseline = _house(house_profile, config)
    summary = offline_summary(candidates, baseline, plan).model_copy(update={"best_score": 0.824})

    review = review_final_answer(summary, candidates, baseline, plan, ACCEPTED, config)

    assert review.decision is Decision.ACCEPT


def test_gate_wants_the_best_model_in_the_text(house_profile, config):
    plan, candidates, baseline = _house(house_profile, config)
    summary = offline_summary(candidates, baseline, plan).model_copy(
        update={"text": "The model did well."}
    )

    review = review_final_answer(summary, candidates, baseline, plan, ACCEPTED, config)

    assert review.decision is Decision.REVISE


def test_gate_rejects_when_the_outcome_gate_didnt_accept(house_profile, config):
    """FR-016. No best model to present, and a rewrite won't change that."""
    plan, candidates, baseline = _house(house_profile, config)
    summary = offline_summary(candidates, baseline, plan)
    revised = SupervisorReview(gate="outcome", decision=Decision.REVISE)

    review = review_final_answer(summary, candidates, baseline, plan, revised, config)

    assert review.decision is Decision.REJECT


def test_gate_rejects_once_the_budget_is_spent(house_profile, config):
    plan, candidates, baseline = _house(house_profile, config)
    summary = offline_summary(candidates, baseline, plan).model_copy(update={"best_score": 0.92})

    review = review_final_answer(
        summary, candidates, baseline, plan, ACCEPTED, config, iteration=config.max_iterations
    )

    assert review.decision is Decision.REJECT


def test_offline_summary_needs_a_score(house_profile, config):
    plan, _, baseline = _house(house_profile, config)
    blank = EvaluationInput(
        estimator="Ridge",
        task_type=TaskType.REGRESSION,
        n_test=292,
        metrics=[MetricInput(name="r2", value=None, unavailable_reason="fit failed")],
    )

    with pytest.raises(ValueError, match="Nothing to summarize"):
        offline_summary([blank], baseline, plan)


@pytest.mark.parametrize(
    ("update", "finding"),
    [
        ({"task_type": TaskType.CLASSIFICATION}, "but the plan is regression"),
        ({"headline_metric": "mae"}, "Summary leads with mae"),
        ({"best_model": "Lasso", "text": "Lasso did best."}, "which wasn't evaluated"),
        ({"baseline": "DummyClassifier"}, "plan's is DummyRegressor"),
        ({"baseline_score": 0.3}, "Summary gives the baseline 0.300"),
    ],
)
def test_gate_checks_each_claim(house_profile, config, update, finding):
    plan, candidates, baseline = _house(house_profile, config)
    summary = offline_summary(candidates, baseline, plan).model_copy(update=update)

    review = review_final_answer(summary, candidates, baseline, plan, ACCEPTED, config)

    assert review.decision is Decision.REVISE
    assert any(finding in e for e in review.evidence)
