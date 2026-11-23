"""Tests for feature importances and FR-015 diagnostics (Area C). Offline, tiny data."""

import dataclasses

import numpy as np
import pandas as pd
import pytest

from kaggle_ml_agent.agents.models import TaskType
from kaggle_ml_agent.ml_tools.diagnostics import diagnose, feature_importances
from kaggle_ml_agent.ml_tools.metrics import evaluate
from kaggle_ml_agent.ml_tools.modeling import search_and_fit
from kaggle_ml_agent.ml_tools.preprocessing import build_preprocessor, split_data
from kaggle_ml_agent.ml_tools.schemas import (
    CVScore,
    EvaluationReport,
    Metric,
    PreprocessingConfig,
    TaskInference,
)


def _split(n=120, task=TaskType.REGRESSION):
    # y depends strongly on x, a little on the category, and not at all on noise.
    rng = np.random.default_rng(0)
    x = rng.normal(size=n)
    color = rng.choice(["red", "green", "blue"], n)
    y = 5 * x + (color == "red") * 1.0 + rng.normal(scale=0.3, size=n)
    if task is TaskType.CLASSIFICATION:
        y = np.where(y > 0, "high", "low")
    df = pd.DataFrame({"x": x, "noise": rng.normal(size=n), "color": color, "y": y})
    framing = TaskInference(
        task_type=task,
        target_column="y",
        needs_confirmation=False,
        reason="test",
        numeric_columns=["x", "noise"],
        categorical_columns=["color"],
    )
    return split_data(df, framing)


def _prep(config=None):
    return build_preprocessor(["x", "noise"], ["color"], config)


@pytest.mark.parametrize(
    ("estimator", "task", "method"),
    [
        ("RandomForest", TaskType.REGRESSION, "impurity"),
        ("Ridge", TaskType.REGRESSION, "coefficient"),
        ("LogisticRegression", TaskType.CLASSIFICATION, "coefficient"),
    ],
)
def test_importances_rank_the_real_signal_first(estimator, task, method):
    fitted = search_and_fit(_split(task=task), _prep(), estimator)

    report = feature_importances(fitted)

    assert report.method == method
    assert report.unavailable_reason is None
    assert report.columns[0].feature == "x"
    # One-hot outputs are added back into one entry per input column.
    assert sorted(f.feature for f in report.columns) == ["color", "noise", "x"]
    assert len(report.encoded_features) == 2 + 3
    assert sum(f.importance for f in report.columns) == pytest.approx(1.0)
    assert sum(f.importance for f in report.encoded_features) == pytest.approx(1.0)


def test_unscaled_coefficients_carry_a_warning():
    fitted = search_and_fit(_split(), _prep(PreprocessingConfig(apply_scaling=False)), "Ridge")

    assert "unscaled" in (feature_importances(fitted).note or "")


def test_dummy_baseline_has_no_importances():
    fitted = search_and_fit(_split(), _prep(), "DummyRegressor")

    report = feature_importances(fitted)

    assert report.method is None
    assert report.columns == []
    assert "DummyRegressor" in (report.unavailable_reason or "")


@pytest.mark.parametrize(
    ("estimator", "method"), [("Ridge", "coefficient"), ("RandomForest", "impurity")]
)
def test_importances_see_through_the_log_target_wrapper(estimator, method):
    raw = _split()
    # log1p needs y > -1, so shift the synthetic target up.
    split = dataclasses.replace(raw, y_train=raw.y_train + 50, y_test=raw.y_test + 50)
    fitted = search_and_fit(split, _prep(), estimator, target_transform="log1p")

    report = feature_importances(fitted)

    assert report.method == method
    assert report.unavailable_reason is None
    assert report.estimator == estimator
    assert report.columns[0].feature == "x"


def test_ordinal_encoding_keeps_one_feature_per_column():
    config = PreprocessingConfig(categorical_encoding="ordinal")
    fitted = search_and_fit(_split(), _prep(config), "RandomForest")

    report = feature_importances(fitted)

    assert len(report.encoded_features) == len(report.columns) == 3


def _report(name, test, cv_folds, train=None, metric="r2", n_test=50, extra=()):
    folds = list(cv_folds)
    return EvaluationReport(
        estimator=name,
        task_type=TaskType.REGRESSION,
        n_test=n_test,
        metrics=[Metric(name=metric, value=test), *extra],
        cv_scores={
            metric: CVScore(mean=float(np.mean(folds)), std=float(np.std(folds)), folds=folds)
        },
        primary_metric="mae",
        train_scores={} if train is None else {metric: train},
    )


BASELINE = _report("DummyRegressor", -0.01, [-0.02, 0.0, -0.01], train=0.0)


def test_a_good_model_is_trustworthy():
    good = _report("Ridge", 0.80, [0.79, 0.81, 0.80], train=0.83)

    result = diagnose(BASELINE, [good])

    assert (result.metric, result.higher_is_better, result.best) == ("r2", True, "Ridge")
    [diag] = result.candidates
    assert diag.improvement_over_baseline == pytest.approx(0.81)
    assert (diag.beats_baseline, diag.unstable_folds, diag.overfitting) == (True, False, False)
    assert (diag.underfitting, diag.test_matches_cv) == (False, True)
    assert result.trustworthy, result.reasons


def test_candidates_are_ranked_and_flags_explain_distrust():
    overfit = _report("RandomForest", 0.70, [0.55, 0.85, 0.70], train=0.99)
    weak = _report("Lasso", 0.02, [0.01, 0.03, 0.02], train=0.03)

    result = diagnose(BASELINE, [weak, overfit])

    assert [d.estimator for d in result.candidates] == ["RandomForest", "Lasso"]
    best, worst = result.candidates
    assert best.overfitting and best.unstable_folds
    assert worst.underfitting
    assert not result.trustworthy
    assert any("overfit" in r for r in result.reasons)
    assert any("unstable" in r for r in result.reasons)


def test_not_beating_the_baseline_or_a_tiny_test_set_is_untrustworthy():
    flat = _report("Ridge", -0.05, [-0.04, -0.05, -0.06], train=0.0, n_test=10)
    baseline = _report("DummyRegressor", -0.01, [-0.02, 0.0, -0.01], train=0.0, n_test=10)

    result = diagnose(baseline, [flat])

    assert result.candidates[0].beats_baseline is False
    assert any("doesn't beat" in r for r in result.reasons)
    assert any("10 test rows" in r for r in result.reasons)


def test_test_score_far_from_cv_is_flagged():
    lucky = _report("Ridge", 0.95, [0.60, 0.61, 0.62], train=0.65)

    [diag] = diagnose(BASELINE, [lucky]).candidates

    assert diag.test_matches_cv is False


def test_error_metrics_rank_lowest_first():
    baseline = _report("DummyRegressor", 10.0, [10.0, 10.5, 9.5], train=10.0, metric="mae")
    a = _report("Ridge", 4.0, [4.0, 4.1, 3.9], train=3.8, metric="mae")
    b = _report("RandomForest", 3.0, [3.1, 2.9, 3.0], train=1.0, metric="mae")

    result = diagnose(baseline, [a, b], metric="mae")

    assert not result.higher_is_better
    assert [d.estimator for d in result.candidates] == ["RandomForest", "Ridge"]
    # CV error 3x the train error.
    assert result.candidates[0].overfitting
    assert result.candidates[0].improvement_over_baseline == pytest.approx(7.0)


def test_trade_offs_list_other_metrics_the_winner_loses():
    a = _report(
        "Ridge", 0.80, [0.79, 0.81, 0.80], train=0.82, extra=[Metric(name="mae", value=2.0)]
    )
    b = _report(
        "Lasso", 0.75, [0.74, 0.76, 0.75], train=0.77, extra=[Metric(name="mae", value=1.5)]
    )

    result = diagnose(BASELINE, [a, b])

    assert result.best == "Ridge"
    assert result.trade_offs == ["Lasso has better mae (1.500 vs Ridge 2.000)"]


def test_missing_scores_leave_flags_unset():
    blank = EvaluationReport(
        estimator="Ridge",
        task_type=TaskType.REGRESSION,
        n_test=50,
        metrics=[Metric(name="r2", value=None, unavailable_reason="needs 2+ test rows")],
        cv_scores={},
    )

    result = diagnose(BASELINE, [blank])

    assert result.best is None
    assert result.candidates[0].overfitting is None
    assert not result.trustworthy


def test_diagnose_rejects_bad_input():
    with pytest.raises(ValueError, match="at least one candidate"):
        diagnose(BASELINE, [])
    wrong = BASELINE.model_copy(
        update={"estimator": "LogisticRegression", "task_type": TaskType.CLASSIFICATION}
    )
    with pytest.raises(ValueError, match="LogisticRegression"):
        diagnose(BASELINE, [wrong])


def test_real_fit_end_to_end_records_train_scores():
    split = _split()
    baseline = evaluate(search_and_fit(split, _prep(), "DummyRegressor"), split)
    ridge = evaluate(search_and_fit(split, _prep(), "Ridge", {"alpha": [0.1, 1.0]}), split)

    assert set(ridge.train_scores) == {"mae", "rmse", "r2"}
    assert ridge.primary_metric == "mae"
    result = diagnose(baseline, [ridge])
    assert result.best == "Ridge"
    assert result.candidates[0].beats_baseline
