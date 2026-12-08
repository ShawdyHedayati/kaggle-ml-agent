"""Test-set metrics for a fitted pipeline.

Owner: Area C (Kyle).
Requirements: FR-014 (evaluation).

A metric that can't be computed is reported with `value=None` and a reason. It is
never turned into zero.
"""

from __future__ import annotations

import math
import warnings
from collections.abc import Callable

import numpy as np
import pandas as pd
from sklearn.exceptions import UndefinedMetricWarning
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    mean_absolute_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
    root_mean_squared_error,
)

from kaggle_ml_agent.agents.models import TaskType

from .registry import register_tool
from .schemas import DataSplit, EvaluationReport, FittedModel, Metric


def _metric(name: str, compute: Callable[[], float]) -> Metric:
    with warnings.catch_warnings():
        # zero_division=nan already marks these; the warning adds nothing.
        warnings.simplefilter("ignore", UndefinedMetricWarning)
        try:
            value = float(compute())
        except ValueError as exc:
            return Metric(name=name, value=None, unavailable_reason=str(exc))
    if math.isnan(value):
        return Metric(name=name, value=None, unavailable_reason="undefined for this test set")
    return Metric(name=name, value=value)


def _regression_metrics(y_true: pd.Series, y_pred: np.ndarray) -> list[Metric]:
    metrics = [
        _metric("mae", lambda: mean_absolute_error(y_true, y_pred)),
        _metric("rmse", lambda: root_mean_squared_error(y_true, y_pred)),
    ]
    if len(y_true) < 2:
        metrics.append(Metric(name="r2", value=None, unavailable_reason="needs 2+ test rows"))
    else:
        metrics.append(_metric("r2", lambda: r2_score(y_true, y_pred)))
    return metrics


def _roc_auc(fitted: FittedModel, split: DataSplit) -> Metric:
    if split.y_test.nunique() < 2:
        return Metric(name="roc_auc", value=None, unavailable_reason="test set has one class")
    if not hasattr(fitted.pipeline, "predict_proba"):
        return Metric(name="roc_auc", value=None, unavailable_reason="model has no predict_proba")
    proba = fitted.pipeline.predict_proba(split.X_test)
    classes = list(fitted.pipeline.classes_)
    if len(classes) == 2:
        # Column 1 is the probability of classes_[1]; that class is the positive one.
        return _metric("roc_auc", lambda: roc_auc_score(split.y_test == classes[1], proba[:, 1]))
    return _metric(
        "roc_auc",
        lambda: roc_auc_score(split.y_test, proba, multi_class="ovr", labels=classes),
    )


PerClassScore = Callable[..., np.ndarray]


def _macro(
    name: str, score: PerClassScore, y_true: pd.Series, y_pred: np.ndarray, labels: list[object]
) -> Metric:
    # Scored per class on purpose. With average="macro", sklearn silently leaves an
    # undefined class out of the mean, which would hide it (FR-014).
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UndefinedMetricWarning)
        per_class = score(y_true, y_pred, labels=labels, average=None, zero_division=np.nan)
    undefined = [str(label) for label, v in zip(labels, per_class, strict=True) if np.isnan(v)]
    if undefined:
        return Metric(
            name=name,
            value=None,
            unavailable_reason=(
                f"undefined for classes {undefined} (never predicted or not in test set)"
            ),
        )
    return Metric(name=name, value=float(np.mean(per_class)))


def _classification_metrics(
    fitted: FittedModel, split: DataSplit, y_pred: np.ndarray
) -> list[Metric]:
    y_true = split.y_test
    labels = list(fitted.pipeline.classes_)
    return [
        _metric("accuracy", lambda: accuracy_score(y_true, y_pred)),
        _metric("balanced_accuracy", lambda: balanced_accuracy_score(y_true, y_pred)),
        _macro("precision_macro", precision_score, y_true, y_pred, labels),
        _macro("recall_macro", recall_score, y_true, y_pred, labels),
        _macro("f1_macro", f1_score, y_true, y_pred, labels),
        _roc_auc(fitted, split),
    ]


@register_tool("evaluate")
def evaluate(fitted: FittedModel, split: DataSplit) -> EvaluationReport:
    """Score a fitted pipeline on the held-out test set.

    Regression reports MAE, RMSE and R². Classification reports accuracy, balanced
    accuracy, macro precision, recall and F1, and ROC-AUC when it is defined.

    Args:
        fitted: Output of `search_and_fit`.
        split: The same `DataSplit` the model was fitted on.

    Returns:
        An `EvaluationReport` with test metrics next to the CV scores.

    Raises:
        ValueError: If the model and the split disagree on the task type.
    """
    task = fitted.result.task_type
    if task is not split.summary.task_type:
        raise ValueError(
            f"Model was fitted for {task.value} but the split is {split.summary.task_type.value}."
        )
    y_pred = fitted.pipeline.predict(split.X_test)
    if task is TaskType.REGRESSION:
        metrics = _regression_metrics(split.y_test, y_pred)
    else:
        metrics = _classification_metrics(fitted, split, y_pred)
    return EvaluationReport(
        estimator=fitted.result.estimator,
        task_type=task,
        n_test=len(split.y_test),
        metrics=metrics,
        cv_scores=fitted.result.cv_scores,
        primary_metric=fitted.result.primary_metric,
        train_scores=fitted.result.train_scores,
    )
