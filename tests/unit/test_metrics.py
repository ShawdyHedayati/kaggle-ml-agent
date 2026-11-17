import numpy as np
import pandas as pd
import pytest

from kaggle_ml_agent.agents.models import TaskType
from kaggle_ml_agent.ml_tools.metrics import evaluate
from kaggle_ml_agent.ml_tools.modeling import search_and_fit
from kaggle_ml_agent.ml_tools.preprocessing import build_preprocessor, split_data
from kaggle_ml_agent.ml_tools.schemas import FittedModel, TaskInference


def _split(task, y, x=None):
    n = len(y)
    x = x if x is not None else np.arange(n, dtype=float)
    framing = TaskInference(
        task_type=task,
        target_column="y",
        needs_confirmation=False,
        reason="test",
        numeric_columns=["x"],
        categorical_columns=[],
    )
    return split_data(pd.DataFrame({"x": x, "y": y}), framing, stratify=False)


def test_regression_metrics():
    split = _split(TaskType.REGRESSION, [2.0 * i for i in range(40)])
    report = evaluate(search_and_fit(split, build_preprocessor(["x"], []), "Ridge"), split)

    assert [m.name for m in report.metrics] == ["mae", "rmse", "r2"]
    assert report.value("r2") == pytest.approx(1.0, abs=1e-3)
    assert report.n_test == 8
    assert set(report.cv_scores) == {"mae", "rmse", "r2"}


def test_binary_classification_metrics_include_roc_auc():
    y = ["no"] * 20 + ["yes"] * 20
    split = _split(TaskType.CLASSIFICATION, y)
    fitted = search_and_fit(split, build_preprocessor(["x"], []), "LogisticRegression")

    report = evaluate(fitted, split)

    names = [m.name for m in report.metrics]
    assert names == [
        "accuracy",
        "balanced_accuracy",
        "precision_macro",
        "recall_macro",
        "f1_macro",
        "roc_auc",
    ]
    assert report.value("roc_auc") == pytest.approx(1.0)
    assert all(m.value is not None for m in report.metrics)


def test_undefined_metrics_are_unavailable_not_zero():
    # The prior baseline always predicts "no", so precision for "yes" is undefined.
    # sklearn's macro average would quietly drop that class; we must not.
    y = ["no"] * 30 + ["yes"] * 10
    split = _split(TaskType.CLASSIFICATION, y, x=np.random.default_rng(0).normal(size=40))
    assert split.y_test.nunique() == 2  # seed 42 puts both classes in the test set

    report = evaluate(
        search_and_fit(split, build_preprocessor(["x"], []), "DummyClassifier"), split
    )

    precision = next(m for m in report.metrics if m.name == "precision_macro")
    assert precision.value is None
    assert "['yes']" in (precision.unavailable_reason or "")
    assert report.value("recall_macro") == pytest.approx(0.5)  # defined: 1.0 and 0.0


def test_roc_auc_unavailable_with_one_test_class():
    y = ["no"] * 20 + ["yes"] * 20
    split = _split(TaskType.CLASSIFICATION, y)
    fitted = search_and_fit(split, build_preprocessor(["x"], []), "LogisticRegression")
    only_no = split.y_test == "no"
    one_class = type(split)(
        split.X_train, split.X_test[only_no], split.y_train, split.y_test[only_no], split.summary
    )

    roc = next(m for m in evaluate(fitted, one_class).metrics if m.name == "roc_auc")

    assert roc.value is None
    assert roc.unavailable_reason == "test set has one class"


def test_task_mismatch_is_rejected():
    reg = _split(TaskType.REGRESSION, [float(i) for i in range(40)])
    fitted = search_and_fit(reg, build_preprocessor(["x"], []), "Ridge")
    wrong = FittedModel(
        pipeline=fitted.pipeline,
        result=fitted.result.model_copy(update={"task_type": TaskType.CLASSIFICATION}),
    )

    with pytest.raises(ValueError, match="fitted for classification"):
        evaluate(wrong, reg)


def test_multiclass_roc_auc_is_one_vs_rest():
    y = ["a"] * 20 + ["b"] * 20 + ["c"] * 20
    split = _split(TaskType.CLASSIFICATION, y)
    fitted = search_and_fit(split, build_preprocessor(["x"], []), "RandomForest")

    report = evaluate(fitted, split)

    assert report.value("roc_auc") is not None
    assert report.value("accuracy") > 0.8
