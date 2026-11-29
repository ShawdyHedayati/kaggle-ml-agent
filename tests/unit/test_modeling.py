import numpy as np
import pandas as pd
import pytest

from kaggle_ml_agent.agents.models import TaskType
from kaggle_ml_agent.ml_tools.modeling import build_baseline, make_estimator, search_and_fit
from kaggle_ml_agent.ml_tools.preprocessing import build_preprocessor, split_data
from kaggle_ml_agent.ml_tools.schemas import TaskInference


def _regression_split(n=60):
    rng = np.random.default_rng(0)
    x = rng.normal(size=n)
    df = pd.DataFrame({"x": x, "c": rng.choice(["a", "b"], n), "y": 3 * x + rng.normal(size=n)})
    df.loc[::7, "x"] = None
    framing = TaskInference(
        task_type=TaskType.REGRESSION,
        target_column="y",
        needs_confirmation=False,
        reason="test",
        numeric_columns=["x"],
        categorical_columns=["c"],
    )
    return split_data(df, framing)


def _pre():
    return build_preprocessor(["x"], ["c"])


@pytest.mark.parametrize(
    ("task", "name"),
    [(TaskType.REGRESSION, "DummyRegressor"), (TaskType.CLASSIFICATION, "DummyClassifier")],
)
def test_baseline_per_task(task, name):
    assert build_baseline(task) == name
    assert type(make_estimator(name, task)).__name__ == name


@pytest.mark.parametrize(
    ("name", "task"),
    [
        ("LightGBM", TaskType.REGRESSION),
        ("Ridge", TaskType.CLASSIFICATION),
        ("os.system", TaskType.REGRESSION),
    ],
)
def test_only_allow_listed_estimators(name, task):
    with pytest.raises(ValueError, match="not allowed"):
        make_estimator(name, task)


def test_search_reports_best_params_and_fold_scores():
    fitted = search_and_fit(_regression_split(), _pre(), "Ridge", {"alpha": [0.1, 1.0, 10.0]})

    r = fitted.result
    assert r.n_combinations == 3
    assert r.best_params["alpha"] in {0.1, 1.0, 10.0}
    assert (r.cv_strategy, r.cv_folds, r.primary_metric) == ("KFold", 3, "mae")
    assert set(r.cv_scores) == {"mae", "rmse", "r2"}
    assert len(r.cv_scores["mae"].folds) == 3
    assert r.cv_scores["mae"].mean > 0  # error metrics reported positive


def test_baseline_fits_with_no_grid():
    fitted = search_and_fit(_regression_split(), _pre(), "DummyRegressor")

    assert fitted.result.n_combinations == 1
    assert fitted.result.best_params == {}


def test_real_model_beats_baseline():
    split = _regression_split()
    dummy = search_and_fit(split, _pre(), "DummyRegressor").result.cv_scores["mae"].mean
    ridge = search_and_fit(split, _pre(), "Ridge").result.cv_scores["mae"].mean

    assert ridge < dummy


def test_search_is_reproducible():
    split = _regression_split()
    a = search_and_fit(split, _pre(), "RandomForest", {"n_estimators": [20], "max_depth": [3, 20]})
    b = search_and_fit(split, _pre(), "RandomForest", {"n_estimators": [20], "max_depth": [3, 20]})

    assert a.result.cv_scores == b.result.cv_scores
    assert a.result.best_params == b.result.best_params


def test_preprocessing_is_fit_on_training_rows_only():
    # NFR-002: the imputer's median must come from X_train, not the full data.
    split = _regression_split()
    pre = _pre()

    fitted = search_and_fit(split, pre, "Ridge")

    imputer = (
        fitted.pipeline.named_steps["prep"].named_transformers_["numeric"].named_steps["impute"]
    )
    full = pd.concat([split.X_train, split.X_test])["x"].median()
    assert imputer.statistics_[0] == pytest.approx(split.X_train["x"].median())
    assert imputer.statistics_[0] != pytest.approx(full)
    assert not hasattr(pre, "transformers_")  # the caller's preprocessor was cloned, not fitted


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"param_grid": {"alpha": list(range(11))}}, "more than 10 candidate values"),
        ({"param_grid": {"not_a_param": [1]}}, "Unknown parameters"),
        ({"cv_folds": 1}, "between 2 and 5"),
    ],
)
def test_search_rejects_out_of_bounds_requests(kwargs, message):
    with pytest.raises(ValueError, match=message):
        search_and_fit(_regression_split(), _pre(), "Ridge", **kwargs)


def test_model_prefix_is_accepted():
    fitted = search_and_fit(_regression_split(), _pre(), "Ridge", {"model__alpha": [1.0]})

    assert fitted.result.best_params == {"alpha": 1.0}


@pytest.mark.parametrize(
    ("estimator", "grid", "message"),
    [
        ("RandomForest", {"n_estimators": [10_000]}, "supported bounds"),
        ("RandomForest", {"n_estimators": [10, 10]}, "duplicate values"),
        ("Ridge", {"alpha": []}, "no candidate values"),
        ("Ridge", {"alpha": [0]}, "must be in"),
    ],
)
def test_resource_heavy_or_invalid_parameters_are_rejected_before_search(
    estimator, grid, message, monkeypatch
):
    from kaggle_ml_agent.ml_tools import modeling

    def no_fit(*args, **kwargs):
        raise AssertionError("GridSearchCV must not be constructed for an invalid grid")

    monkeypatch.setattr(modeling, "GridSearchCV", no_fit)
    with pytest.raises(ValueError, match=message):
        search_and_fit(_regression_split(), _pre(), estimator, grid)


def test_stratified_fold_count_is_checked_before_grid_search(monkeypatch):
    from kaggle_ml_agent.ml_tools import modeling

    df = pd.DataFrame({"x": range(20), "y": ["major"] * 18 + ["minor"] * 2})
    framing = TaskInference(
        task_type=TaskType.CLASSIFICATION,
        target_column="y",
        needs_confirmation=False,
        reason="test",
        numeric_columns=["x"],
        categorical_columns=[],
    )
    split = split_data(df, framing)

    def no_fit(*args, **kwargs):
        raise AssertionError("invalid class counts must fail before constructing a search")

    monkeypatch.setattr(modeling, "GridSearchCV", no_fit)
    with pytest.raises(ValueError, match="needs at least 3 rows per class"):
        search_and_fit(split, build_preprocessor(["x"], []), "LogisticRegression", cv_folds=3)


def _skewed_split(n=150):
    # Price-like target: multiplicative effects, so log(y) is linear in x.
    rng = np.random.default_rng(2)
    x = rng.normal(size=n)
    df = pd.DataFrame({"x": x, "c": rng.choice(["a", "b"], n), "y": np.exp(1.5 * x + 8)})
    framing = TaskInference(
        task_type=TaskType.REGRESSION,
        target_column="y",
        needs_confirmation=False,
        reason="test",
        numeric_columns=["x"],
        categorical_columns=["c"],
    )
    return split_data(df, framing)


def test_log_target_helps_a_skewed_target_and_stays_on_the_original_scale():
    split = _skewed_split()
    plain = search_and_fit(split, _pre(), "Ridge", {"alpha": [0.1, 1.0]})
    logged = search_and_fit(split, _pre(), "Ridge", {"alpha": [0.1, 1.0]}, target_transform="log1p")

    assert logged.result.target_transform == "log1p"
    assert plain.result.target_transform == "none"
    # Same keys as without the wrapper.
    assert set(logged.result.best_params) == {"alpha"}
    assert logged.result.cv_scores["r2"].mean > plain.result.cv_scores["r2"].mean
    # Predictions come back in price units, not log units.
    preds = logged.pipeline.predict(split.X_test)
    assert float(np.median(preds)) == pytest.approx(float(np.median(split.y_test)), rel=0.5)
    assert type(logged.pipeline.named_steps["model"]).__name__ == "TransformedTargetRegressor"


def test_log_target_works_for_the_baseline_and_with_model_prefix():
    split = _skewed_split()

    assert search_and_fit(split, _pre(), "DummyRegressor", target_transform="log1p")
    fitted = search_and_fit(
        split, _pre(), "RandomForest", {"model__max_depth": [3]}, target_transform="log1p"
    )
    assert fitted.result.best_params == {"max_depth": 3}


def test_log_target_is_refused_where_it_cannot_apply():
    with pytest.raises(ValueError, match="above -1"):
        search_and_fit(_regression_split(), _pre(), "Ridge", target_transform="log1p")
    rng = np.random.default_rng(3)
    df = pd.DataFrame({"x": rng.normal(size=40), "y": ["a", "b"] * 20})
    framing = TaskInference(
        task_type=TaskType.CLASSIFICATION,
        target_column="y",
        needs_confirmation=False,
        reason="test",
        numeric_columns=["x"],
        categorical_columns=[],
    )
    with pytest.raises(ValueError, match="only applies to regression"):
        search_and_fit(
            split_data(df, framing),
            build_preprocessor(["x"], []),
            "LogisticRegression",
            target_transform="log1p",
        )
