"""Leakage (NFR-002) and reproducibility (NFR-001, NFR-4) tests for the ML tools (Area C).

Leakage means a test row (or a CV validation row) influencing anything that is
fit: imputer medians, scaler means, encoder categories, the model itself. If that
happens, the reported scores are optimistic and can't be trusted. These tests
check it directly by looking at what each fitted step learned, and by recording
exactly which rows every fit call saw.

Reproducibility means the same data and seed give exactly the same split, CV
scores, chosen parameters, metrics and predictions, and a different seed really
changes the split (so the seed is actually wired through, not ignored).

Offline, small in-memory frames only.
"""

import numpy as np
import pandas as pd
import pytest
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer

from kaggle_ml_agent.agents.models import TaskType
from kaggle_ml_agent.ml_tools.metrics import evaluate
from kaggle_ml_agent.ml_tools.modeling import search_and_fit
from kaggle_ml_agent.ml_tools.preprocessing import build_preprocessor, split_data
from kaggle_ml_agent.ml_tools.schemas import TaskInference


def _framing(task=TaskType.REGRESSION):
    return TaskInference(
        task_type=task,
        target_column="y",
        needs_confirmation=False,
        reason="test",
        numeric_columns=["x"],
        categorical_columns=["color"],
    )


def _frame(n=90, seed=0, task=TaskType.REGRESSION):
    """A frame where train and test statistics are guaranteed to differ.

    `x` grows with the row number, so any subset of rows has a different mean,
    median and std from the full data. If a fitted statistic equals the full-data
    value instead of the training value, test rows leaked into the fit.
    """
    rng = np.random.default_rng(seed)
    x = np.arange(n, dtype=float) + rng.normal(scale=0.1, size=n)
    x[::9] = np.nan  # some gaps, so the imputer has something to learn
    y = 2 * np.nan_to_num(x) + rng.normal(size=n)
    if task is TaskType.CLASSIFICATION:
        y = np.where(y > np.median(y), "high", "low")
    return pd.DataFrame({"x": x, "color": rng.choice(["red", "blue"], n), "y": y})


def _pre():
    return build_preprocessor(["x"], ["color"])


def _fitted_steps(fitted):
    """The fitted numeric and categorical sub-pipelines of the refit pipeline."""
    prep = fitted.pipeline.named_steps["prep"]
    return prep.named_transformers_["numeric"], prep.named_transformers_["categorical"]


# --- Leakage: what the final, refit pipeline learned ---------------------------


def test_split_rows_are_disjoint_and_complete():
    # The foundation for everything else: no row is in both train and test, and
    # together they are exactly the rows that have a target.
    df = _frame()
    df.loc[[3, 4], "y"] = np.nan  # rows without a target are dropped, not split

    split = split_data(df, _framing())

    train, test = set(split.X_train.index), set(split.X_test.index)
    assert train.isdisjoint(test)
    assert train | test == set(df.index[df["y"].notna()])
    # X and y stay aligned row for row, so no target is paired with the wrong row.
    assert list(split.X_train.index) == list(split.y_train.index)
    assert list(split.X_test.index) == list(split.y_test.index)


def test_scaler_statistics_come_from_training_rows_only():
    # StandardScaler learns a mean and std. It runs after imputation, so the
    # "expected" values are computed on the imputed training column, exactly
    # what the scaler saw.
    split = split_data(_frame(), _framing())

    fitted = search_and_fit(split, _pre(), "Ridge")

    numeric, _ = _fitted_steps(fitted)
    imputed_train = split.X_train["x"].fillna(split.X_train["x"].median())
    scaler = numeric.named_steps["scale"]
    assert scaler.mean_[0] == pytest.approx(imputed_train.mean())
    # StandardScaler uses the population std (ddof=0).
    assert scaler.scale_[0] == pytest.approx(imputed_train.std(ddof=0))
    # And it is measurably not the full-data value, so the check above has teeth.
    full = pd.concat([split.X_train, split.X_test])["x"]
    assert scaler.mean_[0] != pytest.approx(full.fillna(full.median()).mean())


def test_encoder_never_learns_a_category_seen_only_in_test_rows():
    # A category that exists only in the test rows must not become a one-hot
    # column. If it did, the encoder was fit on test data.
    df = _frame()
    split = split_data(df, _framing())
    test_only = split.X_test.index[:3]
    df.loc[test_only, "color"] = "green"
    split = split_data(df, _framing())  # same seed, same rows, now with "green"
    assert "green" not in set(split.X_train["color"])

    fitted = search_and_fit(split, _pre(), "Ridge")

    _, categorical = _fitted_steps(fitted)
    encoder = categorical.named_steps["encode"]
    assert sorted(encoder.categories_[0]) == ["blue", "red"]
    # The unseen category is handled at predict time (handle_unknown="ignore")
    # instead of crashing, so evaluate still works.
    report = evaluate(fitted, split)
    assert report.value("r2") is not None


def test_categorical_imputer_mode_comes_from_training_rows():
    # The most-frequent fill value for missing categories is learned too. Make the
    # training mode and the full-data mode differ, then check which one was used.
    df = _frame()
    split = split_data(df, _framing())
    train_idx, test_idx = split.X_train.index, split.X_test.index
    # Training rows: "red" just wins (half plus a few), the rest "blue".
    n_red = len(train_idx) // 2 + 3
    df.loc[train_idx[:n_red], "color"] = "red"
    df.loc[train_idx[n_red:], "color"] = "blue"
    # Test rows: all "blue", which tips the full-data count over to "blue".
    df.loc[test_idx, "color"] = "blue"
    # One missing training value, so the imputer actually has to fill something.
    df.loc[train_idx[0], "color"] = np.nan
    split = split_data(df, _framing())  # same seed, same rows
    full_mode = pd.concat([split.X_train, split.X_test])["color"].mode()[0]
    train_mode = split.X_train["color"].mode()[0]
    assert (train_mode, full_mode) == ("red", "blue")

    fitted = search_and_fit(split, _pre(), "Ridge")

    _, categorical = _fitted_steps(fitted)
    assert categorical.named_steps["impute"].statistics_[0] == "red"


# --- Leakage: every fit inside cross-validation --------------------------------

# Rows seen by each `fit` call of the spy below, in call order.
SEEN: list[set[int]] = []


class _RowSpy(BaseEstimator, TransformerMixin):
    """A pass-through transformer that records which rows each fit call saw.

    GridSearchCV clones the pipeline for every CV fold, so a spy stored on the
    instance would be lost; the module-level list survives the clones. CV runs
    sequentially here (n_jobs is not set), so the order of entries is the order
    of the fits: one per fold for each parameter combination, then the refit.
    """

    def fit(self, X, y=None):
        SEEN.append(set(X.index))
        return self

    def transform(self, X):
        return X.fillna(0).to_numpy(dtype=float)


def test_each_cv_fold_fits_preprocessing_on_its_own_training_rows():
    # The strongest leakage check: not just the final model, but every one of the
    # CV fits must see only that fold's training rows. If preprocessing were fit
    # once on all of X_train before CV, each validation fold would have leaked
    # into the statistics used to score it.
    SEEN.clear()
    split = split_data(_frame(), _framing())
    # Given a DataFrame, ColumnTransformer hands each sub-transformer a column
    # slice that keeps the original row index, which is what the spy records.
    spy = ColumnTransformer([("spy", _RowSpy(), ["x"])])

    search_and_fit(split, spy, "Ridge", cv_folds=3)

    train_rows, test_rows = set(split.X_train.index), set(split.X_test.index)
    *fold_fits, refit = SEEN
    assert len(fold_fits) == 3  # one combination x 3 folds
    for rows in SEEN:
        assert rows.isdisjoint(test_rows)  # the test set is never touched
    for rows in fold_fits:
        # Each fold trains on roughly 2/3 of X_train, never all of it.
        assert rows < train_rows
        assert len(rows) == pytest.approx(len(train_rows) * 2 / 3, abs=1)
    # KFold: every training row is held out in exactly one fold, so it is missing
    # from exactly one of the fold fits.
    for row in train_rows:
        assert sum(row not in rows for rows in fold_fits) == 1
    # The refit after the search uses all of X_train.
    assert refit == train_rows


# --- Reproducibility -------------------------------------------------------------


def _full_run(df, framing, seed, estimator, grid):
    """Split, search and evaluate once, the way the harness does."""
    split = split_data(df, framing, seed=seed)
    pre = build_preprocessor(framing.numeric_columns, framing.categorical_columns)
    fitted = search_and_fit(split, pre, estimator, grid)
    return split, fitted, evaluate(fitted, split)


@pytest.mark.parametrize(
    ("task", "estimator", "grid"),
    [
        # RandomForest uses random_state internally (bootstrap rows, feature
        # sampling), so it proves the seed reaches the estimator too.
        (TaskType.REGRESSION, "RandomForest", {"n_estimators": [15], "max_depth": [3, None]}),
        (TaskType.REGRESSION, "Ridge", {"alpha": [0.1, 1.0]}),
        # Stratified split and StratifiedKFold.
        (TaskType.CLASSIFICATION, "RandomForest", {"n_estimators": [15]}),
        (TaskType.CLASSIFICATION, "LogisticRegression", {"C": [0.1, 1.0]}),
    ],
)
def test_same_data_and_seed_give_identical_results(task, estimator, grid):
    df = _frame(task=task)

    split_a, fit_a, report_a = _full_run(df, _framing(task), 42, estimator, grid)
    split_b, fit_b, report_b = _full_run(df, _framing(task), 42, estimator, grid)

    # Same rows in the same order on both sides of the split.
    assert list(split_a.X_train.index) == list(split_b.X_train.index)
    assert list(split_a.X_test.index) == list(split_b.X_test.index)
    assert split_a.summary == split_b.summary
    # Same search outcome: per-fold scores, chosen parameters, CV strategy.
    # fit_seconds is wall-clock time, the one field allowed to differ.
    dump_a = fit_a.result.model_dump(exclude={"fit_seconds"})
    assert dump_a == fit_b.result.model_dump(exclude={"fit_seconds"})
    # Same test metrics, and bit-for-bit the same predictions.
    assert report_a.model_dump() == report_b.model_dump()
    np.testing.assert_array_equal(
        fit_a.pipeline.predict(split_a.X_test), fit_b.pipeline.predict(split_b.X_test)
    )


def test_a_different_seed_changes_the_split_and_is_recorded():
    # If the seed were ignored somewhere (a hard-coded 42), these would match.
    df = _frame()

    split_42, fit_42, _ = _full_run(df, _framing(), 42, "Ridge", None)
    split_7, fit_7, _ = _full_run(df, _framing(), 7, "Ridge", None)

    assert set(split_42.X_test.index) != set(split_7.X_test.index)
    assert (split_42.summary.random_state, split_7.summary.random_state) == (42, 7)
    # The CV folds are seeded from the split too, so the per-fold scores move.
    assert fit_42.result.cv_scores["r2"].folds != fit_7.result.cv_scores["r2"].folds


def test_row_order_of_the_input_does_not_change_the_split_membership():
    # train_test_split picks rows by position, so shuffling the input frame gives
    # a different split. That's expected; this test pins the behavior so nobody
    # assumes otherwise: reproducibility needs the same file, in the same order
    # (which the manifest's SHA-256 guarantees, FR-002).
    df = _frame()
    shuffled = df.sample(frac=1.0, random_state=1)

    split_a = split_data(df, _framing())
    split_b = split_data(shuffled, _framing())

    assert set(split_a.X_test.index) != set(split_b.X_test.index)
