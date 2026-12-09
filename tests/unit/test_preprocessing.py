import pickle
import warnings

import numpy as np
import pandas as pd
import pytest

from kaggle_ml_agent.agents.models import TaskType
from kaggle_ml_agent.ml_tools.eda import profile_dataset
from kaggle_ml_agent.ml_tools.framing import infer_task
from kaggle_ml_agent.ml_tools.modeling import search_and_fit
from kaggle_ml_agent.ml_tools.preprocessing import (
    assign_split_positions,
    build_preprocessor,
    split_data,
)
from kaggle_ml_agent.ml_tools.schemas import PreprocessingConfig, TaskInference


def _framing(task=TaskType.REGRESSION, numeric=("x",), categorical=("c",)):
    return TaskInference(
        task_type=task,
        target_column="y",
        needs_confirmation=False,
        reason="test",
        numeric_columns=list(numeric),
        categorical_columns=list(categorical),
    )


def _frame(n=40):
    return pd.DataFrame(
        {
            "x": [float(i) if i % 5 else None for i in range(n)],
            "c": [["a", "b", None][i % 3] for i in range(n)],
            "y": [i % 2 for i in range(n)],
        }
    )


def test_default_preprocessor_imputes_scales_and_one_hots():
    pre = build_preprocessor(["x"], ["c"])

    out = pre.fit_transform(_frame())
    out = out.toarray() if hasattr(out, "toarray") else out

    assert not np.isnan(out).any()
    assert out.shape[1] == 1 + 2  # x scaled, c one-hot (a, b; missing imputed to a mode)
    assert abs(out[:, 0].mean()) < 1e-9


def test_unknown_category_is_ignored_by_default():
    pre = build_preprocessor([], ["c"]).fit(_frame())

    out = pre.transform(pd.DataFrame({"c": ["never seen"]}))
    out = out.toarray() if hasattr(out, "toarray") else out

    assert out.sum() == 0


def test_config_options_change_the_steps():
    config = PreprocessingConfig(
        numeric_imputation="constant",
        categorical_imputation="constant",
        categorical_encoding="ordinal",
        apply_scaling=False,
    )

    out = build_preprocessor(["x"], ["c"], config).fit_transform(_frame())

    assert out[0, 0] == 0.0  # x[0] missing, filled with 0 and not scaled
    assert out.shape[1] == 2  # ordinal: one column for c
    assert (
        build_preprocessor(
            [], ["c"], config.model_copy(update={"unknown_category_handling": "ignore"})
        )
        .fit(_frame())
        .transform(pd.DataFrame({"c": ["new"]}))[0, 0]
        == -1
    )


@pytest.mark.parametrize("encoding", ["one_hot", "ordinal"])
def test_bool_feature_is_categorical_and_fits_end_to_end(encoding):
    # Regression: SimpleImputer rejects bool dtype, so bool columns used to crash.
    df = pd.DataFrame(
        {"x": np.arange(40.0), "flag": [i % 2 == 0 for i in range(40)], "y": np.arange(40) * 1.5}
    )
    framing = infer_task(profile_dataset(df, target="y"))
    assert framing.categorical_columns == ["flag"]
    split = split_data(df, framing)
    pre = build_preprocessor(
        framing.numeric_columns,
        framing.categorical_columns,
        PreprocessingConfig(categorical_encoding=encoding),
    )

    fitted = search_and_fit(split, pre, "Ridge")
    restored = pickle.loads(pickle.dumps(fitted.pipeline))  # noqa: S301 - our own bytes

    np.testing.assert_allclose(
        restored.predict(split.X_test), fitted.pipeline.predict(split.X_test)
    )
    assert any("flag" in name for name in restored[:-1].get_feature_names_out())


@pytest.mark.parametrize(
    ("numeric", "categorical", "message"),
    [([], [], "at least one"), (["x"], ["x"], "both numeric and categorical")],
)
def test_preprocessor_rejects_bad_columns(numeric, categorical, message):
    with pytest.raises(ValueError, match=message):
        build_preprocessor(numeric, categorical)


def test_split_records_policy_and_drops_missing_target():
    df = _frame()
    df.loc[0, "y"] = None

    split = split_data(df, _framing())

    s = split.summary
    assert (s.n_train, s.n_test, s.n_dropped_missing_target) == (31, 8, 1)
    assert (s.random_state, s.test_size, s.stratified) == (42, 0.2, False)
    assert list(split.X_train.columns) == ["x", "c"]
    assert set(split.X_train.index).isdisjoint(split.X_test.index)


def test_fixed_split_drops_targets_that_became_missing_after_assignment():
    # The membership is fixed on the raw target; coercion can later turn some targets
    # into NaN (unparseable "$" text). Those rows must leave both sides, not reach the fit.
    df = _frame()
    train, test = assign_split_positions(df, "y", TaskType.REGRESSION, seed=42)
    df.loc[df.index[[train[0], test[0]]], "y"] = None

    split = split_data(df, _framing(), assigned_positions=(train, test))

    assert split.y_train.notna().all()
    assert split.y_test.notna().all()
    assert (split.summary.n_train, split.summary.n_test) == (len(train) - 1, len(test) - 1)
    assert split.summary.n_dropped_missing_target == 2


def test_fixed_split_with_no_usable_test_rows_is_refused():
    df = _frame()
    train, test = assign_split_positions(df, "y", TaskType.REGRESSION, seed=42)
    df.loc[df.index[test], "y"] = None

    with pytest.raises(ValueError, match="no rows with a target"):
        split_data(df, _framing(), assigned_positions=(train, test))


def test_split_is_reproducible_and_seeded():
    a = split_data(_frame(), _framing())
    b = split_data(_frame(), _framing())
    c = split_data(_frame(), _framing(), seed=7)

    assert a.X_test.index.tolist() == b.X_test.index.tolist()
    assert a.X_test.index.tolist() != c.X_test.index.tolist()


def test_assign_split_positions_handles_duplicate_indices_and_missing_targets():
    df = _frame()
    df.index = [i // 2 for i in range(len(df))]
    df.iloc[0, df.columns.get_loc("y")] = np.nan

    train, test = assign_split_positions(df, "y", TaskType.REGRESSION, seed=42)

    assert set(train).isdisjoint(test)
    assert len(train) + len(test) == int(df["y"].notna().sum())
    assert max(train + test) < len(df)


def test_classification_is_stratified():
    df = pd.DataFrame({"x": range(50), "c": ["a"] * 50, "y": ["yes"] * 10 + ["no"] * 40})

    split = split_data(df, _framing(TaskType.CLASSIFICATION))

    assert split.summary.stratified
    assert (split.y_test == "yes").sum() == 2


def test_stratify_falls_back_with_a_note_when_impossible():
    df = pd.DataFrame({"x": range(20), "c": ["a"] * 20, "y": ["rare"] + ["common"] * 19})

    split = split_data(df, _framing(TaskType.CLASSIFICATION))

    assert not split.summary.stratified
    assert "only 1 row" in (split.summary.note or "")
    with pytest.raises(ValueError, match="Cannot stratify"):
        split_data(df, _framing(TaskType.CLASSIFICATION), stratify=True)


@pytest.mark.parametrize(
    ("kwargs", "framing", "message"),
    [
        ({"test_size": 1.5}, _framing(), "between 0 and 1"),
        ({}, _framing(numeric=("nope",)), "not in the data"),
    ],
)
def test_split_rejects_bad_input(kwargs, framing, message):
    with pytest.raises(ValueError, match=message):
        split_data(_frame(), framing, **kwargs)


def test_split_needs_enough_rows():
    with pytest.raises(ValueError, match="need at least 4"):
        split_data(_frame(3), _framing())


def test_quantile_scaling_maps_numeric_columns_to_normal():
    rng = np.random.default_rng(1)
    # Heavy right tail plus one huge outlier.
    df = pd.DataFrame({"x": np.append(rng.lognormal(size=59), 1e6), "c": ["a"] * 60})
    pre = build_preprocessor(["x"], ["c"], PreprocessingConfig(scaling_method="quantile"))

    with warnings.catch_warnings():
        warnings.simplefilter("error")  # no n_quantiles warning on small data
        out = pre.fit_transform(df)
    x = np.asarray(out)[:, 0]

    assert (
        type(pre.named_transformers_["numeric"].named_steps["scale"]).__name__ == "QuantileScaler"
    )
    assert abs(float(np.median(x))) < 0.1
    # The outlier lands at the top of the normal range instead of millions.
    assert float(x.max()) < 6


def test_scaling_method_is_ignored_without_scaling():
    config = PreprocessingConfig(apply_scaling=False, scaling_method="quantile")
    steps = build_preprocessor(["x"], ["c"], config).transformers[0][1].named_steps

    assert list(steps) == ["impute"]


def test_quantile_pipeline_fits_and_pickles():
    df = _frame(60)
    df["y"] = [float(i) for i in range(60)]
    split = split_data(df, _framing())
    config = PreprocessingConfig(scaling_method="quantile")

    fitted = search_and_fit(split, build_preprocessor(["x"], ["c"], config), "Ridge")
    restored = pickle.loads(pickle.dumps(fitted.pipeline))  # noqa: S301 - our own bytes

    assert (restored.predict(split.X_test) == fitted.pipeline.predict(split.X_test)).all()
