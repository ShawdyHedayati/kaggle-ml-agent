"""Leakage-safe preprocessing and the train/test split.

Owner: Area C (Kyle).
Requirements: FR-009 (leakage-safe preprocessing), FR-010 (transformations),
FR-011 (data split), NFR-002 (no leakage), NFR-004 (seed 42).

`build_preprocessor` returns an unfitted transformer. It is only ever fitted inside a
Pipeline on training rows (see `modeling.search_and_fit`), never on the full data.
"""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    FunctionTransformer,
    OneHotEncoder,
    OrdinalEncoder,
    QuantileTransformer,
    StandardScaler,
)

from kaggle_ml_agent.agents.models import TaskType

from .registry import register_tool
from .schemas import DataSplit, PreprocessingConfig, SplitSummary, TaskInference

DEFAULT_SEED = 42
DEFAULT_TEST_SIZE = 0.2
# Placeholder for a missing category when `categorical_imputation="constant"`.
MISSING_CATEGORY = "__missing__"


# sklearn ships no type hints, so mypy sees the base class as Any.
class QuantileScaler(QuantileTransformer):  # type: ignore[misc]
    """`QuantileTransformer` that maps to a normal distribution, minus one warning.

    sklearn already lowers `n_quantiles` to the number of training rows when there
    are fewer than 1000, but it warns every time, which is every CV fold on most
    Kaggle-sized data. This only silences that warning. A module-level class, so
    fitted pipelines can still be pickled.
    """

    def fit(self: QuantileScaler, X: Any, y: Any = None) -> QuantileScaler:
        """Fit on training rows, like `QuantileTransformer.fit`.

        Args:
            X: Numeric training features.
            y: Ignored.

        Returns:
            The fitted transformer.
        """
        # catch_warnings restores the global warning filters on exit, so this only
        # affects this one fit call, and only this one message.
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="n_quantiles .* is greater than")
            super().fit(X, y)
        return self


def _numeric_steps(config: PreprocessingConfig) -> Pipeline:
    # Impute before scaling: neither scaler accepts NaN. The imputer's median/mean
    # is learned from the training rows of each CV fold only (NFR-002).
    impute = SimpleImputer(strategy=config.numeric_imputation, fill_value=0)
    steps: list[tuple[str, object]] = [("impute", impute)]
    if config.apply_scaling:
        scaler: StandardScaler | QuantileScaler
        if config.scaling_method == "quantile":
            # Each value is replaced by its rank among the training rows, then mapped
            # onto a standard normal curve. A 1e6 outlier just becomes "the largest
            # value" (about +5), so it can't stretch the scale for everyone else the
            # way it does with StandardScaler's mean and std.
            # subsample only kicks in above 10k rows; seeded so that stays reproducible.
            scaler = QuantileScaler(output_distribution="normal", random_state=DEFAULT_SEED)
        else:
            # (x - mean) / std, both learned from the training rows.
            scaler = StandardScaler()
        # Named "scale" either way. Code that inspects the fitted pipeline looks for
        # this step name (the scaled/unscaled note in feature_importances, PR #58).
        steps.append(("scale", scaler))
    return Pipeline(steps)


def _as_object(X: pd.DataFrame) -> pd.DataFrame:
    """Cast categorical features to object dtype before imputing.

    `profile_dataset` treats bool columns as categorical, but SimpleImputer rejects
    bool dtype. This is a module-level function, not a lambda, so fitted pipelines
    can still be pickled.
    """
    return X.astype(object)


def _categorical_steps(config: PreprocessingConfig) -> Pipeline:
    impute = SimpleImputer(strategy=config.categorical_imputation, fill_value=MISSING_CATEGORY)
    encoder: OneHotEncoder | OrdinalEncoder
    if config.categorical_encoding == "one_hot":
        encoder = OneHotEncoder(handle_unknown=config.unknown_category_handling)
    elif config.unknown_category_handling == "ignore":
        # OrdinalEncoder has no "ignore"; unseen categories get their own code instead.
        encoder = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
    else:
        encoder = OrdinalEncoder(handle_unknown="error")
    return Pipeline(
        [
            ("to_object", FunctionTransformer(_as_object, feature_names_out="one-to-one")),
            ("impute", impute),
            ("encode", encoder),
        ]
    )


@register_tool("build_preprocessor")
def build_preprocessor(
    numeric_columns: list[str],
    categorical_columns: list[str],
    config: PreprocessingConfig | None = None,
) -> ColumnTransformer:
    """Build the FR-010 preprocessing for the given feature roles.

    Numeric columns are imputed and, when `config.apply_scaling` is set, scaled with
    `StandardScaler` or (with `scaling_method="quantile"`) mapped to a normal
    distribution by quantiles. `config.target_transform` isn't used here; it goes to
    `search_and_fit`.
    Categorical columns are cast to object (so bool columns work), imputed and
    encoded. Columns not listed are dropped.

    Args:
        numeric_columns: Numeric features, usually `TaskInference.numeric_columns`.
        categorical_columns: Categorical features.
        config: Imputation, encoding, unknown-category and scaling choices. Defaults
            to median / most frequent / one-hot / ignore / scaled.

    Returns:
        An unfitted ColumnTransformer. Fit it inside a Pipeline on training data only.

    Raises:
        ValueError: If no feature columns are given or a column is in both lists.
    """
    config = config or PreprocessingConfig()
    if not numeric_columns and not categorical_columns:
        raise ValueError("build_preprocessor needs at least one feature column.")
    overlap = sorted(set(numeric_columns) & set(categorical_columns))
    if overlap:
        raise ValueError(f"Columns listed as both numeric and categorical: {overlap}")
    transformers: list[tuple[str, Pipeline, list[str]]] = []
    if numeric_columns:
        transformers.append(("numeric", _numeric_steps(config), list(numeric_columns)))
    if categorical_columns:
        transformers.append(("categorical", _categorical_steps(config), list(categorical_columns)))
    return ColumnTransformer(transformers, remainder="drop")


def _can_stratify(y: pd.Series, test_size: float) -> str | None:
    counts = y.value_counts()
    if counts.min() < 2:
        return f"class {counts.idxmin()!r} has only {counts.min()} row"
    n_test = round(len(y) * test_size)
    if n_test < len(counts):
        return f"test set of {n_test} rows is smaller than the {len(counts)} classes"
    return None


def assign_split_positions(
    df: pd.DataFrame,
    target_column: str,
    task: TaskType | None = None,
    test_size: float = DEFAULT_TEST_SIZE,
    seed: int = DEFAULT_SEED,
) -> tuple[list[int], list[int]]:
    """Assign rows before feature profiling, using only target values for stratification.

    Positional indices remain unambiguous when the input DataFrame has duplicate index
    labels. Missing targets are omitted from both partitions.
    """
    if target_column not in df:
        raise ValueError(f"Target '{target_column}' is not in the data.")
    y = df[target_column]
    # Work with row positions, not index labels: positions always pick exactly one row,
    # even if the index has duplicate labels.
    positions = np.flatnonzero(y.notna().to_numpy())
    y = y.iloc[positions]
    if len(positions) < 4:
        raise ValueError(f"Only {len(positions)} rows have a target; need at least 4 to split.")
    # Only used when --task wasn't given, to decide whether to stratify. An ambiguous
    # target pauses for --task in frame_task anyway.
    inferred_classification = not pd.api.types.is_numeric_dtype(y) or y.nunique() == 2
    if pd.api.types.is_numeric_dtype(y) and pd.api.types.is_integer_dtype(y) and y.nunique() <= 10:
        inferred_classification = True
    classification = (
        task is TaskType.CLASSIFICATION if task is not None else inferred_classification
    )
    stratify = y if classification and _can_stratify(y, test_size) is None else None
    train, test = train_test_split(
        positions, test_size=test_size, random_state=seed, stratify=stratify
    )
    return train.tolist(), test.tolist()


@register_tool("split_data")
def split_data(
    df: pd.DataFrame,
    framing: TaskInference,
    test_size: float = DEFAULT_TEST_SIZE,
    seed: int = DEFAULT_SEED,
    stratify: bool | None = None,
    assigned_positions: tuple[list[int], list[int]] | None = None,
) -> DataSplit:
    """Split features and target into train and test sets with a recorded policy.

    Rows with a missing target are dropped first and counted. Classification is
    stratified by default when every class has at least two rows (FR-011).

    Args:
        df: The full dataset. Not modified.
        framing: Output of `infer_task`; supplies the target and feature columns.
        test_size: Fraction of rows held out for the test set.
        seed: `random_state` for the split (NFR-004).
        stratify: Force stratification on or off. None means "classification only".
        assigned_positions: Optional fixed (train, test) positional membership chosen
            before profiling. Positions refer to rows in `df` and missing-target rows
            are excluded.

    Returns:
        A `DataSplit` holding the four frames and a `SplitSummary`.

    Raises:
        ValueError: If `test_size` is not between 0 and 1, columns are missing,
            stratification is forced but impossible, or too few rows remain.
    """
    if not 0 < test_size < 1:
        raise ValueError(f"test_size must be between 0 and 1, got {test_size}")
    features = [*framing.numeric_columns, *framing.categorical_columns]
    missing = [c for c in [*features, framing.target_column] if c not in df.columns]
    if missing:
        raise ValueError(f"Columns from the framing are not in the data: {missing}")

    has_target = df[framing.target_column].notna()
    X = df.loc[has_target, features]
    y = df.loc[has_target, framing.target_column]
    if len(y) < 4:
        raise ValueError(f"Only {len(y)} rows have a target; need at least 4 to split.")

    is_classification = framing.task_type is TaskType.CLASSIFICATION
    want = is_classification if stratify is None else stratify
    problem = _can_stratify(y, test_size) if want else None
    if problem and stratify:
        raise ValueError(f"Cannot stratify: {problem}.")
    stratified = want and problem is None
    note = f"not stratified: {problem}" if problem else None

    if assigned_positions is None:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=seed, stratify=y if stratified else None
        )
    else:
        # Reuse the membership fixed before profiling (ADR 0006) instead of splitting again,
        # so the test rows are exactly the ones the profile and planner never saw.
        # A target can turn missing after the membership was fixed, for example "$20,000"
        # text that the numeric coercion can't parse. Drop those rows from both sides, the
        # same way rows with a blank target are dropped; membership doesn't change otherwise.
        usable = has_target.to_numpy()
        train_positions = [p for p in assigned_positions[0] if usable[p]]
        test_positions = [p for p in assigned_positions[1] if usable[p]]
        if not test_positions:
            raise ValueError("The fixed final test split has no rows with a target.")
        X_train = df.iloc[train_positions].loc[:, features]
        X_test = df.iloc[test_positions].loc[:, features]
        y_train = df.iloc[train_positions][framing.target_column]
        y_test = df.iloc[test_positions][framing.target_column]
        if X_train.empty:
            raise ValueError("The fixed development split has no training rows.")
    summary = SplitSummary(
        target_column=framing.target_column,
        task_type=framing.task_type,
        feature_columns=features,
        n_train=len(X_train),
        n_test=len(X_test),
        n_dropped_missing_target=int((~has_target).sum()),
        test_size=test_size,
        random_state=seed,
        stratified=stratified,
        note=note,
    )
    return DataSplit(X_train, X_test, y_train, y_test, summary)
