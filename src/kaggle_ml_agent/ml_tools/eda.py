"""Loading, schema checks and deterministic EDA.

Owner: Area C (Kyle).
Requirements: FR-003 (schema validation), FR-004 (EDA).

Every function here is pure: it returns new objects and never changes its input.
"""

from __future__ import annotations

import csv
import math
from collections import Counter
from pathlib import Path

import pandas as pd

from .registry import register_tool
from .schemas import CoercionReport, ColumnKind, ColumnProfile, DatasetProfile, TargetProfile

# Characters stripped before trying to read text as a number ("$161,000" -> 161000).
_NUMERIC_TEXT_JUNK = r"[$,\s]"
# Share of non-missing values that must parse for a text column to count as numeric.
NUMERIC_LIKE_FRACTION = 0.95
# Text columns at least this unique are treated as row identifiers, not features.
IDENTIFIER_UNIQUE_FRACTION = 0.9
# Below this many rows, "mostly unique" is normal and says nothing about identifiers.
MIN_ROWS_FOR_IDENTIFIER = 20
# Above this skew a target or feature is flagged as heavily skewed.
SKEW_WARNING = 1.0
# Imbalance line for two classes, scaled by 2 / n_classes like Area A's `is_imbalanced`
# (10 classes trips at 4%). Tommy confirmed it on 10/27.
IMBALANCE_THRESHOLD = 0.2


@register_tool("load_csv")
def load_csv(path: str | Path) -> pd.DataFrame:
    """Read a CSV file the way every later tool expects.

    Strips a UTF-8 byte order mark (Excel adds one, and it would otherwise end up in
    the first column name) and spaces after delimiters.

    Args:
        path: Local CSV path.

    Returns:
        The loaded DataFrame.

    Raises:
        ValueError: If the header repeats a column name. pandas would silently
            rename the copy to `name.1`, which hides the problem (FR-003).
    """
    with open(path, encoding="utf-8-sig", newline="") as handle:
        header = next(csv.reader(handle, skipinitialspace=True), [])
    duplicates = sorted(name for name, count in Counter(header).items() if count > 1)
    if duplicates:
        raise ValueError(
            f"Duplicate column names in {path}: {duplicates}. Rename them so each is unique."
        )
    return pd.read_csv(path, encoding="utf-8-sig", skipinitialspace=True)


def _parse_numeric_text(series: pd.Series) -> pd.Series:
    cleaned = series.astype("string").str.replace(_NUMERIC_TEXT_JUNK, "", regex=True)
    return pd.to_numeric(cleaned, errors="coerce")


@register_tool("coerce_numeric_columns")
def coerce_numeric_columns(
    df: pd.DataFrame, columns: list[str]
) -> tuple[pd.DataFrame, list[CoercionReport]]:
    """Convert numbers stored as text (for example `$161000`) to floats.

    This is row by row and learns nothing from the data, so it is safe to run before
    the train/test split.

    Args:
        df: Input data. Not modified.
        columns: Columns to convert, usually `DatasetProfile.numeric_like_text_columns`.

    Returns:
        A copy of `df` with those columns converted, and one report per column.
        Values that still don't parse become missing and are counted in `n_failed`.

    Raises:
        ValueError: If a column is not in `df`.
    """
    missing = [c for c in columns if c not in df.columns]
    if missing:
        raise ValueError(f"Cannot coerce unknown columns: {missing}")
    out = df.copy()
    reports = []
    for column in columns:
        original = df[column]
        parsed = _parse_numeric_text(original)
        failed = original.notna() & parsed.isna()
        out[column] = parsed.astype("float64")
        reports.append(
            CoercionReport(
                column=column,
                n_converted=int((original.notna() & parsed.notna()).sum()),
                n_failed=int(failed.sum()),
                failed_examples=[str(v) for v in original[failed].unique()[:5]],
            )
        )
    return out, reports


def _as_float(value: object) -> float | None:
    try:
        number = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
    return None if math.isnan(number) or math.isinf(number) else number


def _column_kind(series: pd.Series) -> ColumnKind:
    if pd.api.types.is_datetime64_any_dtype(series):
        return "datetime"
    # Booleans are numeric to pandas but are really two categories.
    if pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series):
        return "numeric"
    return "categorical"


def _is_integer_id(series: pd.Series, n_rows: int) -> bool:
    # 1, 2, 3, ... with no gaps: a row number, not a measurement.
    if not pd.api.types.is_integer_dtype(series) or n_rows < MIN_ROWS_FOR_IDENTIFIER:
        return False
    if series.isna().any() or series.nunique() != n_rows:
        return False
    return bool((series.diff().dropna() == 1).all())


def _profile_column(series: pd.Series, name: str, n_rows: int) -> ColumnProfile:
    present = series.dropna()
    n_unique = int(present.nunique())
    kind = _column_kind(series)
    profile = ColumnProfile(
        name=name,
        dtype=str(series.dtype),
        kind=kind,
        n_missing=int(series.isna().sum()),
        missing_fraction=round(float(series.isna().mean()), 4) if n_rows else 0.0,
        n_unique=n_unique,
        is_constant=n_unique <= 1,
        is_identifier_like=False,
    )
    if kind == "numeric":
        values = present.astype("float64")
        q1, q3 = values.quantile(0.25), values.quantile(0.75)
        spread = 1.5 * (q3 - q1)
        profile.mean = _as_float(values.mean())
        profile.std = _as_float(values.std())
        profile.min = _as_float(values.min())
        profile.max = _as_float(values.max())
        profile.skew = _as_float(values.skew()) if len(values) > 2 else None
        profile.n_outliers_iqr = int(((values < q1 - spread) | (values > q3 + spread)).sum())
        profile.is_identifier_like = _is_integer_id(series, n_rows)
    elif kind == "categorical":
        profile.top_values = {str(k): int(v) for k, v in present.value_counts().head(5).items()}
        if len(present) and not pd.api.types.is_bool_dtype(series):
            parsed = _parse_numeric_text(present)
            if parsed.notna().mean() >= NUMERIC_LIKE_FRACTION:
                profile.is_numeric_like_text = True
                profile.parse_failures = int(parsed.isna().sum())
        profile.is_identifier_like = (
            not profile.is_numeric_like_text
            and n_rows >= MIN_ROWS_FOR_IDENTIFIER
            and len(present) > 0
            and n_unique / len(present) >= IDENTIFIER_UNIQUE_FRACTION
        )
    return profile


def _profile_target(series: pd.Series, column: ColumnProfile, max_classes: int) -> TargetProfile:
    present = series.dropna()
    is_integer_valued = column.kind == "numeric" and bool(
        (present.astype("float64") % 1 == 0).all()
    )
    target = TargetProfile(
        name=column.name,
        kind=column.kind,
        n_missing=column.n_missing,
        n_unique=column.n_unique,
        is_integer_valued=is_integer_valued,
        is_numeric_like_text=column.is_numeric_like_text,
        skew=column.skew,
    )
    if 0 < column.n_unique <= max_classes:
        fractions = present.astype("string").value_counts(normalize=True).sort_index()
        target.class_fractions = {str(k): round(float(v), 4) for k, v in fractions.items()}
        target.minority_class_fraction = min(target.class_fractions.values())
    return target


def _exclusion_reason(column: ColumnProfile, duplicates: set[str]) -> str | None:
    if column.name in duplicates:
        return "duplicate column name"
    if column.is_constant:
        return "constant (one distinct value or empty)"
    if column.is_identifier_like:
        return f"identifier-like ({column.n_unique} distinct values)"
    if column.kind == "datetime":
        return "datetime columns are not supported as features yet"
    if column.is_numeric_like_text:
        return "numbers stored as text; run coerce_numeric_columns first"
    return None


def _observations(profile: DatasetProfile, max_categories: int) -> list[str]:
    notes = [f"{profile.n_rows} rows, {profile.n_columns} columns."]
    if profile.n_duplicate_rows:
        notes.append(f"{profile.n_duplicate_rows} duplicate rows.")
    for col in profile.columns:
        if col.n_missing:
            notes.append(
                f"'{col.name}' is missing {col.n_missing} values ({col.missing_fraction:.1%})."
            )
        if (
            col.kind == "categorical"
            and col.n_unique > max_categories
            and not col.is_identifier_like
        ):
            notes.append(f"'{col.name}' has high cardinality ({col.n_unique} levels).")
        if col.skew is not None and abs(col.skew) > SKEW_WARNING:
            notes.append(f"'{col.name}' is skewed (skew {col.skew:.2f}).")
        if col.n_outliers_iqr:
            notes.append(f"'{col.name}' has {col.n_outliers_iqr} values outside 1.5 IQR.")
    if profile.target and profile.target.class_fractions:
        notes.append(f"Target class balance: {profile.target.class_fractions}.")
    return notes


def _recommendations(profile: DatasetProfile) -> list[str]:
    recs = []
    if profile.numeric_like_text_columns:
        recs.append(
            f"Convert {profile.numeric_like_text_columns} with coerce_numeric_columns, "
            "then profile again."
        )
    if profile.identifier_columns:
        recs.append(
            f"Leave identifier-like columns {profile.identifier_columns} out of the features."
        )
    if profile.duplicate_column_names:
        recs.append(f"Rename duplicate columns {profile.duplicate_column_names}.")
    target = profile.target
    if target is None:
        return recs
    # Only for targets that are clearly classes; a 15-level integer target may be a count.
    looks_like_classes = target.kind == "categorical" or target.n_unique == 2
    minority = target.minority_class_fraction
    line = IMBALANCE_THRESHOLD * 2 / max(profile.n_classes or 2, 2)
    if looks_like_classes and minority is not None and minority < line:
        recs.append(f"Minority class is under {line:.0%}; stratify the split and CV folds.")
    if not looks_like_classes and target.skew is not None and target.skew > SKEW_WARNING:
        recs.append("Target is right-skewed; consider fitting on log1p(target).")
    return recs


@register_tool("profile_dataset")
def profile_dataset(
    df: pd.DataFrame, target: str | None = None, max_categories: int = 20
) -> DatasetProfile:
    """Run schema checks and EDA on a DataFrame.

    Args:
        df: Input data. Not modified.
        target: Target column name, if known. Its class balance is reported when it
            has at most `max_categories` distinct values.
        max_categories: Above this many levels a text column is reported as high
            cardinality.

    Returns:
        A `DatasetProfile` with per-column facts, usable feature lists, excluded
        columns with reasons, and observations kept apart from recommendations.

    Raises:
        ValueError: If the data has no columns, or `target` is missing or duplicated.
    """
    if df.shape[1] == 0:
        raise ValueError("Dataset has no columns.")
    names = [str(c) for c in df.columns]
    duplicates = {name for name, count in Counter(names).items() if count > 1}
    if target is not None and target not in names:
        raise ValueError(f"Target column '{target}' not found. Available columns: {names}")
    if target in duplicates:
        raise ValueError(f"Target column '{target}' appears more than once; rename it.")

    n_rows = len(df)
    columns = [_profile_column(df.iloc[:, i], names[i], n_rows) for i in range(len(names))]
    profile = DatasetProfile(
        n_rows=n_rows,
        n_columns=len(names),
        columns=columns,
        duplicate_column_names=sorted(duplicates),
        n_duplicate_rows=int(df.duplicated().sum()),
        constant_columns=[c.name for c in columns if c.is_constant],
        identifier_columns=[c.name for c in columns if c.is_identifier_like],
        numeric_like_text_columns=[c.name for c in columns if c.is_numeric_like_text],
        target_column=target,
        has_missing_values=False,
    )
    for col in columns:
        if col.name == target:
            continue
        reason = _exclusion_reason(col, duplicates)
        if reason:
            profile.excluded_columns[col.name] = reason
        elif col.kind == "numeric":
            profile.numeric_columns.append(col.name)
        else:
            profile.categorical_columns.append(col.name)
    features = set(profile.numeric_columns) | set(profile.categorical_columns)
    profile.has_missing_values = any(c.n_missing for c in columns if c.name in features)

    if target is not None:
        target_col = next(c for c in columns if c.name == target)
        profile.target = _profile_target(df[target], target_col, max_categories)
        profile.minority_class_fraction = profile.target.minority_class_fraction
        if profile.target.class_fractions:
            profile.n_classes = len(profile.target.class_fractions)
    profile.observations = _observations(profile, max_categories)
    profile.recommendations = _recommendations(profile)
    return profile
