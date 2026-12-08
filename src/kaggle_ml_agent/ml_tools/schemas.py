"""Typed results returned by the ML tools.

Owner: Area C (Kyle).
Requirements: FR-003, FR-004, FR-005, FR-010 to FR-015.

These stay local to `ml_tools/` until they stop changing, then get proposed for
promotion into `agents/models.py` (see docs/adr/0003-ml-tool-result-models.md).
Field names on `DatasetProfile` match Area A's `ProfileInput` so the planner can
switch over without renaming. `DataSplit` and `FittedModel` are dataclasses because
they hold DataFrames and a fitted sklearn pipeline, which are not JSON data; the
graph stores their `summary` / `result` instead.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import pandas as pd
from pydantic import BaseModel, Field
from sklearn.pipeline import Pipeline

from kaggle_ml_agent.agents.models import TaskType

ColumnKind = Literal["numeric", "categorical", "datetime"]


class ColumnProfile(BaseModel):
    """FR-003 / FR-004 facts about one column. Observations only, no advice."""

    name: str
    dtype: str
    kind: ColumnKind
    n_missing: int
    missing_fraction: float
    n_unique: int
    is_constant: bool
    is_identifier_like: bool
    # A text column whose values parse as numbers once `$`, `,` and spaces are removed.
    is_numeric_like_text: bool = False
    parse_failures: int = 0
    mean: float | None = None
    std: float | None = None
    min: float | None = None
    max: float | None = None
    skew: float | None = None
    n_outliers_iqr: int | None = None
    top_values: dict[str, int] = Field(default_factory=dict)


class TargetProfile(BaseModel):
    """The target column, plus class balance when it has few distinct values."""

    name: str
    kind: ColumnKind
    n_missing: int
    n_unique: int
    is_integer_valued: bool
    is_numeric_like_text: bool
    skew: float | None = None
    class_fractions: dict[str, float] | None = None
    minority_class_fraction: float | None = None


class DatasetProfile(BaseModel):
    """Output of `profile_dataset`: schema checks (FR-003) and EDA (FR-004)."""

    n_rows: int
    n_columns: int
    columns: list[ColumnProfile]
    duplicate_column_names: list[str] = Field(default_factory=list)
    n_duplicate_rows: int
    constant_columns: list[str] = Field(default_factory=list)
    identifier_columns: list[str] = Field(default_factory=list)
    numeric_like_text_columns: list[str] = Field(default_factory=list)
    target_column: str | None = None
    target: TargetProfile | None = None
    # Usable features: excludes the target, constants, identifiers, datetimes and
    # numeric-like text that hasn't been coerced yet.
    numeric_columns: list[str] = Field(default_factory=list)
    categorical_columns: list[str] = Field(default_factory=list)
    excluded_columns: dict[str, str] = Field(default_factory=dict)
    has_missing_values: bool
    minority_class_fraction: float | None = None
    # Set when the target has class fractions; Area A scales its imbalance line by it.
    n_classes: int | None = None
    # FR-004 asks to keep these two apart.
    observations: list[str] = Field(default_factory=list)
    recommendations: list[str] = Field(default_factory=list)


class CoercionReport(BaseModel):
    """What `coerce_numeric_columns` changed in one column."""

    column: str
    n_converted: int
    n_failed: int
    failed_examples: list[str] = Field(default_factory=list)
    # The unit stripped from the values ("hp", "km/h"), if they had one.
    unit: str | None = None
    # Values written as a range ("70-85 hp"), stored as the midpoint.
    n_ranges: int = 0


class TaskInference(BaseModel):
    """Output of `infer_task` (FR-005): the framing plus the evidence behind it."""

    task_type: TaskType
    target_column: str
    needs_confirmation: bool
    reason: str
    evidence: list[str] = Field(default_factory=list)
    numeric_columns: list[str]
    categorical_columns: list[str]
    excluded_columns: dict[str, str] = Field(default_factory=dict)


# Same option names as Area A's PreprocessingPlan, so a plan maps over field by field.
NumericImputation = Literal["median", "mean", "constant"]
CategoricalImputation = Literal["most_frequent", "constant"]
CategoricalEncoding = Literal["one_hot", "ordinal"]
UnknownHandling = Literal["ignore", "error"]
ScalingMethod = Literal["standard", "quantile"]
TargetTransform = Literal["none", "log1p"]
ParamValue = str | int | float | bool | None


class PreprocessingConfig(BaseModel):
    """FR-010 choices for `build_preprocessor`."""

    numeric_imputation: NumericImputation = "median"
    categorical_imputation: CategoricalImputation = "most_frequent"
    categorical_encoding: CategoricalEncoding = "one_hot"
    unknown_category_handling: UnknownHandling = "ignore"
    apply_scaling: bool = True
    # Only used when apply_scaling is True. "quantile" maps each numeric column to a
    # normal distribution, which tames heavy tails and outliers.
    scaling_method: ScalingMethod = "standard"
    # Regression only. Not part of the ColumnTransformer (that only sees X); pass it
    # to `search_and_fit(target_transform=...)`.
    target_transform: TargetTransform = "none"


class SplitSummary(BaseModel):
    """FR-011 record of how the train/test split was made."""

    target_column: str
    task_type: TaskType
    feature_columns: list[str]
    n_train: int
    n_test: int
    n_dropped_missing_target: int
    test_size: float
    random_state: int
    stratified: bool
    note: str | None = None


@dataclass(frozen=True)
class DataSplit:
    """`X_train`, `X_test`, `y_train`, `y_test` plus the recorded split policy."""

    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_test: pd.Series
    summary: SplitSummary


class CVScore(BaseModel):
    """One metric across CV folds. Error metrics are positive (lower is better)."""

    mean: float
    std: float
    folds: list[float]


class FitResult(BaseModel):
    """FR-012 / FR-013 summary of one bounded search on the full pipeline."""

    estimator: str
    task_type: TaskType
    best_params: dict[str, ParamValue] = Field(default_factory=dict)
    n_combinations: int
    cv_strategy: str
    cv_folds: int
    primary_metric: str
    cv_scores: dict[str, CVScore]
    # Mean score on the CV training folds for the best parameters, same names and
    # signs as `cv_scores`. Compared with the CV score to spot over/underfitting.
    train_scores: dict[str, float] = Field(default_factory=dict)
    # "log1p" means the model was fit on log1p(y); scores are still on y's scale.
    target_transform: TargetTransform = "none"
    fit_seconds: float


@dataclass(frozen=True)
class FittedModel:
    """The refit preprocessing + estimator pipeline and its search summary."""

    pipeline: Pipeline
    result: FitResult


class Metric(BaseModel):
    """A test-set metric. `value` is None only with a reason (FR-014)."""

    name: str
    value: float | None
    unavailable_reason: str | None = None


class EvaluationReport(BaseModel):
    """FR-014 test-set metrics for one fitted model, next to its CV summary."""

    estimator: str
    task_type: TaskType
    n_test: int
    metrics: list[Metric]
    cv_scores: dict[str, CVScore]
    # Copied from the `FitResult`, so `diagnose` needs only evaluation reports.
    primary_metric: str | None = None
    train_scores: dict[str, float] = Field(default_factory=dict)

    def value(self: EvaluationReport, name: str) -> float | None:
        """Return a metric's value by name, or None if it is missing or unavailable.

        Args:
            name: Metric name, for example `mae` or `roc_auc`.

        Returns:
            The value, or None.
        """
        return next((m.value for m in self.metrics if m.name == name), None)


ImportanceMethod = Literal["impurity", "coefficient"]


class FeatureImportance(BaseModel):
    """One feature's share of the model's total importance (0 to 1)."""

    feature: str
    importance: float


class FeatureImportanceReport(BaseModel):
    """FR-4.2 importances for a fitted pipeline, by input column and by encoded feature.

    `columns` adds up one-hot outputs so each input column appears once.
    `encoded_features` keeps the names the preprocessor produced (`numeric__x`,
    `categorical__color_red`). Both are sorted most important first and each sums
    to 1, unless every importance is 0.
    """

    estimator: str
    method: ImportanceMethod | None
    columns: list[FeatureImportance] = Field(default_factory=list)
    encoded_features: list[FeatureImportance] = Field(default_factory=list)
    note: str | None = None
    unavailable_reason: str | None = None


class ModelDiagnostics(BaseModel):
    """FR-015 indicators for one evaluated model, all on `DiagnosticsReport.metric`.

    Scores follow the metric's own direction (errors positive, lower is better).
    Flags are None when the scores they need are missing.
    """

    estimator: str
    test_score: float | None
    cv_mean: float | None = None
    cv_std: float | None = None
    cv_folds: list[float] = Field(default_factory=list)
    train_score: float | None = None
    # Test-score gain over the baseline; positive means better, whatever the direction.
    improvement_over_baseline: float | None = None
    beats_baseline: bool | None = None
    unstable_folds: bool | None = None
    overfitting: bool | None = None
    underfitting: bool | None = None
    test_matches_cv: bool | None = None
    notes: list[str] = Field(default_factory=list)


class DiagnosticsReport(BaseModel):
    """FR-015 comparison of candidates against the baseline, with a trust verdict."""

    metric: str
    higher_is_better: bool
    baseline: ModelDiagnostics
    # Ranked best first on `metric`; models with no test score come last.
    candidates: list[ModelDiagnostics]
    best: str | None
    # Other test metrics where a different candidate beats `best` (FR-015).
    trade_offs: list[str] = Field(default_factory=list)
    trustworthy: bool
    reasons: list[str] = Field(default_factory=list)
