"""Typed results returned by the ML tools.

Owner: Area C (Kyle).
Requirements: FR-003, FR-004, FR-005.

These stay local to `ml_tools/` until they stop changing, then get proposed for
promotion into `agents/models.py` (see docs/adr/0003-ml-tool-result-models.md).
Field names on `DatasetProfile` match Area A's `ProfileInput` so the planner can
switch over without renaming.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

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
