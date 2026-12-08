"""Typed schemas for LLM planning and critique.

Owner: Area A (Bellarose).
Requirements: FR-2.1, FR-2.2, FR-006, NFR-003.

Blocked on: graph/state types from Area B (`agents/models.py`). Import shared types
from there; don't redefine them here. Once stable, anything other areas need
(e.g. ExecutionPlan) should be proposed for promotion into `models.py`.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from .models import TaskType

# The five the calibration allows (FR-2.2). Anything else fails validation,
# which keeps the model's choices bounded.
Estimator = Literal[
    "Ridge",
    "Lasso",
    "RandomForest",
    "LightGBM",
    "LogisticRegression",
]

# Linear models need scaling, trees don't. Listed out so scaling_reason
# is actually true.
NEEDS_SCALING: frozenset[Estimator] = frozenset({"Ridge", "Lasso", "LogisticRegression"})

Baseline = Literal["DummyRegressor", "DummyClassifier"]

CVStrategy = Literal["KFold", "StratifiedKFold", "GroupKFold"]

SearchMethod = Literal["GridSearchCV", "RandomizedSearchCV"]


class TaskFraming(BaseModel):
    """FR-005. Why we think this is the task, not just what the task is."""

    task_type: TaskType
    target_column: str
    excluded_columns: list[str] = Field(default_factory=list)
    reason: str


class CandidateModel(BaseModel):
    """FR-006 wants the trade-offs per candidate, not just a name."""

    estimator: Estimator
    # None is part of sklearn's parameter value surface. The plan gate and executor
    # apply stricter estimator-specific bounds before any search starts.
    param_grid: dict[str, list[str | int | float | bool | None]] = Field(default_factory=dict)
    interpretability: str
    expected_training_cost: str
    assumptions: str
    sensitive_to_scaling: bool
    sensitive_to_outliers: bool
    reason: str


class PreprocessingPlan(BaseModel):
    """FR-010. The scaling decision carries a reason either way."""

    numeric_imputation: Literal["median", "mean", "constant"]
    categorical_imputation: Literal["most_frequent", "constant"]
    categorical_encoding: Literal["one_hot", "ordinal"]
    unknown_category_handling: Literal["ignore", "error"]
    apply_scaling: bool
    scaling_reason: str


class SplitPolicy(BaseModel):
    """FR-011 plus FR-3.3.

    random_state comes from RunConfig.seed so the audit trail shows the seed.
    """

    test_size: float = 0.2
    random_state: int = 42
    stratify: bool


class CVPlan(BaseModel):
    """FR-012. Calibration caps folds at 5 and the grid at 10."""

    strategy: CVStrategy
    n_splits: Literal[3, 5]
    scoring: list[str] = Field(min_length=1)
    search_method: SearchMethod
    max_param_combinations: int = Field(default=10, le=10)


class ExecutionPlan(BaseModel):
    """What the planner makes and the plan gate checks.

    TODO(area-a): propose for promotion into models.py once it stops moving,
    since Area C needs it too.
    """

    framing: TaskFraming
    baseline: Baseline
    candidates: list[CandidateModel] = Field(min_length=1, max_length=4)
    preprocessing: PreprocessingPlan
    split: SplitPolicy
    cv: CVPlan
