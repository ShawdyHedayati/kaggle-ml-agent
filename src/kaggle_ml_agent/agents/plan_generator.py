"""LLM planning via pydantic-ai, plus a fixed offline planner.

Owner: Area A (Bellarose).
Requirements: FR-2.1, FR-2.2, FR-006, NFR-003, NFR-008 (offline mode).

The planner returns typed plan objects only. It never fits models or edits data.
`provider="none"` must return a fixed deterministic plan so tests and demos run offline.
"""

from __future__ import annotations

from pydantic import BaseModel

from .llm_models import (
    Baseline,
    CandidateModel,
    CVPlan,
    CVStrategy,
    ExecutionPlan,
    PreprocessingPlan,
    SplitPolicy,
    TaskFraming,
)
from .models import RunConfig, TaskType


class ProfileInput(BaseModel):
    """The part of the dataset profile the planner needs.

    TODO: swap for Kyle's DatasetProfile once ml_tools lands. Field names are
    my guess at what it'll have.
    """

    target_column: str
    task_type: TaskType
    numeric_columns: list[str]
    categorical_columns: list[str]
    n_rows: int
    minority_class_fraction: float | None = None
    has_missing_values: bool = False


# Linear models need scaling, trees don't. Listed out so scaling_reason
# is actually true.
_NEEDS_SCALING = {"Ridge", "Lasso", "LogisticRegression"}


def _candidates_for(task: TaskType) -> list[CandidateModel]:
    if task is TaskType.REGRESSION:
        linear = CandidateModel(
            estimator="Ridge",
            param_grid={"alpha": [0.1, 1.0, 10.0]},
            interpretability="High, coefficients map to features",
            expected_training_cost="Low",
            assumptions="Roughly linear, low multicollinearity",
            sensitive_to_scaling=True,
            sensitive_to_outliers=True,
            reason="Cheap linear baseline above the dummy",
        )
    else:
        linear = CandidateModel(
            estimator="LogisticRegression",
            param_grid={"C": [0.1, 1.0, 10.0]},
            interpretability="High, coefficients are log-odds",
            expected_training_cost="Low",
            assumptions="Roughly linear decision boundary",
            sensitive_to_scaling=True,
            sensitive_to_outliers=True,
            reason="Cheap linear baseline above the dummy",
        )

    forest = CandidateModel(
        estimator="RandomForest",
        param_grid={"n_estimators": [100, 200], "max_depth": [10, None]},
        interpretability="Medium, feature importances but no coefficients",
        expected_training_cost="Medium",
        assumptions="None about the functional form",
        sensitive_to_scaling=False,
        sensitive_to_outliers=False,
        reason="Handles non-linearity and mixed feature types without much tuning",
    )
    return [linear, forest]


def offline_plan(profile: ProfileInput, config: RunConfig) -> ExecutionPlan:
    """Build a plan from fixed rules. Same inputs, same plan."""
    is_classification = profile.task_type is TaskType.CLASSIFICATION
    candidates = _candidates_for(profile.task_type)

    # Scale if any candidate needs it. Doesn't hurt the trees and keeps
    # preprocessing the same for every candidate, so the comparison is fair.
    needs_scaling = any(c.estimator in _NEEDS_SCALING for c in candidates)
    if needs_scaling:
        scaling_reason = "At least one candidate is distance or coefficient based"
    else:
        scaling_reason = "All candidates are tree based and scale invariant"

    # The rule my Sprint 0 spike turned up. The models kept picking plain KFold
    # on an 11% positive class, which makes the fold scores meaningless.
    # FR-011 says stratify when valid, so offline always does.
    strategy: CVStrategy
    baseline: Baseline
    if is_classification:
        strategy = "StratifiedKFold"
        scoring = ["accuracy", "f1_macro"]
        baseline = "DummyClassifier"
    else:
        strategy = "KFold"
        scoring = ["neg_mean_absolute_error", "neg_root_mean_squared_error", "r2"]
        baseline = "DummyRegressor"

    return ExecutionPlan(
        framing=TaskFraming(
            task_type=profile.task_type,
            target_column=profile.target_column,
            excluded_columns=[],
            reason=(
                f"Fixed offline policy: caller supplied task={profile.task_type.value} "
                f"for target '{profile.target_column}'."
            ),
        ),
        baseline=baseline,
        candidates=candidates,
        preprocessing=PreprocessingPlan(
            numeric_imputation="median",
            categorical_imputation="most_frequent",
            categorical_encoding="one_hot",
            unknown_category_handling="ignore",
            apply_scaling=needs_scaling,
            scaling_reason=scaling_reason,
        ),
        split=SplitPolicy(random_state=config.seed, stratify=is_classification),
        cv=CVPlan(
            strategy=strategy,
            # 1000 is our call, not a requirement. Fewer folds on small data so
            # the test folds aren't tiny.
            n_splits=5 if profile.n_rows >= 1000 else 3,
            scoring=scoring,
            search_method="GridSearchCV",
        ),
    )


def generate_plan(profile: ProfileInput, config: RunConfig) -> ExecutionPlan:
    """Entry point the graph calls. Only the offline path works right now."""
    if config.provider == "none":
        return offline_plan(profile, config)
    raise NotImplementedError(
        f"Live planner for provider={config.provider!r} lands in Sprint 3. "
        "Use provider='none' until then."
    )
