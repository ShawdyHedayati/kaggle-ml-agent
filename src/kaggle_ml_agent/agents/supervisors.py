"""The four supervisor gates.

Owner: Area A (Bellarose).
Requirements: FR-6.1, FR-008, FR-016.

Gates (each returns models.SupervisorReview):
    1. plan: validates plan structure.
    2. pre_execution: file path and target column exist (deterministic, no LLM).
    3. outcome: checks step metrics; requests retry on error or R^2 < 0.
    4. final_answer: validates the final report before display.

Deterministic checks run first. The LLM may add critique but cannot override a
failed deterministic check (NFR-003).
"""

from __future__ import annotations

import csv
import math
from collections.abc import Mapping, Sized
from pathlib import Path

from .llm_models import ExecutionPlan
from .models import Decision, RunConfig, SupervisorReview, TaskType
from .plan_generator import ProfileInput

GATES: tuple[str, ...] = ("plan", "pre_execution", "outcome", "final_answer")

# Ours, not from the requirements. Below this the fold scores stop meaning
# anything without stratification. Worth asking Tommy whether it should just be
# "any class split that isn't roughly even".
IMBALANCE_THRESHOLD = 0.20

_STRATIFIED = {"StratifiedKFold"}

# RandomForest and LightGBM work for both, so they're in neither set.
_CLASSIFICATION_ONLY = {"LogisticRegression"}
_REGRESSION_ONLY = {"Ridge", "Lasso"}

_REGRESSION_ERROR_METRICS = {
    "neg_mean_absolute_error",
    "neg_root_mean_squared_error",
    "neg_mean_squared_error",
}


def _grid_size(param_grid: Mapping[str, Sized]) -> int:
    """How many fits the grid asks for.

    GridSearchCV multiplies the value lists, so 2 params with 4 values each is
    16 fits and not 2.
    """
    if not param_grid:
        return 1
    return math.prod(len(v) for v in param_grid.values())


def _metrics_fit_task(plan: ExecutionPlan) -> str | None:
    """Return what's wrong with cv.scoring, or None if it fits the task.

    FR-5.1 names MAE, RMSE and R2 for regression and accuracy and F1 for
    classification. I'm reading that as an error metric plus R2, or accuracy
    plus some F1.
    """
    scoring = set(plan.cv.scoring)

    if plan.framing.task_type is TaskType.REGRESSION:
        if not scoring & _REGRESSION_ERROR_METRICS:
            return "Regression plan has no MAE or RMSE in cv.scoring"
        if "r2" not in scoring:
            return "Regression plan has no r2 in cv.scoring"
        return None

    if "accuracy" not in scoring:
        return "Classification plan has no accuracy in cv.scoring"
    if not any(s.startswith("f1") for s in scoring):
        return "Classification plan has no F1 variant in cv.scoring"
    return None


def review_plan(
    plan: ExecutionPlan,
    profile: ProfileInput,
    config: RunConfig,
    iteration: int = 0,
) -> SupervisorReview:
    """FR-008. Runs before any non-baseline model is fitted.

    Needs the profile too, since imbalance is about the data, not the plan.

    Problems give REVISE until config.max_iterations is used up, then REJECT,
    so the graph has somewhere to end instead of looping.
    """
    evidence: list[str] = []
    recommendations: list[str] = []

    # FR-007. The Literal type stops a nonsense baseline name but not a
    # DummyClassifier on a regression task.
    wants = "DummyRegressor" if plan.framing.task_type is TaskType.REGRESSION else "DummyClassifier"
    if plan.baseline != wants:
        evidence.append(
            f"Baseline is {plan.baseline} but the task is {plan.framing.task_type.value}"
        )
        recommendations.append(f"Use {wants}")

    # The Literal only checks the name is on the allowlist, not that it fits
    # the task. LogisticRegression on a regression target would still validate.
    task = plan.framing.task_type
    wrong = _REGRESSION_ONLY if task is TaskType.CLASSIFICATION else _CLASSIFICATION_ONLY
    for candidate in plan.candidates:
        if candidate.estimator in wrong:
            evidence.append(f"{candidate.estimator} doesn't fit a {task.value} task")
            recommendations.append(f"Swap {candidate.estimator} for a {task.value} model")

    # The rule the Sprint 0 spike turned up. llama3.1:8b picked plain KFold on
    # an 11% positive class in 15 of 20 plans and every one passed validation.
    fraction = profile.minority_class_fraction
    if (
        plan.framing.task_type is TaskType.CLASSIFICATION
        and fraction is not None
        and fraction < IMBALANCE_THRESHOLD
    ):
        if plan.cv.strategy not in _STRATIFIED:
            evidence.append(
                f"Minority class is {fraction:.0%} of rows but cv.strategy is {plan.cv.strategy}"
            )
            recommendations.append("Use StratifiedKFold")
        if not plan.split.stratify:
            evidence.append(
                f"Minority class is {fraction:.0%} of rows but the train/test "
                "split is not stratified"
            )
            recommendations.append("Set split.stratify=True")

    # FR-4.1. The schema caps max_param_combinations but not the grid itself,
    # so count the actual grid.
    for candidate in plan.candidates:
        size = _grid_size(candidate.param_grid)
        if size > plan.cv.max_param_combinations:
            evidence.append(
                f"{candidate.estimator} grid is {size} combinations, over the "
                f"cap of {plan.cv.max_param_combinations}"
            )
            recommendations.append(f"Trim the {candidate.estimator} param_grid")

    # FR-010. The reason is only worth recording if it matches the decision.
    scaling_needed = any(
        c.estimator in {"Ridge", "Lasso", "LogisticRegression"} for c in plan.candidates
    )
    if scaling_needed and not plan.preprocessing.apply_scaling:
        evidence.append("Plan includes a coefficient-based estimator but apply_scaling is False")
        recommendations.append("Scale the numeric features or drop that estimator")

    # NFR-4. If the plan has its own seed, two identical runs won't match.
    if plan.split.random_state != config.seed:
        evidence.append(
            f"Plan seed is {plan.split.random_state} but the run is configured with {config.seed}"
        )
        recommendations.append(f"Set split.random_state={config.seed}")

    problem = _metrics_fit_task(plan)
    if problem:
        evidence.append(problem)
        recommendations.append("Fix cv.scoring to match the task type")

    if not evidence:
        return SupervisorReview(
            gate="plan",
            decision=Decision.ACCEPT,
            evidence=[
                f"{len(plan.candidates)} candidates against {plan.baseline}",
                f"{plan.cv.strategy} at {plan.cv.n_splits} folds, "
                f"scoring {', '.join(plan.cv.scoring)}",
            ],
        )

    if iteration >= config.max_iterations:
        evidence.append(f"Revision budget spent ({iteration} of {config.max_iterations})")
        return SupervisorReview(
            gate="plan",
            decision=Decision.REJECT,
            evidence=evidence,
            recommendations=recommendations,
        )

    return SupervisorReview(
        gate="plan",
        decision=Decision.REVISE,
        evidence=evidence,
        recommendations=recommendations,
    )


def _read_header(path: Path) -> list[str] | None:
    """Read only the header so I don't load the whole file to check one name."""
    # utf-8-sig strips the BOM Excel adds. Plain utf-8 leaves it on the first
    # column name and the target match fails.
    try:
        with path.open(newline="", encoding="utf-8-sig") as f:
            return next(csv.reader(f))
    except (OSError, StopIteration, UnicodeDecodeError):
        return None


def review_pre_execution(
    dataset_path: str | Path,
    plan: ExecutionPlan,
) -> SupervisorReview:
    """Check the file and target column before anything runs.

    REJECT if the run can't go ahead, REVISE if the plan can be fixed. A missing
    target is REVISE because ask_user can get the right name (FR-6.2).
    """
    path = Path(dataset_path)
    evidence: list[str] = []
    recommendations: list[str] = []

    if not path.exists():
        return SupervisorReview(
            gate="pre_execution",
            decision=Decision.REJECT,
            evidence=[f"Dataset path does not exist: {path}"],
            recommendations=["Check --dataset or re-run the download"],
        )

    if not path.is_file():
        return SupervisorReview(
            gate="pre_execution",
            decision=Decision.REJECT,
            evidence=[f"Dataset path is not a file: {path}"],
            recommendations=["Point --dataset at a CSV, not a directory"],
        )

    header = _read_header(path)
    if header is None:
        return SupervisorReview(
            gate="pre_execution",
            decision=Decision.REJECT,
            evidence=[f"Could not read a header row from {path.name}"],
            recommendations=["Confirm the file is a non-empty UTF-8 CSV"],
        )

    columns = set(header)
    target = plan.framing.target_column

    if target not in columns:
        near = [c for c in header if c.lower() == target.lower()]
        recommendations.append(
            f"Column '{near[0]}' differs only by case"
            if near
            else "Ask the user which column is the target"
        )
        return SupervisorReview(
            gate="pre_execution",
            decision=Decision.REVISE,
            evidence=[
                f"Target column '{target}' is not in {path.name}",
                f"Available columns: {', '.join(header[:12])}"
                + (" ..." if len(header) > 12 else ""),
            ],
            recommendations=recommendations,
        )

    missing = [c for c in plan.framing.excluded_columns if c not in columns]
    if missing:
        evidence.append(f"Excluded columns not present: {', '.join(missing)}")
        recommendations.append("Drop them from excluded_columns or fix the names")

    if target in plan.framing.excluded_columns:
        evidence.append(f"Target '{target}' is also listed as excluded")
        recommendations.append("Remove the target from excluded_columns")

    if evidence:
        return SupervisorReview(
            gate="pre_execution",
            decision=Decision.REVISE,
            evidence=evidence,
            recommendations=recommendations,
        )

    return SupervisorReview(
        gate="pre_execution",
        decision=Decision.ACCEPT,
        evidence=[
            f"{path.name} readable, {len(header)} columns",
            f"Target '{target}' present",
        ],
    )


# TODO(area-a): review_outcome lands in Sprint 2, review_final in Sprint 3.
