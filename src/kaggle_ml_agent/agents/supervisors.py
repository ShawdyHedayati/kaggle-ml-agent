"""The four supervisor gates.

Owner: Area A (Bellarose).
Requirements: FR-6.1, FR-008, FR-014, FR-016.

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
from collections.abc import Mapping, Sequence, Sized
from pathlib import Path

from pydantic import BaseModel, Field

from .llm_models import NEEDS_SCALING, ExecutionPlan
from .models import Decision, RunConfig, SupervisorReview, TaskType

# Kept importable from here since the plan gate uses it.
from .plan_generator import IMBALANCE_THRESHOLD as IMBALANCE_THRESHOLD
from .plan_generator import ProfileInput, is_imbalanced

GATES: tuple[str, ...] = ("plan", "pre_execution", "outcome", "final_answer")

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


def _grades_on_rare_class(scorer: str) -> bool:
    return scorer.startswith(("f1", "roc_auc"))


# Area C's short names for sklearn scorers, so plan scoring lines up with evaluate.
_SCORE_NAMES = {"neg_mean_absolute_error": "mae", "neg_root_mean_squared_error": "rmse"}

# Classification metrics Area C's evaluate reports. All higher is better.
COMPARABLE_METRICS = frozenset(
    {"accuracy", "balanced_accuracy", "precision_macro", "recall_macro", "f1_macro", "roc_auc"}
)


def _metric_name(scorer: str) -> str:
    return _SCORE_NAMES.get(scorer, scorer.removeprefix("neg_"))


def _metrics_fit_task(plan: ExecutionPlan, imbalanced: bool = False) -> str | None:
    """Return what's wrong with cv.scoring, or None if it fits the task.

    FR-5.1 names MAE, RMSE and R2 for regression and accuracy and F1 for
    classification. I'm reading that as an error metric plus R2, or accuracy
    plus some F1. On imbalanced data the first metric has to be F1 or ROC-AUC.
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
    first = plan.cv.scoring[0]
    if _metric_name(first) not in COMPARABLE_METRICS:
        return f"cv.scoring picks the winner on {first}, which evaluate doesn't report"
    if imbalanced and not _grades_on_rare_class(first):
        return f"Classes are imbalanced but cv.scoring picks the winner on {first}"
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
    imbalanced = is_imbalanced(profile)
    fraction = profile.minority_class_fraction
    if imbalanced and fraction is not None:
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
    scaling_needed = any(c.estimator in NEEDS_SCALING for c in plan.candidates)
    if scaling_needed and not plan.preprocessing.apply_scaling:
        evidence.append("Plan includes a coefficient-based estimator but apply_scaling is False")
        recommendations.append("Scale the numeric features or drop that estimator")

    # NFR-4. If the plan has its own seed, two identical runs won't match.
    if plan.split.random_state != config.seed:
        evidence.append(
            f"Plan seed is {plan.split.random_state} but the run is configured with {config.seed}"
        )
        recommendations.append(f"Set split.random_state={config.seed}")

    problem = _metrics_fit_task(plan, imbalanced)
    if problem:
        evidence.append(problem)
        if imbalanced and "imbalanced" in problem:
            recommendations.append("Put f1_macro or roc_auc first in cv.scoring")
        elif "doesn't report" in problem:
            recommendations.append(
                f"Put one of {', '.join(sorted(COMPARABLE_METRICS))} first in cv.scoring"
            )
        else:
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


class MetricInput(BaseModel):
    """One test-set metric. `value` is None only when there's a reason (FR-014)."""

    name: str
    value: float | None
    unavailable_reason: str | None = None


class CVScoreInput(BaseModel):
    """One metric across CV folds."""

    mean: float
    std: float
    folds: list[float] = Field(default_factory=list)


class EvaluationInput(BaseModel):
    """What the outcome gate reads for one fitted model.

    Same fields as Area C's `EvaluationReport`, so
    `EvaluationInput.model_validate(report.model_dump())` works as is.
    """

    estimator: str
    task_type: TaskType
    n_test: int
    metrics: list[MetricInput]
    cv_scores: dict[str, CVScoreInput] = Field(default_factory=dict)

    def value(self: EvaluationInput, name: str) -> float | None:
        """Return a metric's value by name.

        Args:
            name: Metric name, for example `r2` or `balanced_accuracy`.

        Returns:
            The value, or None if the metric is missing or unavailable.
        """
        return next((m.value for m in self.metrics if m.name == name), None)


# Test metrics FR-5.1 asks for.
REQUIRED_METRICS: dict[TaskType, tuple[str, ...]] = {
    TaskType.REGRESSION: ("mae", "rmse", "r2"),
    TaskType.CLASSIFICATION: ("accuracy", "f1_macro"),
}

# Max CV std before a model counts as unstable. Tommy's example was 0.90 vs 0.60.
FOLD_STD_LIMIT = 0.10


def _compare_metric(plan: ExecutionPlan) -> str:
    """R2 on regression, otherwise whatever the plan picks the winner on."""
    if plan.framing.task_type is TaskType.REGRESSION:
        return "r2"
    return _metric_name(plan.cv.scoring[0])


def _metric_problems(report: EvaluationInput) -> list[str]:
    """Return what's missing or silently blank in one report's metrics."""
    problems: list[str] = []
    names = {m.name for m in report.metrics}
    for name in REQUIRED_METRICS[report.task_type]:
        if name not in names:
            problems.append(f"{report.estimator} has no {name} on the test set")
    # FR-014. Blank is fine if it says why.
    for m in report.metrics:
        if m.value is None and not m.unavailable_reason:
            problems.append(f"{report.estimator} {m.name} is blank with no reason")
    return problems


def _best(
    candidates: Sequence[EvaluationInput], metric: str
) -> tuple[EvaluationInput, float] | None:
    """Pick the candidate with the highest compare metric, skipping blanks."""
    scored = [(c, v) for c in candidates if (v := c.value(metric)) is not None]
    if not scored:
        return None
    return max(scored, key=lambda pair: pair[1])


def review_outcome(
    candidates: Sequence[EvaluationInput],
    baseline: EvaluationInput,
    plan: ExecutionPlan,
    config: RunConfig,
    iteration: int = 0,
    errors: Sequence[str] = (),
) -> SupervisorReview:
    """FR-6.1 gate 3. Runs after evaluate, before anything is reported.

    `errors` is any step error the graph caught. Problems give REVISE until
    config.max_iterations is used up, then REJECT, same as the plan gate.
    """
    evidence: list[str] = []
    recommendations: list[str] = []
    task = plan.framing.task_type

    for error in errors:
        evidence.append(f"Step error: {error}")
        recommendations.append("Retry the failed step")

    # Metrics from the wrong task aren't comparable.
    for report in (baseline, *candidates):
        if report.task_type is not task:
            evidence.append(
                f"{report.estimator} was evaluated as {report.task_type.value} "
                f"but the plan is {task.value}"
            )
            recommendations.append("Re-run evaluate with the planned task type")

    if baseline.estimator != plan.baseline:
        evidence.append(f"Baseline is {baseline.estimator} but the plan says {plan.baseline}")
        recommendations.append(f"Evaluate {plan.baseline} as the baseline")

    # Only planned models count.
    planned = {c.estimator for c in plan.candidates}
    evaluated = {c.estimator for c in candidates}
    for missing in sorted(planned - evaluated):
        evidence.append(f"{missing} was planned but has no evaluation")
        recommendations.append(f"Fit and evaluate {missing}")
    for extra in sorted(evaluated - planned):
        evidence.append(f"{extra} was evaluated but isn't in the plan")
        recommendations.append(f"Drop {extra} or revise the plan to include it")

    for report in (baseline, *candidates):
        for problem in _metric_problems(report):
            evidence.append(problem)
            recommendations.append(f"Re-run evaluate for {report.estimator}")

    metric = _compare_metric(plan)
    best = _best(candidates, metric)
    base_score = baseline.value(metric)

    # Only compare on metrics where higher is better and evaluate reports them.
    # The plan gate already checks this, but a plan can reach here without it.
    if task is TaskType.CLASSIFICATION and metric not in COMPARABLE_METRICS:
        best = None
        evidence.append(f"Can't compare on {metric}, evaluate doesn't report it")
        recommendations.append("Revise the plan so cv.scoring starts with a reported metric")
    elif best is None:
        evidence.append(f"No candidate has a {metric} to compare")
        recommendations.append("Re-run evaluate on the candidates")
    else:
        model, score = best
        if base_score is None:
            evidence.append(f"Baseline {baseline.estimator} has no {metric} to compare")
            recommendations.append("Re-run evaluate on the baseline")
        elif score <= base_score:
            evidence.append(
                f"Best candidate {model.estimator} {metric} {score:.3f} doesn't beat "
                f"{baseline.estimator} at {base_score:.3f}"
            )
            recommendations.append("Revise the candidates or preprocessing")
        # FR-6.1. Below 0 is worse than predicting the mean.
        if task is TaskType.REGRESSION and score < 0:
            evidence.append(f"Best candidate {model.estimator} has test r2 {score:.3f}, below 0")
            recommendations.append("Revise the candidates or preprocessing")
        # Big swings between folds means it isn't generalizing. Skipped if not scored.
        cv = model.cv_scores.get(metric)
        if cv is not None and cv.std > FOLD_STD_LIMIT:
            folds = ", ".join(f"{f:.2f}" for f in cv.folds)
            evidence.append(
                f"Best candidate {model.estimator} {metric} swings across folds "
                f"(std {cv.std:.2f}, folds {folds})"
            )
            recommendations.append("Try heavier regularization or a simpler model")

    if not evidence and best is not None and base_score is not None:
        model, score = best
        return SupervisorReview(
            gate="outcome",
            decision=Decision.ACCEPT,
            evidence=[
                f"{len(candidates)} candidates evaluated on {model.n_test} test rows",
                f"Best is {model.estimator} at {metric} {score:.3f}, "
                f"baseline {baseline.estimator} at {base_score:.3f}",
            ],
        )

    if iteration >= config.max_iterations:
        evidence.append(f"Revision budget spent ({iteration} of {config.max_iterations})")
        return SupervisorReview(
            gate="outcome",
            decision=Decision.REJECT,
            evidence=evidence,
            recommendations=recommendations,
        )

    return SupervisorReview(
        gate="outcome",
        decision=Decision.REVISE,
        evidence=evidence,
        recommendations=recommendations,
    )


# TODO(area-a): review_final lands in Sprint 3.
