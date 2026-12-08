"""The four supervisor gates.

Owner: Area A (Bellarose).
Requirements: FR-6.1, FR-008, FR-014, FR-016.

Gates (each returns models.SupervisorReview):
    1. plan: validates plan structure.
    2. pre_execution: file path and target column exist (deterministic, no LLM).
    3. outcome: checks final metrics and returns a terminal accept/reject.
    4. final_answer: validates the final report before display.

Deterministic checks run first. The LLM may add critique but cannot override a
failed deterministic check (NFR-003).
"""

from __future__ import annotations

import csv
from collections.abc import Sequence
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field
from sklearn.metrics import get_scorer

from kaggle_ml_agent.ml_tools.modeling import (
    MAX_RUN_PARAM_COMBINATIONS,
    validate_param_grid,
)

from .llm_models import NEEDS_SCALING, ExecutionPlan
from .models import Decision, RunConfig, SupervisorReview, TaskType

# Kept importable from here since the plan gate uses it.
from .plan_generator import IMBALANCE_THRESHOLD as IMBALANCE_THRESHOLD
from .plan_generator import ProfileInput, is_imbalanced, supported_candidates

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
        if plan.cv.scoring[0] not in {
            "neg_mean_absolute_error",
            "neg_root_mean_squared_error",
            "r2",
        }:
            return f"Regression plan picks the winner on unsupported metric {plan.cv.scoring[0]}"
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

    # The plan has to describe the problem the profile found. A planner that changed
    # the target or task type would get a different problem graded.
    if plan.framing.task_type is not profile.task_type:
        evidence.append(
            f"Plan task is {plan.framing.task_type.value}, profile task is "
            f"{profile.task_type.value}"
        )
        recommendations.append(f"Set framing.task_type={profile.task_type.value}")
    if plan.framing.target_column != profile.target_column:
        evidence.append(
            f"Plan target is {plan.framing.target_column!r}, but the requested target is "
            f"{profile.target_column!r}"
        )
        recommendations.append(f"Set framing.target_column={profile.target_column!r}")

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

    # #41. The Literal allows LightGBM but Area C can't fit it yet, so it would pass
    # here and fail in search_and_fit. Send it back with the list instead.
    supported = supported_candidates(task)
    for candidate in plan.candidates:
        if candidate.estimator not in supported and candidate.estimator not in wrong:
            evidence.append(f"Area C can't fit {candidate.estimator} yet")
            recommendations.append(f"Pick from {', '.join(supported)}")
    # ADR 0007 from here on: the plan must match what the executor can actually run, so
    # nothing unsupported is discovered after models have started fitting.
    names = [candidate.estimator for candidate in plan.candidates]
    duplicates = sorted({name for name in names if names.count(name) > 1})
    if duplicates:
        evidence.append(f"Candidate estimators are duplicated: {duplicates}")
        recommendations.append("Keep each candidate estimator once")

    if plan.cv.strategy == "GroupKFold":
        evidence.append("GroupKFold is unsupported because the plan provides no group column")
        recommendations.append("Use KFold or StratifiedKFold until a group feature is configured")
    if plan.cv.search_method != "GridSearchCV":
        evidence.append(
            f"cv.search_method {plan.cv.search_method} is not supported by the executor"
        )
        recommendations.append("Set cv.search_method=GridSearchCV")
    if len(plan.cv.scoring) != len(set(plan.cv.scoring)):
        evidence.append("cv.scoring contains duplicate metrics")
        recommendations.append("List each scoring metric once")
    # get_scorer raises on names sklearn doesn't know. One bad name is enough to send
    # the plan back, so stop at the first.
    for scorer in plan.cv.scoring:
        try:
            get_scorer(scorer)
        except ValueError:
            evidence.append(f"cv.scoring contains unsupported sklearn scorer {scorer!r}")
            recommendations.append("Use the scoring metrics prescribed by deterministic policy")
            break
    if plan.cv.max_param_combinations < 1:
        evidence.append("cv.max_param_combinations must be at least 1")
        recommendations.append("Set a positive per-candidate combination cap")
    if plan.cv.strategy == "StratifiedKFold" and task is TaskType.REGRESSION:
        evidence.append("StratifiedKFold only applies to classification")
        recommendations.append("Use KFold")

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
    feature_names = set(profile.numeric_columns) | set(profile.categorical_columns)
    excluded = plan.framing.excluded_columns
    retained_features = feature_names - set(excluded)
    if not retained_features:
        evidence.append("Feature exclusions remove every usable profile feature")
        recommendations.append("Keep at least one usable feature")
    total_combinations = 1  # The dummy baseline is an actual CV search and refit.
    for candidate in plan.candidates:
        try:
            size = validate_param_grid(candidate.estimator, task, candidate.param_grid)
        except ValueError as exc:
            evidence.append(f"{candidate.estimator} parameters are invalid: {exc}")
            recommendations.append(f"Correct the {candidate.estimator} param_grid")
            continue
        max_features = candidate.param_grid.get(
            "max_features", candidate.param_grid.get("model__max_features", [])
        )
        if any(type(value) is int and value > len(retained_features) for value in max_features):
            evidence.append(
                f"{candidate.estimator}.max_features exceeds the "
                f"{len(retained_features)} retained features"
            )
            recommendations.append(
                "Set max_features no higher than the plan's retained feature count"
            )
        total_combinations += size
        if size > plan.cv.max_param_combinations:
            evidence.append(
                f"{candidate.estimator} grid is {size} combinations, over the "
                f"cap of {plan.cv.max_param_combinations}"
            )
            recommendations.append(f"Trim the {candidate.estimator} param_grid")
    if total_combinations > MAX_RUN_PARAM_COMBINATIONS:
        evidence.append(
            f"Plan requires {total_combinations} total parameter combinations including "
            f"the baseline; the run-wide budget is {MAX_RUN_PARAM_COMBINATIONS}"
        )
        recommendations.append(
            "Reduce candidate grids so the baseline and candidates fit the run budget"
        )

    if len(excluded) != len(set(excluded)):
        evidence.append("framing.excluded_columns contains duplicates")
        recommendations.append("List each feature exclusion once")
    invalid_exclusions = sorted(set(excluded) - feature_names)
    if invalid_exclusions:
        evidence.append(f"Feature exclusions are not profile features: {invalid_exclusions}")
        recommendations.append("Remove unknown exclusions and exclude only profiled features")
    if plan.framing.target_column in excluded:
        evidence.append("The target column cannot be listed as an excluded feature")
        recommendations.append("Remove the target from framing.excluded_columns")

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
    # ADR 0006: the holdout is fixed before planning (80/20, seeded, stratified for
    # classification). A plan asking for a different split is sent back rather than
    # silently ignored.
    if plan.split.test_size != 0.2:
        evidence.append(
            f"Plan test_size is {plan.split.test_size}, but this workflow fixes it at 0.2"
        )
        recommendations.append("Set split.test_size=0.2")
    expected_stratify = task is TaskType.CLASSIFICATION
    if plan.split.stratify != expected_stratify:
        evidence.append(
            f"Plan stratify={plan.split.stratify} disagrees with the fixed "
            f"{task.value} split policy"
        )
        recommendations.append(f"Set split.stratify={expected_stratify}")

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

    # max_iterations counts plan attempts, the same as the graph (state-machine.md).
    if iteration + 1 >= config.max_iterations:
        evidence.append(f"Revision budget spent (plan {iteration + 1} of {config.max_iterations})")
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


class DevelopmentReviewInput(BaseModel):
    """Selection evidence available before final evaluation.

    This boundary deliberately has no test metrics, labels, or predictions. Winner
    selection consumes this model rather than `EvaluationInput`.
    """

    model_config = ConfigDict(extra="forbid")

    estimator: str
    cv_scores: dict[str, CVScoreInput] = Field(default_factory=dict)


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
    candidates: Sequence[DevelopmentReviewInput], metric: str
) -> tuple[DevelopmentReviewInput, float] | None:
    """Pick the highest development CV mean; plan order breaks exact ties."""
    scored = [
        (candidate, score.mean)
        for candidate in candidates
        if (score := candidate.cv_scores.get(metric)) is not None
    ]
    if not scored:
        return None
    return max(scored, key=lambda pair: pair[1])


def _development_best(
    candidates: Sequence[EvaluationInput], metric: str
) -> tuple[DevelopmentReviewInput, float] | None:
    """Build CV-only review values before ranking evaluated candidate records."""
    inputs = [
        DevelopmentReviewInput(estimator=c.estimator, cv_scores=c.cv_scores) for c in candidates
    ]
    return _best(inputs, metric)


def review_outcome(
    candidates: Sequence[EvaluationInput],
    baseline: EvaluationInput,
    plan: ExecutionPlan,
    config: RunConfig,
    iteration: int = 0,
    errors: Sequence[str] = (),
) -> SupervisorReview:
    """FR-6.1 gate 3. Runs after evaluate, before anything is reported.

    `errors` is any step error the harness caught. Any finding returns REJECT because
    final evaluation is terminal and must never route back to planning.
    """
    evidence: list[str] = []
    recommendations: list[str] = []
    task = plan.framing.task_type

    for error in errors:
        evidence.append(f"Step error: {error}")
        recommendations.append("Fix the failed step before starting a new run")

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
    best = _development_best(candidates, metric)
    base_cv = baseline.cv_scores.get(metric)
    base_score = base_cv.mean if base_cv is not None else baseline.value(metric)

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
        selected, _development_score = best
        model = next(
            candidate for candidate in candidates if candidate.estimator == selected.estimator
        )
        score = model.value(metric)
        base_score = baseline.value(metric)
        if score is None:
            evidence.append(f"Best candidate {model.estimator} has no final {metric} score")
            recommendations.append("Inspect the final evaluation metrics")
            score = float("nan")
        if base_score is None:
            evidence.append(f"Baseline {baseline.estimator} has no {metric} to compare")
            recommendations.append("Re-run evaluate on the baseline")
        elif score <= base_score:
            evidence.append(
                f"Best candidate {model.estimator} {metric} {score:.3f} doesn't beat "
                f"{baseline.estimator} at {base_score:.3f}"
            )
            recommendations.append(
                "Review the candidate and preprocessing choices before a new run"
            )
        # FR-6.1. A final regression R2 below 0 is a terminal failure. It does not
        # feed back to the planner because ReviewResult has no replan edge.
        if task is TaskType.REGRESSION and score < 0:
            evidence.append(f"Best candidate {model.estimator} has test r2 {score:.3f}, below 0")
            recommendations.append(
                "Review the candidate and preprocessing choices before a new run"
            )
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
        selected, _development_score = best
        model = next(
            candidate for candidate in candidates if candidate.estimator == selected.estimator
        )
        score = model.value(metric)
        if score is None:
            raise RuntimeError("The outcome gate accepted without a final candidate score")
        return SupervisorReview(
            gate="outcome",
            decision=Decision.ACCEPT,
            evidence=[
                f"{len(candidates)} candidates evaluated on {model.n_test} test rows",
                f"Best is {model.estimator} at {metric} {score:.3f}, "
                f"baseline {baseline.estimator} at {base_score:.3f}",
            ],
        )

    return SupervisorReview(
        gate="outcome",
        decision=Decision.REJECT,
        evidence=evidence,
        recommendations=recommendations,
    )


class FinalSummary(BaseModel):
    """What the run tells the user at the end. The final answer gate checks it.

    The fields are the claims, so the gate can check each one against the
    results. `text` is the plain-language version for the report.
    """

    task_type: TaskType
    best_model: str
    headline_metric: str
    best_score: float
    baseline: str
    baseline_score: float
    caveats: list[str] = Field(default_factory=list)
    text: str


# Scores in the summary can be rounded, but not by more than this.
SCORE_TOLERANCE = 0.005


def offline_summary(
    candidates: Sequence[EvaluationInput],
    baseline: EvaluationInput,
    plan: ExecutionPlan,
    warnings: Sequence[str] = (),
) -> FinalSummary:
    """Write the final summary from fixed rules. Same results, same summary.

    Call it after the outcome gate accepts, so there's a winner to report.

    Args:
        candidates: The evaluated candidates.
        baseline: The evaluated baseline.
        plan: The accepted plan.
        warnings: Anything the user should know, carried over as caveats.

    Returns:
        The summary.

    Raises:
        ValueError: If no candidate or the baseline has a score to compare on.
    """
    metric = _compare_metric(plan)
    best = _development_best(candidates, metric)
    base_score = baseline.value(metric)
    if best is None or base_score is None:
        raise ValueError(f"Nothing to summarize: no {metric} to compare on")
    selected, _development_score = best
    model = next(candidate for candidate in candidates if candidate.estimator == selected.estimator)
    score = model.value(metric)
    if score is None:
        raise ValueError(f"Nothing to summarize: selected model has no final {metric} score")

    target = plan.framing.target_column
    if plan.framing.task_type is TaskType.REGRESSION:
        guess = "always guesses the average"
    else:
        guess = "always guesses the most common class"
    text = (
        # Only the CV winner reaches the test set (ADR 0006), so don't count candidates here.
        f"Cross-validation picked {model.estimator} to predict {target}. It scored "
        f"{metric} {score:.2f} on rows it never saw in training. "
        f"A baseline that {guess} got {base_score:.2f}."
    )
    # The accuracy trap: say why the run wasn't graded on accuracy.
    if metric.startswith("f1"):
        text += " We graded on F1 because it can't be gamed by always guessing the common class."
    return FinalSummary(
        task_type=plan.framing.task_type,
        best_model=model.estimator,
        headline_metric=metric,
        best_score=score,
        baseline=baseline.estimator,
        baseline_score=base_score,
        caveats=list(warnings),
        text=text,
    )


def review_final_answer(
    summary: FinalSummary,
    candidates: Sequence[EvaluationInput],
    baseline: EvaluationInput,
    plan: ExecutionPlan,
    outcome: SupervisorReview,
    config: RunConfig,
    iteration: int = 0,
) -> SupervisorReview:
    """FR-6.1 gate 4. Runs in persist, before the summary is shown.

    Checks every claim in the summary against the results, so the report can't
    say something the numbers don't (FR-016). Problems give REVISE until
    config.max_iterations is used up, then REJECT, same as the other gates.
    """
    # FR-016. A run the outcome gate didn't accept has no result to present, and
    # rewriting the summary won't change that.
    if outcome.decision is not Decision.ACCEPT:
        return SupervisorReview(
            gate="final_answer",
            decision=Decision.REJECT,
            evidence=[f"Outcome gate didn't accept this run ({outcome.decision.value})"],
            recommendations=["Report the run as rejected with the outcome gate's evidence"],
        )

    evidence: list[str] = []
    recommendations: list[str] = []
    metric = _compare_metric(plan)

    if summary.task_type is not plan.framing.task_type:
        evidence.append(
            f"Summary says {summary.task_type.value} but the plan is {plan.framing.task_type.value}"
        )
        recommendations.append("Rewrite the summary for the planned task")

    if summary.headline_metric != metric:
        if summary.headline_metric == "accuracy":
            # Tommy's accuracy trap, in the report this time.
            evidence.append(
                f"Summary leads with accuracy but the run was graded on {metric}. "
                "Always guessing the common class can score high accuracy"
            )
        else:
            evidence.append(
                f"Summary leads with {summary.headline_metric}, run was graded on {metric}"
            )
        recommendations.append(f"Lead with {metric}")

    best = _development_best(candidates, metric)
    if best is not None and summary.best_model != best[0].estimator:
        evidence.append(
            f"Summary calls {summary.best_model} the best, but {best[0].estimator} "
            f"has the highest {metric}"
        )
        recommendations.append(f"Report {best[0].estimator} as the best model")

    named = next((c for c in candidates if c.estimator == summary.best_model), None)
    if named is None:
        evidence.append(f"Summary names {summary.best_model}, which wasn't evaluated")
        recommendations.append("Only report models that were evaluated")
    else:
        actual = named.value(summary.headline_metric)
        if actual is None or abs(actual - summary.best_score) > SCORE_TOLERANCE:
            evidence.append(
                f"Summary gives {summary.best_model} {summary.headline_metric} "
                f"{summary.best_score:.3f}, results say {_fmt(actual)}"
            )
            recommendations.append("Quote the score from the results")

    if summary.baseline != plan.baseline or summary.baseline != baseline.estimator:
        evidence.append(f"Summary's baseline is {summary.baseline}, plan's is {plan.baseline}")
        recommendations.append(f"Compare against {plan.baseline}")
    else:
        actual = baseline.value(summary.headline_metric)
        if actual is None or abs(actual - summary.baseline_score) > SCORE_TOLERANCE:
            evidence.append(
                f"Summary gives the baseline {summary.baseline_score:.3f}, "
                f"results say {_fmt(actual)}"
            )
            recommendations.append("Quote the baseline score from the results")

    if summary.best_model not in summary.text:
        evidence.append("Summary text doesn't name the best model")
        recommendations.append(f"Name {summary.best_model} in the text")

    if not evidence:
        return SupervisorReview(
            gate="final_answer",
            decision=Decision.ACCEPT,
            evidence=[
                f"{summary.best_model} at {metric} {summary.best_score:.3f} against "
                f"{summary.baseline} at {summary.baseline_score:.3f} matches the results"
            ],
        )

    # max_iterations counts plan attempts, the same as the graph (state-machine.md).
    if iteration + 1 >= config.max_iterations:
        evidence.append(f"Revision budget spent (plan {iteration + 1} of {config.max_iterations})")
        return SupervisorReview(
            gate="final_answer",
            decision=Decision.REJECT,
            evidence=evidence,
            recommendations=recommendations,
        )

    return SupervisorReview(
        gate="final_answer",
        decision=Decision.REVISE,
        evidence=evidence,
        recommendations=recommendations,
    )


def _fmt(value: float | None) -> str:
    return "nothing" if value is None else f"{value:.3f}"
