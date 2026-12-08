"""LLM planning via pydantic-ai, plus a fixed offline planner.

Owner: Area A (Bellarose).
Requirements: FR-2.1, FR-2.2, FR-006, NFR-003, NFR-008 (offline mode),
NFR-2 (backoff).

The planner returns typed plan objects only. It never fits models or edits data.
`provider="none"` must return a fixed deterministic plan so tests and demos run offline.
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable, Sequence
from pathlib import Path
from typing import TYPE_CHECKING

from pydantic import BaseModel
from pydantic_ai import Agent, NativeOutput
from pydantic_ai.exceptions import ModelAPIError, ModelHTTPError
from pydantic_ai.models import Model

from .llm_models import (
    NEEDS_SCALING,
    Baseline,
    CandidateModel,
    CVPlan,
    CVStrategy,
    ExecutionPlan,
    PreprocessingPlan,
    SplitPolicy,
    TaskFraming,
)
from .models import Decision, RunConfig, SupervisorReview, TaskType

if TYPE_CHECKING:
    # Annotations only, so importing the planner doesn't load all of Area C's tools.
    from kaggle_ml_agent.ml_tools.schemas import DatasetProfile, TaskInference


class ProfileInput(BaseModel):
    """The part of the dataset profile the planner needs.

    Kyle's DatasetProfile uses the same field names. Build it from his
    DatasetProfile and TaskInference with `profile_input_from`.
    """

    target_column: str
    task_type: TaskType
    numeric_columns: list[str]
    categorical_columns: list[str]
    n_rows: int
    minority_class_fraction: float | None = None
    n_classes: int | None = None
    has_missing_values: bool = False


def profile_input_from(profile: DatasetProfile, framing: TaskInference) -> ProfileInput:
    """Build the planner's input from Area C's profile and task framing (ADR 0003).

    Only summary facts carry over. DatasetProfile also holds column values in
    `top_values`, and those stay out of the prompt (NFR-006).

    Args:
        profile: Output of `profile_dataset` with a target set.
        framing: Output of `infer_task` for the same profile.

    Returns:
        The planner input.

    Raises:
        ValueError: If the framing still needs the user to confirm it, or the two
            results name different targets.
    """
    # FR-6.2. An integer target with a few values could be classes or a count.
    # The graph asks the user before planning.
    if framing.needs_confirmation:
        raise ValueError(
            f"Task framing for '{framing.target_column}' needs the user to confirm it "
            f"before planning: {framing.reason}"
        )
    # Catches the graph pairing a framing with the wrong profile.
    if profile.target_column != framing.target_column:
        raise ValueError(
            f"Profile target '{profile.target_column}' doesn't match framing target "
            f"'{framing.target_column}'."
        )
    # Task type and feature columns come from the framing since it has the final
    # say on them. Class balance and row counts are only on the profile.
    return ProfileInput(
        target_column=framing.target_column,
        task_type=framing.task_type,
        numeric_columns=list(framing.numeric_columns),
        categorical_columns=list(framing.categorical_columns),
        n_rows=profile.n_rows,
        minority_class_fraction=profile.minority_class_fraction,
        n_classes=profile.n_classes,
        has_missing_values=profile.has_missing_values,
    )


# Minority share that counts as imbalanced with two classes. Tommy OK'd it on 10/27.
# Scaled for more classes, so 10 classes trips at 4%.
IMBALANCE_THRESHOLD = 0.20


def is_imbalanced(profile: ProfileInput) -> bool:
    """Whether the smallest class is under the imbalance line.

    Args:
        profile: The dataset profile.

    Returns:
        True on a classification task whose minority class is under the line.
        False on regression or when the class balance isn't known.
    """
    fraction = profile.minority_class_fraction
    if profile.task_type is not TaskType.CLASSIFICATION or fraction is None:
        return False
    n_classes = profile.n_classes if profile.n_classes and profile.n_classes > 2 else 2
    return fraction < IMBALANCE_THRESHOLD * 2 / n_classes


def supported_candidates(task: TaskType) -> list[str]:
    """The candidate estimators Area C can fit for a task, sorted (#41).

    Read from Kyle's `ESTIMATORS` allow-list, so the prompt and the plan gate pick
    up a new model on their own once he adds it. Baselines aren't included.

    Args:
        task: Regression or classification.

    Returns:
        Estimator names, for example `["Lasso", "RandomForest", "Ridge"]`.
    """
    # Imported here so loading the planner or the gates doesn't pull in sklearn.
    from kaggle_ml_agent.ml_tools.modeling import ESTIMATORS

    return sorted(name for name, t in ESTIMATORS if t is task and not name.startswith("Dummy"))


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
        param_grid={"n_estimators": [100, 200], "max_depth": [10, 20]},
        interpretability="Medium, feature importances but no coefficients",
        expected_training_cost="Medium",
        assumptions="None about the functional form",
        sensitive_to_scaling=False,
        sensitive_to_outliers=False,
        reason="Handles non-linearity and mixed feature types without much tuning",
    )
    return [linear, forest]


def scoring_for(profile: ProfileInput) -> list[str]:
    """Choose the CV scorers from the task and class balance, in priority order."""
    if profile.task_type is TaskType.REGRESSION:
        return ["neg_mean_absolute_error", "neg_root_mean_squared_error", "r2"]
    return ["f1_macro", "accuracy"] if is_imbalanced(profile) else ["accuracy", "f1_macro"]


def offline_plan(profile: ProfileInput, config: RunConfig) -> ExecutionPlan:
    """Build a plan from fixed rules. Same inputs, same plan."""
    is_classification = profile.task_type is TaskType.CLASSIFICATION
    candidates = _candidates_for(profile.task_type)

    # Scale if any candidate needs it. Doesn't hurt the trees and keeps
    # preprocessing the same for every candidate, so the comparison is fair.
    needs_scaling = any(c.estimator in NEEDS_SCALING for c in candidates)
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
        baseline = "DummyClassifier"
    else:
        strategy = "KFold"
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
            scoring=scoring_for(profile),
            search_method="GridSearchCV",
        ),
    )


PLAN_PROMPT = (Path(__file__).parent / "prompts" / "plan.md").read_text(encoding="utf-8")

# NFR-2. Rate limits and server errors are worth waiting out, a bad request isn't.
RETRY_STATUS = frozenset({408, 429, 500, 502, 503, 504})
MAX_ATTEMPTS = 4
BASE_DELAY_SECONDS = 1.0

# Small models lose track of long prompts, so wide datasets get a short column list.
MAX_COLUMNS_SHOWN = 40


def _is_transient(exc: ModelAPIError) -> bool:
    # A plain ModelAPIError is a connection problem, which is worth retrying too.
    if isinstance(exc, ModelHTTPError):
        return exc.status_code in RETRY_STATUS
    return True


async def with_backoff[T](
    call: Callable[[], Awaitable[T]],
    *,
    max_attempts: int = MAX_ATTEMPTS,
    base_delay: float = BASE_DELAY_SECONDS,
    sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
) -> T:
    """Run a model call, waiting 1s, 2s, 4s... between tries on transient errors.

    Args:
        call: The model call.
        max_attempts: Total tries, including the first.
        base_delay: Wait before the second try, in seconds. Doubles each time.
        sleep: Injected so tests don't wait.

    Returns:
        Whatever the call returns.

    Raises:
        ModelAPIError: Straight away for a non-transient error, or the last
            transient one once the attempts are used up.
    """
    attempt = 1
    while True:
        try:
            return await call()
        except ModelAPIError as exc:
            # Out of tries, or an error that won't fix itself: let the caller see it.
            if attempt >= max_attempts or not _is_transient(exc):
                raise
            # 1s, 2s, 4s... so a rate limit has time to reset.
            await sleep(base_delay * 2 ** (attempt - 1))
            attempt += 1


def _columns(names: list[str]) -> str:
    if not names:
        return "none"
    shown = ", ".join(names[:MAX_COLUMNS_SHOWN])
    extra = len(names) - MAX_COLUMNS_SHOWN
    return f"{shown} and {extra} more" if extra > 0 else shown


def build_plan_prompt(
    profile: ProfileInput,
    config: RunConfig,
    feedback: Sequence[SupervisorReview] = (),
) -> str:
    """Write the dataset facts, and any reviewer feedback, as the planner's prompt.

    Only the profile goes in, never dataset rows.

    Args:
        profile: The dataset profile.
        config: The run config, for the seed.
        feedback: Reviews of earlier plans, oldest first. Accepted ones are
            skipped, since the gates add evidence on ACCEPT too.

    Returns:
        The user prompt.
    """
    lines = [
        f"Task: {profile.task_type.value}",
        f"Target column: {profile.target_column}",
        f"Rows: {profile.n_rows}",
        f"Numeric columns: {_columns(profile.numeric_columns)}",
        f"Categorical columns: {_columns(profile.categorical_columns)}",
        f"Missing values: {'yes' if profile.has_missing_values else 'no'}",
        f"Random seed: {config.seed}",
        f"CV scoring to copy in order: {', '.join(scoring_for(profile))}",
        # #41. Only what Area C can fit, from the same list the plan gate checks.
        f"Models you can use: {', '.join(supported_candidates(profile.task_type))}",
    ]
    # Class balance is what the Sprint 0 spike models got wrong, so spell it out.
    if profile.task_type is TaskType.CLASSIFICATION:
        if profile.n_classes:
            lines.append(f"Classes: {profile.n_classes}")
        if profile.minority_class_fraction is not None:
            lines.append(f"Smallest class: {profile.minority_class_fraction:.0%} of rows")

    # Tommy's point: tell the model what the gate found and let it fix the plan.
    # Every round goes in, not just the last. With only the last one, a model can
    # fix the CV strategy in round 2 and undo the scaling it fixed in round 1.
    rounds = [r for r in feedback if r.decision is not Decision.ACCEPT and r.evidence]
    if rounds:
        lines += [
            "",
            "A reviewer sent back your earlier plans. Fix everything below. "
            "Do not undo a fix from an earlier round.",
        ]
        for n, review in enumerate(rounds, start=1):
            lines += [f"Round {n}, what they found:"]
            lines += [f"- {e}" for e in review.evidence]
            if review.recommendations:
                lines += ["What they suggest:"]
                lines += [f"- {r}" for r in review.recommendations]
    return "\n".join(lines)


async def live_plan(
    profile: ProfileInput,
    config: RunConfig,
    model: Model | str,
    feedback: Sequence[SupervisorReview] = (),
    *,
    run_metadata: dict[str, str | None] | None = None,
    sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
) -> ExecutionPlan:
    """Ask a model for a plan. The plan gate still decides if it's any good.

    NativeOutput because the Sprint 0 spike got 20/20 parseable plans with it and
    3/20 with tool calling on llama3.1:8b. Async because the graph nodes are.

    Args:
        profile: The dataset profile.
        config: The run config.
        model: A pydantic-ai model or model name.
        feedback: The plan gate's reviews of earlier plans, oldest first.
        run_metadata: Optional destination for provider-reported response metadata.
        sleep: Passed to `with_backoff`.

    Returns:
        A schema-valid plan.

    Raises:
        ModelAPIError: If the provider keeps failing (see `with_backoff`).
        UnexpectedModelBehavior: If the model can't produce a valid plan after
            pydantic-ai's own retries.
    """
    # retries=2 is pydantic-ai re-asking when the reply doesn't fit the schema.
    # Provider errors are a different thing and go through with_backoff.
    agent = Agent(
        model,
        output_type=NativeOutput(ExecutionPlan),
        instructions=PLAN_PROMPT,
        retries=2,
    )
    prompt = build_plan_prompt(profile, config, feedback)

    async def ask() -> ExecutionPlan:
        result = await agent.run(prompt)
        if run_metadata is not None:
            run_metadata["resolved_model_version"] = result.response.model_name or "unavailable"
        return result.output

    return await with_backoff(ask, sleep=sleep)


def generate_plan(profile: ProfileInput, config: RunConfig) -> ExecutionPlan:
    """Generate an offline plan for the synchronous harness."""
    if config.provider == "none":
        return offline_plan(profile, config)
    raise NotImplementedError(
        f"Live planning for provider={config.provider!r} is async. "
        "Use agenerate_plan, or provider='none'."
    )


async def agenerate_plan(
    profile: ProfileInput,
    config: RunConfig,
    feedback: Sequence[SupervisorReview] = (),
    model: Model | str | None = None,
    *,
    run_metadata: dict[str, str | None] | None = None,
) -> ExecutionPlan:
    """Generate a plan with an optional model supplied by the caller.

    `provider="none"` always uses the offline planner. Otherwise pass a model;
    the harness supplies one for Gemini.

    Args:
        profile: The dataset profile.
        config: The run config.
        feedback: The plan gate's reviews of earlier plans, oldest first.
        model: A pydantic-ai model or model name for the live planner.
        run_metadata: Optional destination for provider-reported response metadata.

    Returns:
        A schema-valid plan.

    Raises:
        NotImplementedError: For a live provider with no model passed in.
    """
    # Offline wins even if a model is passed, so tests and the demo never need a network.
    if config.provider == "none":
        return offline_plan(profile, config)
    if model is None:
        raise NotImplementedError(
            f"Building a model for provider={config.provider!r} isn't wired up yet. "
            "Pass model= or use provider='none'."
        )
    return await live_plan(profile, config, model, feedback, run_metadata=run_metadata)
