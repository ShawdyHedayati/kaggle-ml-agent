"""Task framing: regression or classification, from deterministic evidence.

Owner: Area C (Kyle).
Requirements: FR-003 (invalid target stops the run), FR-005 (task framing).

`infer_task` never guesses. Clear cases get a framing; ambiguous ones get a framing
with `needs_confirmation=True` so the graph can ask the user (FR-6.2); unsupported
targets raise with a message the user can act on.
"""

from __future__ import annotations

from kaggle_ml_agent.agents.models import TaskType

from .registry import register_tool
from .schemas import DatasetProfile, TargetProfile, TaskInference

# Most distinct values a target can have and still be treated as classes.
MAX_CLASSES = 20
# An integer target with this many values or fewer could be classes or a count.
AMBIGUOUS_MAX_CLASSES = 10


def _check_target(profile: DatasetProfile) -> TargetProfile:
    target = profile.target
    if target is None:
        raise ValueError("No target selected. Pass target= to profile_dataset, or use --target.")
    if target.n_unique == 0:
        raise ValueError(f"Target '{target.name}' has no values.")
    if target.n_unique == 1:
        raise ValueError(f"Target '{target.name}' has a single value; there is nothing to predict.")
    if target.is_numeric_like_text:
        raise ValueError(
            f"Target '{target.name}' holds numbers stored as text. "
            "Run coerce_numeric_columns on it, then profile again."
        )
    return target


def _framing_from_evidence(target: TargetProfile, max_classes: int) -> tuple[TaskType, bool, str]:
    if target.kind == "categorical":
        if target.n_unique > max_classes:
            raise ValueError(
                f"Target '{target.name}' is text with {target.n_unique} distinct values. "
                f"Classification supports at most {max_classes} classes; free text and "
                "identifiers are not supported targets."
            )
        return TaskType.CLASSIFICATION, False, f"text target with {target.n_unique} classes"
    if target.kind != "numeric":
        raise ValueError(
            f"Target '{target.name}' is {target.kind}; only numeric or text targets are supported."
        )
    if target.n_unique == 2:
        return TaskType.CLASSIFICATION, False, "numeric target with exactly two values"
    if target.is_integer_valued and target.n_unique <= AMBIGUOUS_MAX_CLASSES:
        return (
            TaskType.CLASSIFICATION,
            True,
            f"integer target with only {target.n_unique} values: could be classes or a count",
        )
    return TaskType.REGRESSION, False, f"numeric target with {target.n_unique} distinct values"


def _check_override(target: TargetProfile, task: TaskType, max_classes: int) -> None:
    if task is TaskType.REGRESSION and target.kind != "numeric":
        raise ValueError(f"Cannot run regression: target '{target.name}' is not numeric.")
    if task is TaskType.CLASSIFICATION and target.n_unique > max_classes:
        raise ValueError(
            f"Cannot run classification: target '{target.name}' has {target.n_unique} "
            f"distinct values (limit {max_classes})."
        )


@register_tool("infer_task")
def infer_task(
    profile: DatasetProfile, task: TaskType | None = None, max_classes: int = MAX_CLASSES
) -> TaskInference:
    """Frame the run as regression or classification.

    Args:
        profile: Output of `profile_dataset` with a target set.
        task: User override (`--task`). Still checked against the target.
        max_classes: Most distinct values a classification target may have.

    Returns:
        The framing, the evidence behind it, the feature roles and excluded columns.
        `needs_confirmation` is True when the evidence is ambiguous and no override
        was given.

    Raises:
        ValueError: If there is no usable target, the override contradicts the
            target, the target is unsupported, or no feature columns remain.
    """
    target = _check_target(profile)
    evidence = [
        f"target '{target.name}': kind={target.kind}, distinct={target.n_unique}, "
        f"integer_valued={target.is_integer_valued}, missing={target.n_missing}",
    ]
    if task is not None:
        _check_override(target, task, max_classes)
        task_type, needs_confirmation = task, False
        reason = f"user chose {task.value}; target is compatible"
    else:
        task_type, needs_confirmation, reason = _framing_from_evidence(target, max_classes)
    if target.class_fractions and task_type is TaskType.CLASSIFICATION:
        evidence.append(f"class balance: {target.class_fractions}")
    if not profile.numeric_columns and not profile.categorical_columns:
        raise ValueError(
            f"No usable feature columns remain after exclusions: {profile.excluded_columns}"
        )
    return TaskInference(
        task_type=task_type,
        target_column=target.name,
        needs_confirmation=needs_confirmation,
        reason=reason,
        evidence=evidence,
        numeric_columns=list(profile.numeric_columns),
        categorical_columns=list(profile.categorical_columns),
        excluded_columns=dict(profile.excluded_columns),
    )
