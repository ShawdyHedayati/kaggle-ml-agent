"""Context compaction for small-context LLMs.

Owner: Area D (Spencer).
Requirements: FR-7.2 (compact above ~8,000 tokens), FR-020 (never erase audit evidence),
NFR-005 (auditability).

A run's event log grows with every stage, and small local models have small context
windows. Compaction condenses the log into a `CompactionSummary`: a typed record that
keeps what FR-020 requires (state transitions, review decisions, artifact digests,
warnings, and unresolved questions) and names the range of log lines it covers.

The summary is built by plain Python from the events, never by the LLM, so the same
log always gives the same summary. It is saved in its own file next to the snapshot;
the raw `execution_memory.jsonl` is never edited or deleted.

`past_reviews` is what Area A needs: every review in the run, oldest first, as
`SupervisorReview` objects, ready to pass to the planner as `feedback`.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from typing import TYPE_CHECKING, Any

from pydantic import BaseModel, Field, ValidationError

from kaggle_ml_agent.agents.models import SCHEMA_VERSION, SupervisorReview
from kaggle_ml_agent.memory.repository import StoredEvent

if TYPE_CHECKING:
    from kaggle_ml_agent.memory.jsonl_memory import JsonlRunStore

TOKEN_BUDGET = 8_000
CHARS_PER_TOKEN = 4


class CompactionError(ValueError):
    """The events cannot be compacted: empty, out of order, mixed runs, or a bad review."""


class CompactionSummary(BaseModel):
    """A condensed, typed record of a run's log, linked to the lines it replaces.

    Attributes:
        schema_version: Version of this record's shape.
        run_id: The run it summarizes.
        first_seq: Sequence number of the first event it covers.
        last_seq: Sequence number of the last event it covers.
        event_count: How many events it covers.
        stages: Every stage entered, in order, from `transition` events.
        reviews: Every review decision, oldest first, from `review` events.
        artifact_digests: File name to SHA-256, from `artifact` events that carry
            both. Includes the run manifest (`manifest.json`).
        warnings: Every `warning` event, oldest first, as
            `{"seq": ..., "stage": ..., "payload": {...}}`.
        unresolved_questions: Questions the run stopped on (`needs_input` warnings)
            with no stage entered after them.
    """

    schema_version: str = SCHEMA_VERSION
    run_id: str
    first_seq: int = Field(ge=0)
    last_seq: int = Field(ge=0)
    event_count: int = Field(ge=1)
    stages: list[str] = Field(default_factory=list)
    reviews: list[SupervisorReview] = Field(default_factory=list)
    artifact_digests: dict[str, str] = Field(default_factory=dict)
    warnings: list[dict[str, Any]] = Field(default_factory=list)
    unresolved_questions: list[str] = Field(default_factory=list)


def estimate_tokens(text: str) -> int:
    """Estimate how many tokens `text` takes, at about four characters per token.

    A rough count that needs no tokenizer and works offline. It is meant for
    comparing against `TOKEN_BUDGET`, not for billing.

    Args:
        text: The text to measure.

    Returns:
        The estimated token count, rounded up.
    """
    return math.ceil(len(text) / CHARS_PER_TOKEN)


def log_tokens(events: Iterable[StoredEvent]) -> int:
    """Estimate the tokens a run's events take as JSON.

    Args:
        events: Events from `RunStore.read`.

    Returns:
        The estimated token count of all the events together.
    """
    return sum(estimate_tokens(stored.event.model_dump_json()) for stored in events)


def over_budget(events: Iterable[StoredEvent], budget: int = TOKEN_BUDGET) -> bool:
    """Return whether the events are over the token budget, so should be compacted.

    Args:
        events: Events from `RunStore.read`.
        budget: Token limit. Defaults to `TOKEN_BUDGET` (FR-7.2).

    Returns:
        True if `log_tokens(events)` is above `budget`.
    """
    return log_tokens(events) > budget


def past_reviews(events: Iterable[StoredEvent]) -> list[SupervisorReview]:
    """Return every review in the events, oldest first.

    Accepted reviews are included; the planner skips those itself.

    Args:
        events: Events from `RunStore.read`.

    Returns:
        One `SupervisorReview` per `review` event, in log order.

    Raises:
        CompactionError: If a `review` event's payload is not a valid review.
    """
    return [_review(stored) for stored in events if stored.event.kind == "review"]


def compact(
    events: Iterable[StoredEvent], previous: CompactionSummary | None = None
) -> CompactionSummary:
    """Build a summary from `events`, continuing `previous` if given.

    Pass the events that came after the previous summary, for example
    `store.read(run_id, after_seq=previous.last_seq)`. The result covers everything
    `previous` covered plus the new events.

    Args:
        events: Events from `RunStore.read`, in log order.
        previous: The run's last summary, if it has one.

    Returns:
        A new summary. `previous` is not changed.

    Raises:
        CompactionError: If there are no events and no previous summary, if events
            belong to another run, if a `seq` does not come after the one before it,
            or if a review payload is invalid.
    """
    # Work on a copy, so the caller's saved summary is untouched if a later event fails.
    summary = None if previous is None else previous.model_copy(deep=True)
    last_seq = -1 if previous is None else previous.last_seq

    for stored in events:
        event = stored.event
        # seq must strictly increase. Anything else means the events are out of order or
        # overlap the previous summary.
        if stored.seq <= last_seq:
            raise CompactionError(
                f"Event seq {stored.seq} does not come after {last_seq}; "
                "pass events in log order, after the previous summary."
            )
        last_seq = stored.seq
        if summary is None:
            summary = CompactionSummary(
                run_id=event.run_id, first_seq=stored.seq, last_seq=stored.seq, event_count=1
            )
        else:
            if event.run_id != summary.run_id:
                raise CompactionError(
                    f"Event seq {stored.seq} is from run {event.run_id!r}, not {summary.run_id!r}."
                )
            summary.last_seq = stored.seq
            summary.event_count += 1
        _add(summary, stored)

    if summary is None:
        raise CompactionError("No events to compact.")
    return summary


def compact_run(store: JsonlRunStore, run_id: str) -> CompactionSummary:
    """Compact a run's new events into its saved summary and save the result.

    Reads only the events after the saved summary's `last_seq`. If there are none,
    the saved summary is returned unchanged and nothing is written.

    Args:
        store: The store holding the run.
        run_id: Id of the run.

    Returns:
        The run's up-to-date summary.

    Raises:
        FileNotFoundError: If the run does not exist.
        CompactionError: If the run has no events yet, or a review payload is invalid.
    """
    # Incremental: only events after the last summary are read. The log itself is never
    # re-read from the start or edited.
    previous = store.load_compaction(run_id)
    after = -1 if previous is None else previous.last_seq
    new_events = list(store.read(run_id, after_seq=after))
    if previous is not None and not new_events:
        return previous
    summary = compact(new_events, previous)
    store.save_compaction(summary)
    return summary


def _add(summary: CompactionSummary, stored: StoredEvent) -> None:
    """Fold one event into the summary."""
    event = stored.event
    payload = event.payload
    if event.kind == "transition":
        to = payload.get("to")
        if isinstance(to, str):
            summary.stages.append(to)
        # Entering a stage means the run moved on, so earlier questions were answered.
        summary.unresolved_questions.clear()
    elif event.kind == "review":
        summary.reviews.append(_review(stored))
    elif event.kind == "artifact":
        name, digest = payload.get("file"), payload.get("sha256")
        if isinstance(name, str) and isinstance(digest, str):
            summary.artifact_digests[name] = digest
    elif event.kind == "warning":
        summary.warnings.append({"seq": stored.seq, "stage": event.stage, "payload": payload})
        question = payload.get("needs_input")
        if isinstance(question, str):
            summary.unresolved_questions.append(question)


def _review(stored: StoredEvent) -> SupervisorReview:
    """Rebuild the review a `review` event was written from."""
    try:
        return SupervisorReview.model_validate(stored.event.payload)
    except ValidationError as exc:
        raise CompactionError(
            f"Review event seq {stored.seq} is not a valid review: {exc}"
        ) from exc
