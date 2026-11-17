"""Storage interface for runs.

Owner: Area D (Spencer).
Requirements: FR-018, FR-019.

Code depends on the RunStore protocol, not on SQLite directly, so the backend can
be swapped (Postgres, cloud storage, HPC scratch) without touching the graph.
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any, NamedTuple, Protocol

from kaggle_ml_agent.agents.models import Event, WorkflowState


class StoredEvent(NamedTuple):
    """An event read back from a run's log, paired with its sequence number.

    Attributes:
        seq: Position of the event in its run, starting at 0. Assigned by the store.
        event: The event as it was appended.
    """

    seq: int
    event: Event


class RunStore(Protocol):
    """Persistence contract every storage backend must satisfy."""

    def create_run(self: RunStore, run_id: str | None = None) -> str:
        """Create a new, empty run and return its id, generating one if omitted."""
        ...

    def open_run(self: RunStore, run_id: str) -> str:
        """Reopen an existing run so it can be appended to or resumed, and return its id."""
        ...

    def append_event(self: RunStore, event: Event) -> None:
        """Append one event to the run's log."""
        ...

    def read(self: RunStore, run_id: str, after_seq: int = -1) -> Iterator[StoredEvent]:
        """Yield a run's events in append order, keeping only those after `after_seq`."""
        ...

    def save_snapshot(
        self: RunStore, state: WorkflowState, pending: list[dict[str, Any]] | None = None
    ) -> None:
        """Write the materialized state snapshot and what runs next."""
        ...

    def load_snapshot(self: RunStore, run_id: str) -> WorkflowState | None:
        """Load the latest snapshot for a run, or None if missing."""
        ...

    def load_pending(self: RunStore, run_id: str) -> list[dict[str, Any]]:
        """Load the pending tasks saved with the latest snapshot, or an empty list."""
        ...


# Implementation: memory/jsonl_memory.py (JsonlRunStore). Optional SQLite index later.
