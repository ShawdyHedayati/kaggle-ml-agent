"""Storage interface for runs.

Owner: Area D (Spencer).
Requirements: FR-018, FR-019.

Code depends on the RunStore protocol, not on SQLite directly, so the backend can
be swapped (Postgres, cloud storage, HPC scratch) without touching the graph.
"""

from __future__ import annotations

from typing import Protocol

from kaggle_ml_agent.agents.models import Event, WorkflowState


class RunStore(Protocol):
    """Persistence contract every storage backend must satisfy."""

    def append_event(self, event: Event) -> None:
        """Append one event to the run's log."""
        ...

    def save_snapshot(self, state: WorkflowState) -> None:
        """Write the materialized state snapshot."""
        ...

    def load_snapshot(self, run_id: str) -> WorkflowState | None:
        """Load the latest snapshot for a run, or None if missing."""
        ...


# Implementation: memory/jsonl_memory.py (JsonlRunStore). Optional SQLite index later.
