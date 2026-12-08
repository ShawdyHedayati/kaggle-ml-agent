"""Shared typed contracts used across every component.

Owner: Area B (Isak), contracts owner. Changes here need review from the lead and
affected owners because every other module depends on them.

This is a v0 draft to unblock parallel work. Extend it, don't fork it.
Requirements: FR-008, FR-017, FR-018, NFR-003, NFR-011.
"""

from __future__ import annotations

from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from typing import Any
from uuid import uuid4

from pydantic import BaseModel, Field

SCHEMA_VERSION = "0.1"


class TaskType(StrEnum):
    """Supported supervised learning tasks."""

    REGRESSION = "regression"
    CLASSIFICATION = "classification"


class RunOutcome(StrEnum):
    """Terminal outcome of a run."""

    COMPLETED = "completed"
    REJECTED = "rejected"
    FAILED = "failed"
    CANCELLED = "cancelled"


class Decision(StrEnum):
    """Typed verdict returned by every supervisor gate."""

    ACCEPT = "accept"
    REVISE = "revise"
    REJECT = "reject"


class RunConfig(BaseModel):
    """Immutable user inputs for one run."""

    dataset: str
    target: str | None = None
    task: TaskType | None = None
    # The CLI accepts the names in cli.PROVIDERS, but only none and gemini can run
    # (ADR 0005); the others end with a configuration error.
    provider: str = "none"
    max_iterations: int = Field(default=3, ge=1, le=10)
    seed: int = 42
    # Not used by the CLI, which builds the path from --state-file (cli-harness.md,
    # Known limitations).
    state_file: Path = Path("artifacts/scratchpad.json")


class SupervisorReview(BaseModel):
    """Output of a supervisor gate. The LLM proposes, validators decide."""

    gate: str  # plan | pre_execution | outcome | final_answer
    decision: Decision
    evidence: list[str] = Field(default_factory=list)
    recommendations: list[str] = Field(default_factory=list)


class Event(BaseModel):
    """One JSONL memory record."""

    schema_version: str = SCHEMA_VERSION
    run_id: str
    ts: datetime = Field(default_factory=lambda: datetime.now(UTC))
    stage: str
    kind: str  # transition | tool_call | metric | review | warning | retry | artifact | decision
    payload: dict[str, Any] = Field(default_factory=dict)


class WorkflowState(BaseModel):
    """Materialized state snapshot (scratchpad.json) for resume and audit."""

    schema_version: str = SCHEMA_VERSION
    run_id: str = Field(default_factory=lambda: uuid4().hex)
    config: RunConfig
    current_stage: str = "ingest"
    current_iteration: int = 0
    state_history: list[dict[str, Any]] = Field(default_factory=list)
    cv_results: list[dict[str, Any]] = Field(default_factory=list)
    validation_critique_log: list[SupervisorReview] = Field(default_factory=list)
    final_summary_eli5: str | None = None
    outcome: RunOutcome | None = None
