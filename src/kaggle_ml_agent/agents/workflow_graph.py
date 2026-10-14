"""Pydantic-graph state machine.

Owner: Area B (Isak).
Requirements: FR-017 (explicit nodes), FR-019 (resume), FR-6.2 (ask_user), NFR-007.

Planned nodes (each with declared inputs, outputs, failure behavior, next states):
    ingest -> profile -> frame_task -> plan -> review_plan -> prepare_and_search
    -> evaluate -> review_result -> persist

Rules:
    * Nodes call deterministic functions from ml_tools; they never hold ML logic.
    * Retry and replan counters are bounded by RunConfig.max_iterations.
"""

from __future__ import annotations

NODE_ORDER: tuple[str, ...] = (
    "ingest",
    "profile",
    "frame_task",
    "plan",
    "review_plan",
    "prepare_and_search",
    "evaluate",
    "review_result",
    "persist",
)

# TODO(student2): implement BaseNode subclasses and the Graph once models.py is stable.
