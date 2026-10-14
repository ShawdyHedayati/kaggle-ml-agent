"""Typed schemas for LLM planning and critique.

Owner: Area A (Bellarose).
Requirements: FR-2.1, FR-2.2, FR-006, NFR-003.

Blocked on: graph/state types from Area B (`agents/models.py`). Import shared types
from there; don't redefine them here. Once stable, anything other areas need
(e.g. ExecutionPlan) should be proposed for promotion into `models.py`.
"""

from __future__ import annotations

# TODO(area-a): ExecutionPlan, PlanStep, CritiqueRequest once Area B's types land.
