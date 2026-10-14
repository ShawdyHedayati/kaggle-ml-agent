"""LLM planning via pydantic-ai, plus a fixed offline planner.

Owner: Area A (Bellarose).
Requirements: FR-2.1, FR-2.2, FR-006, NFR-003, NFR-008 (offline mode), NFR-2 (backoff).

The planner returns typed plan objects only. It never fits models or edits data.
`provider="none"` must return a fixed deterministic plan so tests and demos run offline.
"""

from __future__ import annotations

# TODO(student1): define ExecutionPlan in models.py (with Student 2), then:
#   def generate_plan(profile, config) -> ExecutionPlan
#   def offline_plan(profile, config) -> ExecutionPlan
