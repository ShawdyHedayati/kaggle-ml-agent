"""The four supervisor gates.

Owner: Area A (Bellarose).
Requirements: FR-6.1, FR-008, FR-016.

Gates (each returns models.SupervisorReview):
    1. plan: validates plan structure.
    2. pre_execution: file path and target column exist (deterministic, no LLM).
    3. outcome: checks step metrics; requests retry on error or R^2 < 0.
    4. final_answer: validates the final report before display.

Deterministic checks run first. The LLM may add critique but cannot override a
failed deterministic check (NFR-003).
"""

from __future__ import annotations

GATES: tuple[str, ...] = ("plan", "pre_execution", "outcome", "final_answer")

# TODO(student1): implement review_plan, review_pre_execution, review_outcome, review_final.
