"""JSONL-backed RunStore: append-only event log plus snapshots.

Owner: Area D (Spencer).
Implements the RunStore protocol in memory/repository.py.
Requirements: FR-7.1, FR-018, NFR-005, NFR-006 (never log secrets).
"""

from __future__ import annotations

# TODO(area-d): class JsonlRunStore(RunStore): append_event, save_snapshot, load_snapshot, replay
