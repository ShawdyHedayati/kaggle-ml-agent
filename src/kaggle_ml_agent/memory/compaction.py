"""Context compaction for small-context LLMs.

Owner: Area D (Spencer).
Requirements: FR-7.2 (compact above ~8,000 tokens), FR-020 (never erase audit evidence).

Compaction produces a new typed summary linked to the records it replaces. The
raw JSONL stays on disk untouched.
"""

from __future__ import annotations

TOKEN_BUDGET = 8_000

# TODO(student4): estimate_tokens(events), compact(events) -> CompactionSummary
