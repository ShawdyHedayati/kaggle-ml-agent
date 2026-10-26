# 0004: The run store assigns event sequence numbers

- Status: Proposed
- Date: 2026-10-26
- Deciders: Spencer (Area D); needs review from Isak (Area B, contracts owner)
- Requirements: FR-018, FR-019, NFR-005

## Context
Resume and replay need a reliable order for a run's events (`read(after_seq=...)`).
`Event` in `agents/models.py` has no sequence number, and that file is Area B's.
If callers numbered events themselves, a restarted process would start again at 0
and reuse numbers already in the log.

## Options considered
1. **Add `seq` to `Event`.** Every reader sees it, but it changes a shared contract
   and the caller could still set it wrong.
2. **The store assigns `seq` and writes it into each JSONL line.** No contract change,
   and only one place can hand out numbers. `read` has to return `(seq, event)` pairs.

## Decision
Option 2. `JsonlRunStore.append_event` assigns the next `seq` and writes
`{"seq": n, ...event fields}`. `read` returns `StoredEvent(seq, event)`. On reopen,
the next `seq` comes from the highest one on disk, never from memory.

## Consequences
- `agents/models.py` is unchanged; callers never pick a sequence number.
- Code reading the raw JSONL sees one extra field, `seq`.
- If `seq` later moves into `Event`, the line format stays the same and `StoredEvent`
  can be dropped.
