# Memory, JSONL & Context Compaction

- Owner: Area D (Spencer)
- Status: Not implemented
- Requirements: FR-018, FR-019, FR-020, FR-7.1, FR-7.2, NFR-005, NFR-006, NFR-013

## Purpose
Memory records every event in a run and lets a crashed or paused run pick up where it left off. It keeps an append-only JSONL event log
(`execution_memory.jsonl`) as the permanent audit record, and saves the latest `WorkflowState` snapshot after each node so a run can resume without replaying the whole log.

When the history fed to the LLM supervisors grows past ~8,000 tokens, compaction writes a new summary linked to the events it replaces where the original events are never edited or deleted.

It does not:
- contain ML logic
- decide graph routing or which node runs next
- call the LLM or make decisions about the run
- log secrets or API keys

## Files
- `memory/repository.py`: RunStore protocol
- `memory/jsonl_memory.py`: JsonlRunStore (the real RunStore)
- `memory/node_registry.py`: node serialization for snapshot/resume
- `memory/compaction.py`: token budget + compaction
- More planned for artifact handling

## Public interface
- Planned, nothing below is implemented yet

| Function / class | Signature | Notes |
| -- | -- | -- |
| `RunStore` | Protocol | Storage contract the graph depends on (`memory/repository.py`) |
| `JsonlRunStore.create_run` | `(run_id: str \| None = None) -> str` | Creates the run folder and empty log |
| `JsonlRunStore.open_run` | `(run_id: str) -> str` | Reopens a run; recovers next `seq` from disk |
| `JsonlRunStore.append` | `(event: Event) -> None` | Appends one line, fsync'd |
| `JsonlRunStore.read` | `(run_id: str, after_seq: int = -1) -> Iterator[Event]` | Streams events in order |
| `JsonlRunStore.next_seq` | `(run_id: str) -> int` | Next unused sequence number |
| `JsonlRunStore.save_snapshot` | `(run_id: str, state: WorkflowState, pending: list[dict]) -> None` | Atomic write (temp file + `os.replace`) |
| `JsonlRunStore.load_snapshot` | `(run_id: str) -> WorkflowState \| None` | Latest snapshot, or `None` |
| `compaction.estimate_tokens` | `(events) -> int` | chars ÷ 4 |
| `compaction.compact` | `(events) -> CompactionSummary` | New summary linked to replaced events |


## Inputs and outputs
Which contracts from `agents/models.py` it consumes and produces.

## Behavior
How it works, step by step. Diagrams in Mermaid if useful.

## Failure modes
What can go wrong, how it's detected, what the caller sees.

## Configuration
Flags, env vars, defaults.

## Tests
Where they live and what they prove.

## Known limitations

## Changelog
- 2026-09-29: scaffold created
- 2026-10-14: Purpose Summary and Requirements Added
- 2026-10-14: Updated Purpose, Requirements, and added planned Public interface
