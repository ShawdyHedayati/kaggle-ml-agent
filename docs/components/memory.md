# Memory, JSONL & Context Compaction

- Owner: Area D (Spencer)
- Status: Not implemented
- Requirements: FR-018, FR-019, FR-020, FR-7.1, FR-7.2, NFR-005, NFR-006, NFR-013

## Purpose
Memory records everything that happens during a run and lets a crashed or paused run pick up where it left off. It keeps an append only JSONL event log as the audit record, and saves the latest "WorkflowState" snapshot after each node so the run can resume without replaying the whole log.

It will also compact old events and generate a short summary when the history reaches a token count past 8000. It only exists to permanently log the files and is never edited nor deleted.

## Files
- `memory/repository.py`: RunStore protocol
- `memory/jsonl_memory.py`: JsonlRunStore (the real RunStore)
- `memory/node_registry.py`: node serialization for snapshot/resume
- `memory/compaction.py`: token budget + compaction
- More planned for artifact handling

## Public interface
| Function / class | Signature | Notes |
| -- | -- | -- |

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
