# Memory, JSONL & Context Compaction

- Owner: Area D (Spencer)
- Status: Not implemented
- Requirements: (list FR-/NFR- IDs)

## Purpose
One paragraph: what this component is responsible for and what it is not.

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
