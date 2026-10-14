# Pydantic-Graph State Machine

- Owner: Area B (Isak)
- Status: Not implemented
- Requirements: FR-017 (explicit nodes), FR-019 (resume), FR-6.2 (ask_user),
  NFR-007 (bounded retries), NFR-003 (LLM cannot bypass a gate)

## Purpose
Orchestrates one run of the workflow as an explicit pydantic-graph state machine.
It defines the nine workflow nodes (`ingest` through `persist`), the legal
transitions between them, and the bounded retry/replan loops. It also pauses the run
for `ask_user` when the target or task is ambiguous and continues it afterwards.
It carries a `WorkflowState` through the run and emits an `Event` for every transition.

It does **not**:
- contain ML logic: nodes call deterministic functions in `ml_tools/` (Area C);
- make decisions from LLM text: it routes only on the typed `Decision` from the
  supervisor gates (Area A), so a failed deterministic check cannot be overridden (NFR-003);
- store anything itself: events and snapshots go through the `RunStore` protocol (Area D);
- parse user input or print output: that is the CLI and harness (Area E).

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
