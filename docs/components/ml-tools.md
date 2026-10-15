# Scikit-Learn ML Tools

- Owner: Area C (Kyle)
- Status: In progress (registry implemented, tools not yet)
- Requirements: FR-003, FR-004, FR-005, FR-007, FR-009 to FR-015, NFR-002, NFR-004

## Purpose
The deterministic ML executor. It profiles the dataset (schema checks and EDA),
frames the task as regression or classification, builds leakage-safe preprocessing
inside sklearn `Pipeline` / `ColumnTransformer`, splits the data with a recorded seed
(`random_state=42`), fits a Dummy baseline plus a bounded search (<= 10 param combos,
3-fold CV), and computes metrics and diagnostics. Every tool is a pure, typed function
registered with `@register_tool` so the graph can call it by name.

It is not responsible for deciding *which* plan to run (Area A proposes, gates
validate), sequencing steps (Area B graph), logging or persistence (Area D), or
downloading data (Area E). It never executes LLM-generated code.

Today only the tool registry is implemented; the tools themselves are Sprint 1 work.

## Files
- `ml_tools/registry.py`: `register_tool`, `get_tool`, `list_tools` (implemented)
- `ml_tools/tools.py`: the ML tools (`profile_dataset`, `infer_task`,
  `build_preprocessor`, `split_data`, `search_and_fit`, `evaluate`,
  `balanced_min_precision_recall`), not implemented yet
- `ml_tools/__init__.py`: package marker
- `tests/unit/` tests for the above (to be added with the tools)

## Public interface
| Function / class | Signature | Notes |
| -- | -- | -- |
| `register_tool` | `(name: str) -> Callable[[F], F]` | Decorator; raises `ValueError` on duplicate name |
| `get_tool` | `(name: str) -> Callable[..., Any]` | Raises `KeyError` if unknown |
| `list_tools` | `() -> list[str]` | Sorted registered names |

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
- 2026-10-14: fixed docstring line length in tools.py
- 2026-10-14: filled in owner details, purpose, files, and registry interface
- 2026-10-14: status set to in progress; car dataset picked in spike 0001 (issue #8)
