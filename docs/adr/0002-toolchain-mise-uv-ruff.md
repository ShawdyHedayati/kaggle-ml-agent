# 0002: Toolchain is mise + uv + ruff + mypy + pre-commit

- Status: Accepted
- Date: 2026-09-29
- Deciders: team
- Requirements: NFR-010, NFR-015, proposal sections 5 and 7

## Context
Five people on mixed OSes need identical environments. The sponsor requires `uv`,
`mise`-style task entry points, and pre-commit secret scanning.

## Decision
- `mise` pins Python and uv, and is the only command entry point (`mise run <task>`).
- `uv` manages the venv and `uv.lock`. No `pip install`.
- `ruff` for lint + format + docstring rules, `mypy --strict` for types.
- `pre-commit` with detect-secrets, ruff, Conventional Commits, and a dataset blocker.
- CI runs the same checks on Ubuntu and Windows.

## Consequences
One-command setup. Formatting debates are settled by the tool. Hooks can be skipped
locally with `--no-verify`, so CI repeats every check.
