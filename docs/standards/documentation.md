# Documentation Standard

Documentation is **required**, not optional. A PR without it does not merge
(CI `docs-check` + reviewer checklist). Document three things: **process, logic, architecture.**

## What goes where

| What | Where | Enforced by |
| -- | -- | -- |
| Function / class / module behavior | Google-style docstrings in code | ruff `D` rules in CI |
| How a component works | `docs/components/<area>.md` | CI `docs-check` |
| Why we chose X over Y | `docs/adr/NNNN-*.md` | review |
| How the system fits together | `docs/architecture.md` | review |
| How we work | `CONTRIBUTING.md`, `docs/PLAN.md` | review |
| Setup and usage | `README.md` | review |
| Rules for AI assistants | `AGENTS.md` | review |

## Docstrings (Google style)

Every public module, class, and function. Module docstrings include **owner** and
**requirement IDs**.

```python
"""Deterministic preprocessing builders.

Owner: Student 3.
Requirements: FR-009, FR-010, NFR-002.
"""


def build_preprocessor(profile: DatasetProfile, max_categories: int = 20) -> ColumnTransformer:
    """Build a leakage-safe preprocessor from a dataset profile.

    Numeric columns get median imputation + StandardScaler. Categorical columns with
    at most `max_categories` levels get mode imputation + one-hot encoding; higher
    cardinality columns are dropped and reported.

    Args:
        profile: Output of `profile_dataset`.
        max_categories: Cardinality threshold for one-hot encoding.

    Returns:
        An unfitted ColumnTransformer. Fit it inside a Pipeline on training data only.

    Raises:
        ValueError: If no usable feature columns remain.
    """
```

Explain **why** in comments when the code alone doesn't show it. Don't narrate obvious code.

## Component docs

Each area has `docs/components/<area>.md` using the same sections:
Purpose, Public interface, Inputs/outputs, Behavior, Failure modes, Config,
Tests, Known limitations, Changelog. Keep them current, short, and factual.

## ADRs

Write one when a choice is hard to reverse or affects more than one area:
a library pick, a contract shape, a storage format, a graph routing rule.
Use `docs/adr/0000-template.md` (or `/new-adr` in Claude Code).

## Diagrams

Use Mermaid in markdown so diagrams are diffable and render on GitHub.

## Writing rules

- Describe what the code **does**, not what it will do. Mark gaps as "Not implemented".
- Short sentences. Tables over paragraphs when comparing things.
- Link requirement IDs (FR-/NFR-) so graders can trace coverage.
