# 0003: ML tool result models live in `ml_tools/schemas.py` until promoted

- Status: Proposed
- Date: 2026-10-14
- Deciders: Kyle (Area C); Bellarose (Area A, consumer) agreed to option 2 on
  2026-10-28; needs sign-off from Isak (Area B, contracts owner)
- Requirements: FR-003, FR-004, FR-005, NFR-011

## Context
The Area C tools return typed results (`DatasetProfile`, `TaskInference`,
`EvaluationReport` and others). Area A's code on main already needs two of them: the
planner uses a placeholder `ProfileInput` and the outcome gate (#15) uses a
placeholder `EvaluationInput`, both waiting to swap in the real models. Area B's graph
will pass these results between nodes and store them in `WorkflowState`.

AGENTS.md says shared contracts live in `agents/models.py`, which Isak owns. Changes
there need review from the lead and every affected owner, and stored shapes need a
`SCHEMA_VERSION` bump. The profile's fields are still changing as we learn from the
car dataset (spike 0001), and Sprint 1 work should not wait on contract reviews.

## Options considered
1. **Put the models in `agents/models.py` now.** One place for every contract. But
   each field change while Sprint 1 is still moving needs cross-area review and may
   need a schema bump. It blocks Area C on Area B.
2. **Keep them in `ml_tools/schemas.py`, match Area A's field names, promote later.**
   Area C can iterate without blocking anyone, and Area A can import the model
   directly. Until promotion, two areas import a type that `models.py` doesn't own.
   This is the same approach Area A took for `ExecutionPlan`.
3. **Return plain dicts.** No contract to agree on, but it breaks the
   "Pydantic models for every boundary" rule and gives up validation.

## Decision
Option 2. Result models live in `ml_tools/schemas.py`. That includes the fitting
results (`SplitSummary`, `FitResult`, `EvaluationReport`); `PreprocessingConfig`
uses the same option names as Area A's `PreprocessingPlan`. `EvaluationReport`
validates directly into Area A's `EvaluationInput`. `DatasetProfile` has every
`ProfileInput` field except `task_type`, which comes from `TaskInference`, so the
planner builds its input from those two results. Once
the Sprint 1 tools are merged and the fields stop changing, Area C proposes moving
the models that cross area lines (at least `DatasetProfile` and `TaskInference`) into
`agents/models.py`, in a PR reviewed by Isak.

## Consequences
- Area C is not blocked on contract review during Sprint 1.
- `ml_tools/schemas.py` imports `TaskType` from `agents/models.py`, never the other
  way round, so there is no import cycle.
- Until promotion, consumers import from `kaggle_ml_agent.ml_tools.schemas`. The
  promotion PR has to update those imports and bump `SCHEMA_VERSION` if a stored
  shape changes.
- Revisit at the Sprint 2 review (Nov 1) or when the graph starts storing these
  results in `WorkflowState`, whichever comes first. (The Sprint 1 review date passed
  before this PR was opened.)
