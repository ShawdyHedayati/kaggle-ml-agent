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
| `NODE_ORDER` | `tuple[str, ...]` | Implemented. The nine FR-017 stages in happy-path order. |
| `GraphDeps` | `@dataclass GraphDeps(store: RunStore, ...)` | Not implemented. Services injected into every node via `ctx.deps` (RunStore, tool registry, supervisors). Never saved in snapshots, so tests can pass fakes. |
| Node classes (`Ingest`, `Profile`, `FrameTask`, `AskUser`, `Plan`, `ReviewPlan`, `PrepareAndSearch`, `Evaluate`, `ReviewResult`, `Persist`) | `@dataclass class X(BaseNode[WorkflowState, GraphDeps, WorkflowState])` with `async def run(self, ctx) -> NextA \| NextB \| End[WorkflowState]` | Not implemented. The `run` return hint declares the legal next states (FR-017); pydantic-graph builds the edges from it and rejects anything else at runtime. Fields must be JSON-serializable so the node can be snapshotted (FR-019). |
| `build_graph` | `build_graph() -> Graph[WorkflowState, GraphDeps, Ingest, WorkflowState]` | Not implemented. Builds the graph with `GraphBuilder`: start edge → `Ingest`, plus `g.node(...)` for each class. |
| `run_workflow` | `async run_workflow(state: WorkflowState, deps: GraphDeps) -> WorkflowState` | Not implemented. Steps through the graph with `graph.iter()`, appends an `Event` and saves a snapshot after each step, and returns the final state with `outcome` set. Stops early with the run paused if `ask_user` needs an answer. |
| `resume_workflow` | `async resume_workflow(run_id: str, deps: GraphDeps, answer: str \| None = None) -> WorkflowState` | Not implemented. Loads the snapshot via `RunStore`, applies the user's answer to the state, and continues from the saved next node (via `GraphRun.override_next`). Completed stages are not re-run (FR-019). |
| `render_graph` | `render_graph() -> str` | Not implemented. Mermaid diagram from `graph.render()`, used for this doc. |

## Inputs and outputs
Which contracts from `agents/models.py` it consumes and produces.

## Behavior

Spike graph (4 nodes) from experiments/1B-pydantic-graph-hello.py. The real 10-node graph replaces this once build_graph exists.

```mermaid
stateDiagram-v2
  state decision <<choice>>
  state decision_2 <<choice>>

  [*] --> Ingest
  Ingest --> decision
  decision --> AskUser: target missing
  decision --> Plan: target known
  AskUser --> Plan
  Plan --> Review
  Review --> decision_2
  decision_2 --> Plan: revise (bounded)
  decision_2 --> [*]: accepted / rejected
```
## Failure modes

- TBD as nodes are built.

## Configuration
- pydantic-graph version (2.56.0) is required

## Tests
None yet. Nodes get unit tests as they're implemented.

## Known limitations
GraphTaskRequest/override_next are internal APIs which could break on upgrade.

## Changelog
- 2026-09-29: scaffold created
- 2026-10-14: purpose, requirements, planned interface, and spike diagram added
