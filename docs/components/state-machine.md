# Pydantic-Graph State Machine

- Owner: Area B (Isak)
- Status: Skeleton. All nodes and transitions exist; nodes are stubs that do not call
  ml_tools or the real supervisor gates yet. Resume is not implemented.
- Requirements: FR-017 (explicit nodes), FR-018 (transition events), FR-019 (resume),
  FR-6.2 (ask_user), NFR-007 (bounded retries), NFR-003 (LLM cannot bypass a gate)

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
All in `src/kaggle_ml_agent/agents/workflow_graph.py`.

| Function / class | Signature | Notes |
| -- | -- | -- |
| `NODE_ORDER` | `tuple[str, ...]` | The nine FR-017 stages in happy-path order. |
| `GraphDeps` | `@dataclass GraphDeps(store: RunStore, plan_gate: Gate = accept, result_gate: Gate = accept, run: RunContext \| None = None)` | Services passed to every node as `ctx.deps`. Never saved in snapshots. `plan_gate` / `result_gate` are stand-ins (`Callable[[WorkflowState], Decision]`) until Area A's gates are wired in. `run` is the harness's `RunContext` when the CLI starts the run (`--runner graph`); a node calls its stage with it, for example `workflow_harness.profile(ctx.deps.run)` (#46). |
| `WorkflowNode` | `class WorkflowNode(BaseNode[WorkflowState, GraphDeps, WorkflowState])` | Base for every node. `name` is the snake_case stage name and is also the graph node ID. `enter(ctx)` records the transition. |
| Node classes | `Ingest`, `Profile`, `FrameTask`, `AskUser`, `Plan`, `ReviewPlan`, `PrepareAndSearch`, `Evaluate`, `ReviewResult`, `Persist` | Each `run` return type lists its legal next states (FR-017). `AskUser.question` is the only node field; it is not persisted yet (see Known limitations). |
| `build_graph` | `build_graph() -> Graph` | Builds the graph with `GraphBuilder`: start edge to `Ingest`, other edges from return hints. |
| `render_graph` | `render_graph() -> str` | Mermaid diagram of the real graph (used below). |
| `run_workflow` | `async run_workflow(state: WorkflowState, deps: GraphDeps) -> WorkflowState` | Runs from `ingest` until the graph ends or pauses before `ask_user`. Updates `state` in place, saves a snapshot on pause and once when the run ends, and returns it. |
| `run_workflow_sync` | `run_workflow_sync(state: WorkflowState, deps: GraphDeps) -> WorkflowState` | `asyncio.run` wrapper for synchronous callers such as the harness. |
| `resume_workflow` | | Not implemented (Sprint 2). |

## Inputs and outputs
- Consumes: `WorkflowState` (with its `RunConfig`), `GraphDeps`.
- Reads from state: `config.target` (routing in `frame_task`), `config.max_iterations`
  (replan bound), `current_iteration`.
- Writes to state: `current_stage`, `state_history` (one entry per node entered),
  `current_iteration` (incremented on each replan), `outcome`.
- Produces: `Event`s through `RunStore.append_event` with kinds `transition`, `review`
  and `retry`. Every event's `stage` is the stage the run is in when it is emitted; for
  a `transition` that is the stage being entered (`payload` holds `from` and `to`).
- Snapshots through `RunStore.save_snapshot`: one when the run pauses for `ask_user`, and
  one when it ends, whatever the outcome (`COMPLETED` or `REJECTED`).

## Behavior

### Transitions

| Node | Legal next states | Now (stub) | Sprint 2 wiring |
| -- | -- | -- | -- |
| `ingest` | `profile` | records transition | C `load_csv` |
| `profile` | `frame_task` | records transition | C `profile_dataset` |
| `frame_task` | `plan`, `ask_user` | `ask_user` if `config.target` is `None` | C `infer_task` |
| `ask_user` | `frame_task` | run pauses before it executes | resume with the user's answer |
| `plan` | `review_plan` | records transition | A `generate_plan` |
| `review_plan` | `prepare_and_search` (accept), `plan` (revise, bounded), end `REJECTED` | `deps.plan_gate` | A `review_plan` + `review_pre_execution` |
| `prepare_and_search` | `evaluate` | records transition | C `split_data`, `build_preprocessor`, `build_baseline`, `search_and_fit` |
| `evaluate` | `review_result` | records transition | C `evaluate` |
| `review_result` | `persist` (accept), `plan` (revise, bounded), end `REJECTED` | `deps.result_gate` | A `review_outcome` |
| `persist` | end `COMPLETED` | sets outcome (`run_workflow` saves the snapshot) | + final-answer gate |

### Diagram
Output of `render_graph()`. The `decision` states are where a node has more than one
legal next state; labels added by hand.

```mermaid
stateDiagram-v2
  state decision <<choice>>
  state decision_2 <<choice>>
  state decision_3 <<choice>>

  [*] --> ingest
  ingest --> profile
  profile --> frame_task
  frame_task --> decision
  decision --> ask_user: target missing
  decision --> plan: target known
  ask_user --> frame_task
  plan --> review_plan
  review_plan --> decision_2
  decision_2 --> prepare_and_search: accept
  decision_2 --> plan: revise (bounded)
  decision_2 --> [*]: reject / budget spent
  prepare_and_search --> evaluate
  evaluate --> review_result
  review_result --> decision_3
  decision_3 --> persist: accept
  decision_3 --> plan: revise (bounded)
  decision_3 --> [*]: reject / budget spent
  persist --> [*]
```

### Replan budget
`config.max_iterations` counts plan attempts. A revise from either gate increments
`current_iteration` and goes back to `plan` while `current_iteration + 1 <
max_iterations`; otherwise the run ends `REJECTED`. With the default of 3, the planner
runs at most three times. Both gates share the one budget.

### Pausing for ask_user
`run_workflow` steps through the graph with `graph.iter()`. When the next node to run
is `AskUser`, it sets `current_stage = "ask_user"`, saves a snapshot, and returns with
`outcome = None`. `AskUser.run` does not execute in that call.

## Failure modes
| What | Detected by | Caller sees |
| -- | -- | -- |
| Gate keeps revising | replan budget | `outcome = REJECTED` |
| Gate rejects | `Decision.REJECT` | `outcome = REJECTED` |
| No target given | `frame_task` | `outcome = None`, `current_stage = "ask_user"` |
| A node raises | not handled yet | exception propagates (Sprint 2: `FAILED`) |

## Configuration
- `RunConfig.max_iterations` (default 3, 1 to 10): replan budget.
- Requires pydantic-graph 2.56 (the `GraphBuilder` API; pinned in `uv.lock`).

## Tests
`tests/unit/test_workflow_graph.py`, using an in-memory fake `RunStore`:
- happy path visits `NODE_ORDER` in order and ends `COMPLETED` with a snapshot;
- every event carries `run_id` and `schema_version`;
- missing target pauses before `ask_user` and saves a snapshot;
- transition events carry the stage being entered;
- a plan gate that always revises ends `REJECTED` after `max_iterations` plans;
- a plan reject ends immediately;
- an outcome revise replans once, then completes;
- an outcome gate that always revises ends `REJECTED` after `max_iterations` plans;
- an outcome reject ends without reaching `persist`;
- every `REJECTED` path saves a final snapshot with that outcome;
- the rendered diagram contains every node.

## Known limitations
- Nodes are stubs; no ml_tools or real gate calls yet.
- Resume after `ask_user` is not implemented. It will rely on `GraphRun.override_next`
  and `GraphTaskRequest`, which are not top-level pydantic-graph exports and may change
  on upgrade (see spike 0001).
- `build_graph` is annotated as bare `Graph`: mypy rejects `Graph[...]` type arguments
  with the installed pydantic-graph, so the run's types are not checked end to end.
- Exceptions inside nodes are not caught.
- The `ask_user` question is not persisted. The snapshot holds only `WorkflowState`,
  which has no field for it, so the harness cannot show it yet. Planned for Sprint 2
  with the resume contract.
- Resume needs a decision on where the user's answer lives. `frame_task` reads
  `config.target`, but `RunConfig` holds immutable user inputs; an answer stored anywhere
  else would make `frame_task` ask again on every resume.
- Snapshots are saved only on pause and at the end, not after each stage, so crash
  resume (FR-019) is not possible yet.

## Changelog
- 2026-09-29: scaffold created
- 2026-10-14: purpose, requirements, planned interface, and spike diagram added
- 2026-10-25: skeleton graph with stub nodes, transitions table, replan budget, ask_user pause
- 2026-11-02: final snapshot on every terminal outcome; transition events use the stage entered; removed spike diagram
- 2026-11-17: `GraphDeps.run` added so nodes can call the harness's stage functions (Area E, #46 prep)
