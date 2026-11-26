# Pydantic-Graph State Machine

- Owner: Area B (Isak)
- Status: Wired. Every node calls its harness stage and routes on the stage's typed
  `Decision`; `--runner graph` matches `--runner linear` on the bundled fixture.
  Resume is not implemented, and the CLI still defaults to `--runner linear`.
- Requirements: FR-017 (explicit nodes), FR-018 (transition events), FR-019 (resume),
  FR-6.2 (ask_user), NFR-007 (bounded retries), NFR-003 (LLM cannot bypass a gate)

## Purpose
Orchestrates one run of the workflow as an explicit pydantic-graph state machine.
It defines the nine workflow nodes (`ingest` through `persist`), the legal
transitions between them, and the bounded retry/replan loops. It also pauses the run
for `ask_user` when the target or task is ambiguous and continues it afterwards.
It carries a `WorkflowState` through the run and emits an `Event` for every transition.

It does **not**:
- contain ML logic: each node calls the harness stage with its name
  (`workflow_harness.STAGES`), and the stages call `ml_tools/` (Area C) and the planner
  and gates (Area A);
- make decisions from LLM text: it routes only on the typed `Decision` from the
  supervisor gates (Area A), so a failed deterministic check cannot be overridden (NFR-003);
- store anything itself: events and snapshots go through the `RunStore` protocol (Area D);
- parse user input or print output: that is the CLI and harness (Area E).

## Public interface
All in `src/kaggle_ml_agent/agents/workflow_graph.py`.

| Function / class | Signature | Notes |
| -- | -- | -- |
| `NODE_ORDER` | `tuple[str, ...]` | The nine FR-017 stages in happy-path order. Matches `workflow_harness.STAGES`. |
| `GraphDeps` | `@dataclass GraphDeps(store: RunStore, run: RunContext, stages: Mapping[str, Stage] = STAGES)` | Services passed to every node as `ctx.deps`. Never saved in snapshots. `run` is the harness's `RunContext`; `store` must be `run.store`, and `run.state` must be the state the graph runs on. `stages` maps each stage name to the function its node calls; it defaults to the harness's real stages, and tests pass fakes to script gate decisions. |
| `WorkflowNode` | `class WorkflowNode(BaseNode[WorkflowState, GraphDeps, WorkflowState])` | Base for every node. `name` is the snake_case stage name and is also the graph node ID. `enter(ctx)` records the transition. `call_stage(ctx)` enters and runs the stage; `call_gate(ctx)` does the same and requires a `Decision` back. |
| Node classes | `Ingest`, `Profile`, `FrameTask`, `AskUser`, `Plan`, `ReviewPlan`, `PrepareAndSearch`, `Evaluate`, `ReviewResult`, `Persist` | Each `run` return type lists its legal next states (FR-017). `AskUser.question` is the only node field. |
| `NODE_REGISTRY` | `NodeRegistry[WorkflowNode]` | Area D's registry built from the graph's node list. Encodes the pending node when the run pauses. |
| `build_graph` | `build_graph() -> Graph` | Builds the graph with `GraphBuilder`: start edge to `Ingest`, other edges from return hints. |
| `render_graph` | `render_graph() -> str` | Mermaid diagram of the real graph (used below). |
| `run_workflow` | `async run_workflow(state: WorkflowState, deps: GraphDeps) -> WorkflowState` | Runs from `ingest` until the graph ends or pauses before `ask_user`. Updates `state` in place, saves a snapshot on pause (with the pending node) and once when the run ends, and returns it. |
| `run_workflow_sync` | `run_workflow_sync(state: WorkflowState, deps: GraphDeps) -> WorkflowState` | `asyncio.run` wrapper for synchronous callers such as the harness. |
| `pending_question` | `pending_question(store: RunStore, run_id: str) -> str \| None` | The question a paused run is waiting on, decoded from the latest snapshot's pending node. `None` if the run is not paused at `ask_user`. |
| `resume_workflow` | | Not implemented. |

## Inputs and outputs
- Consumes: `WorkflowState` (with its `RunConfig`), `GraphDeps`.
- Reads from state: `config.max_iterations` (replan bound), `current_iteration`.
  The stages read everything else from `deps.run`.
- Writes to state: `current_stage`, `state_history` (one entry per node entered),
  `current_iteration` (incremented on each replan), `outcome`. The stages write their
  own results (`cv_results`, `validation_critique_log`) through `deps.run`.
- Produces: `Event`s through `RunStore.append_event`. The graph itself emits
  `transition` and `retry`; the stages emit `tool_call`, `review`, `metric`, `warning`
  and `artifact`. Every event's `stage` is the stage the run is in when it is emitted;
  for a `transition` that is the stage being entered (`payload` holds `from` and `to`).
- Snapshots through `RunStore.save_snapshot`: one when the run pauses for `ask_user`
  (with `pending = [{"node": "ask_user", "fields": {"question": ...}}]`), and one when
  it ends, whatever the outcome (`COMPLETED` or `REJECTED`).

## Behavior

### Transitions

| Node | Legal next states | Calls (harness stage) | Routes on |
| -- | -- | -- | -- |
| `ingest` | `profile` | `ingest`: resolve dataset, manifest, `load_csv` | |
| `profile` | `frame_task` | `profile`: C `profile_dataset`, `coerce_numeric_columns` | |
| `frame_task` | `plan`, `ask_user` | `frame_task`: C `infer_task` | `NeedsInputError` from the stage goes to `ask_user`, with its message as the question |
| `ask_user` | `frame_task` | nothing; the run pauses before it executes | resume with the user's answer (not implemented) |
| `plan` | `review_plan` | `plan`: A `profile_input_from`, `generate_plan` | |
| `review_plan` | `prepare_and_search` (accept), `plan` (revise, bounded), end `REJECTED` | `review_plan`: A `review_plan` + `review_pre_execution` | the stricter of the two `Decision`s |
| `prepare_and_search` | `evaluate` | `prepare_and_search`: C `split_data`, `build_preprocessor`, `search_and_fit` | |
| `evaluate` | `review_result` | `evaluate`: C `evaluate` | |
| `review_result` | `persist` (accept), end `REJECTED` (reject) | `review_result`: A `review_outcome` | terminal decision; final test evidence cannot replan |
| `persist` | end `COMPLETED` (accept), end `REJECTED` | `persist`: A `offline_summary`, `review_final_answer` | `Decision` |

A gate stage that returns no `Decision` is a wiring bug and raises `RuntimeError`.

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
  decision --> ask_user: needs input
  decision --> plan: target and task known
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
  decision_3 --> [*]: revise or reject
  persist --> [*]: completed, or rejected by the final answer gate
```

### Replan budget
`config.max_iterations` bounds plan-gate revisions before fitting. A plan-gate revise
increments `current_iteration` and returns to `plan` while budget remains. The final
outcome gate runs after held-out scoring; its revise or reject is terminal and never
changes the plan or starts another fit. With the default of 3, the planner runs at
most three times before final evaluation.

Plan review remains the one place where the graph can revise and the linear runner
ends on the first revise. After final evaluation, both runners treat a non-accept
outcome as terminal. On the bundled fixture both gates accept, so the runners visit
the same stages.

### Pausing for ask_user
`run_workflow` steps through the graph with `graph.iter()`. When the next node to run
is `AskUser`, it sets `current_stage = "ask_user"`, saves a snapshot with the `AskUser`
node encoded by `NODE_REGISTRY` as pending, and returns with `outcome = None`.
`AskUser.run` does not execute in that call. The harness reads the question back with
`pending_question` and reports the run as `needs_input`.

## Failure modes
| What | Detected by | Caller sees |
| -- | -- | -- |
| Plan gate keeps revising | plan replan budget | `outcome = REJECTED` |
| Final outcome gate asks to revise | terminal evaluation boundary | `outcome = REJECTED`, no further plan or fit |
| Gate rejects | `Decision.REJECT` | `outcome = REJECTED` |
| Final answer gate does not accept | `persist` | `outcome = REJECTED` |
| No target, or ambiguous task | `frame_task` stage raises `NeedsInputError` | `outcome = None`, `current_stage = "ask_user"`, question in the pending node |
| A stage raises `StageError` or anything else | not caught by the graph | exception propagates; the harness records `FAILED` with the failure class (FR-023) and saves the snapshot |
| `ingest` needs input (choose a file in a Kaggle dataset) | `ingest` stage raises `NeedsInputError` | propagates; the harness reports `needs_input`, but no pending node is saved |

## Configuration
- `RunConfig.max_iterations` (default 3, 1 to 10): replan budget.
- Requires pydantic-graph 2.56 (the `GraphBuilder` API; pinned in `uv.lock`).

## Tests
`tests/unit/test_workflow_graph.py`, using an in-memory fake `RunStore` and fake stages
(no-ops, plus gates scripted to return given decisions):
- happy path visits `NODE_ORDER` in order and ends `COMPLETED` with a snapshot;
- each node calls its stage exactly once on the happy path;
- every event carries `run_id` and `schema_version`;
- transition events carry the stage being entered;
- missing target pauses before `ask_user`, saves the question as the pending node, and
  `pending_question` returns it; a finished run has no pending question;
- a plan gate that always revises ends `REJECTED` after `max_iterations` plans;
- a plan reject ends immediately;
- an outcome revise ends `REJECTED` without another plan or evaluation;
- an outcome reject ends without reaching `persist`;
- a final answer gate reject ends `REJECTED` at `persist`;
- a gate stage that returns no decision raises;
- every `REJECTED` path saves a final snapshot with that outcome;
- the rendered diagram contains every node.

`tests/unit/test_workflow_harness.py` runs the real stages: on `cars_small.csv`,
`--runner graph` and `--runner linear` give the same status, stages, results and final
answer.

## Known limitations
- Resume after `ask_user` is not implemented. It will rely on `GraphRun.override_next`
  and `GraphTaskRequest`, which are not top-level pydantic-graph exports and may change
  on upgrade (see spike 0001).
- Resume needs a decision on where the user's answer lives. The `frame_task` stage reads
  `config.target`, but `RunConfig` holds immutable user inputs; an answer stored anywhere
  else would make `frame_task` ask again on every resume.
- `build_graph` is annotated as bare `Graph`: mypy rejects `Graph[...]` type arguments
  with the installed pydantic-graph, so the run's types are not checked end to end.
- Stages are synchronous and run inside `async` node methods, so a long fit blocks the
  event loop. Fine for one run per process.
- The DataFrame, split and fitted models live in `RunContext`, not in the snapshot, so a
  resumed run has to run `ingest` and `profile` again.
- Snapshots are saved only on pause and at the end, not after each stage, so crash
  resume (FR-019) is not possible yet.

## Changelog
- 2026-11-26: final outcome revise is terminal; only pre-evaluation plan review can
  return to `plan` (ADR 0006)
- 2026-09-29: scaffold created
- 2026-10-14: purpose, requirements, planned interface, and spike diagram added
- 2026-10-25: skeleton graph with stub nodes, transitions table, replan budget, ask_user pause
- 2026-11-02: final snapshot on every terminal outcome; transition events use the stage entered; removed spike diagram
- 2026-11-17: `GraphDeps.run` added so nodes can call the harness's stage functions (Area E, #46 prep)
- 2026-11-21: nodes call their harness stages and route on the real gates; `GraphDeps.stages` replaces `plan_gate` / `result_gate`; the pause saves the `AskUser` node as pending; `pending_question` added (#46)
