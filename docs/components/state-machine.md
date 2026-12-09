# Pydantic-Graph State Machine

- Owner: Area B (Isak)
- Status: Wired. Every node calls its harness stage and routes on the stage's typed
  `Decision`; `--runner graph` matches `--runner linear` on the bundled fixture.
  A run paused at `ask_user` resumes from its saved pending node once the user answers.
  Resuming after a crash is not implemented. The CLI still defaults to `--runner linear`.
- Requirements: FR-017 (explicit nodes), FR-018 (transition events), FR-019 (resume),
  FR-6.2 (ask_user), NFR-007 (bounded retries), NFR-003 (LLM cannot bypass a gate)

## Purpose
Orchestrates one run of the workflow as an explicit pydantic-graph state machine.
It defines the nine workflow nodes (`ingest` through `persist`), the legal
transitions between them, and the bounded retry/replan loops. It also pauses the run
for `ask_user` when the target or task is ambiguous, and resumes it from that node
once the user answers.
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
| `build_graph` | `build_graph() -> Graph` | Builds the graph with `GraphBuilder`. The start edge goes to a decision: `Ingest` for a new run, `AskUser` for a resumed one. The other edges come from return hints. |
| `render_graph` | `render_graph() -> str` | Mermaid diagram of the real graph (used below). |
| `run_workflow` | `async run_workflow(state: WorkflowState, deps: GraphDeps) -> WorkflowState` | Runs from `ingest` until the graph ends or pauses before `ask_user`. Updates `state` in place, saves a snapshot on pause (with the pending node) and once when the run ends, and returns it. |
| `run_workflow_sync` | `run_workflow_sync(state: WorkflowState, deps: GraphDeps) -> WorkflowState` | `asyncio.run` wrapper for synchronous callers such as the harness. |
| `pending_question` | `pending_question(store: RunStore, run_id: str) -> str \| None` | The question a paused run is waiting on, decoded from the latest snapshot's pending node. `None` if the run is not paused at `ask_user`. |
| `resume_workflow` | `async resume_workflow(state: WorkflowState, deps: GraphDeps) -> WorkflowState` | Continues a run paused at `ask_user`. `state` is the paused snapshot with the user's answer already in `state.config`. Decodes the pending node from `deps.store`, runs it, and carries on like `run_workflow`. Raises `ValueError` if the run has an outcome or its pending node isn't a single `AskUser`. |
| `resume_workflow_sync` | `resume_workflow_sync(state: WorkflowState, deps: GraphDeps) -> WorkflowState` | `asyncio.run` wrapper for the harness. |
| `ask_user_pending` | `ask_user_pending(question: str) -> list[dict[str, Any]]` | The pending list for an `AskUser` node with this question, encoded by `NODE_REGISTRY`. The harness uses it so a linear-runner pause saves the same pending node as a graph pause. |

## Inputs and outputs
- Consumes: `WorkflowState` (with its `RunConfig`), `GraphDeps`. On resume, also the
  pending node from `RunStore.load_pending`.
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
| `ask_user` | `ingest` | nothing; the run pauses before it executes, and the node runs only on resume | always goes back to `ingest` (see Resuming after ask_user) |
| `plan` | `review_plan` | `plan`: A `profile_input_from`, `generate_plan` | |
| `review_plan` | `prepare_and_search` (accept), `plan` (revise, bounded), end `REJECTED` | `review_plan`: A `review_plan` + `review_pre_execution` | the stricter of the two `Decision`s |
| `prepare_and_search` | `evaluate` | `prepare_and_search`: C `split_data`, `build_preprocessor`, `search_and_fit` | |
| `evaluate` | `review_result` | `evaluate`: C `evaluate` | |
| `review_result` | `persist` (accept), end `REJECTED` (reject) | `review_result`: A `review_outcome` | terminal decision; final test evidence cannot replan |
| `persist` | end `COMPLETED` (accept), end `REJECTED` | `persist`: A `offline_summary`, `review_final_answer` | `Decision` |

A gate stage that returns no `Decision` is a wiring bug and raises `RuntimeError`.

### Diagram
Output of `render_graph()`. The `decision` states are where a node has more than one
legal next state. Labels were added by hand, and the decisions were renamed so the
start decision is `decision_0`.

```mermaid
stateDiagram-v2
  state decision_0 <<choice>>
  state decision <<choice>>
  state decision_2 <<choice>>
  state decision_3 <<choice>>

  [*] --> decision_0
  decision_0 --> ingest: new run
  decision_0 --> ask_user: resumed run
  ask_user --> ingest
  ingest --> profile
  profile --> frame_task
  frame_task --> decision
  decision --> ask_user: needs input
  decision --> plan: target and task known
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

The linear runner has no graph, so when its `frame_task` stage asks, the harness saves
the same pending node itself (`ask_user_pending`). A run paused by either runner can be
resumed by either runner.

### Resuming after ask_user
Only a run paused at `ask_user` can be resumed. Resuming after a crash is out of scope.

1. The harness loads the paused snapshot and checks that `pending_question` finds a
   question there.
2. The answer goes in `state.config`: the user reruns the same command with `--target`
   or `--task`, and the harness copies those two fields over the saved config. Every
   other flag must match the paused run. `frame_task` reads `config.target` and
   `config.task` like on any run, so it does not ask again. `agents/models.py` is
   unchanged: the answer is the same kind of user input as the flag.
3. `resume_workflow` decodes the pending `AskUser` with `NODE_REGISTRY` and starts the
   graph at it. `AskUser.run` records the `frame_task -> ask_user` transition and goes
   to `ingest`.
4. The run then continues like a new one. It can end, or pause again if the answer
   doesn't settle the question, for example a target that also needs `--task`.

`ask_user` goes back to `ingest`, not to `frame_task`, for two reasons. The target
decides which rows are held out for the final test before `profile` reads any data
(ADR 0006), so `profile` has to run again with the answer. And the DataFrame isn't in
the snapshot, so a new process has to load it again anyway. The paused run's
`state_history` is kept, so a resumed run's history is
`ingest, profile, frame_task, ask_user, ingest, profile, frame_task, plan, ...`.

This does not use `GraphRun.override_next` or `GraphTaskRequest` (spike 0001). Starting
`graph.iter` with the decoded node as its input is public API.

## Failure modes
| What | Detected by | Caller sees |
| -- | -- | -- |
| Plan gate keeps revising | plan replan budget | `outcome = REJECTED` |
| Final outcome gate asks to revise | terminal evaluation boundary | `outcome = REJECTED`, no further plan or fit |
| Gate rejects | `Decision.REJECT` | `outcome = REJECTED` |
| Final answer gate does not accept | `persist` | `outcome = REJECTED` |
| No target, or ambiguous task | `frame_task` stage raises `NeedsInputError` | `outcome = None`, `current_stage = "ask_user"`, question in the pending node |
| A stage raises `StageError` or anything else | not caught by the graph | exception propagates; the harness records `FAILED` with the failure class (FR-023) and saves the snapshot |
| `ingest` needs input (choose a file in a Kaggle dataset) | `ingest` stage raises `NeedsInputError` | propagates; the harness reports `needs_input`, but no pending node is saved, so the run can't be resumed (the answer is a new `--dataset`) |
| `resume_workflow` on a run that isn't paused at `ask_user` | outcome set, or pending node is not one `AskUser` | `ValueError`; nothing runs |
| The answer doesn't settle the question | `frame_task` raises `NeedsInputError` again | pauses at `ask_user` again with the new question |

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
- resuming with the answer records `frame_task -> ask_user`, runs from `ingest`, ends
  `COMPLETED`, and clears the pending node;
- resuming without a usable answer pauses at `ask_user` again;
- `resume_workflow` refuses a run that is not paused;
- the rendered diagram contains every node and the `ask_user --> ingest` edge.

`tests/unit/test_workflow_harness.py` runs the real stages: on `cars_small.csv`,
`--runner graph` and `--runner linear` give the same status, stages, results and final
answer.
It also pauses and resumes real runs on both runners: the pause saves the question as
the pending node, `--target` resumes it to `completed` with the same results as a fresh
run, both runners give the same resumed stages, and a run whose answer doesn't settle
the question pauses again.

## Known limitations
- Only a pause at `ask_user` resumes. A crash mid-run, or a pause in `ingest`, can't be
  resumed.
- A resume repeats `ingest` and `profile`. That is required for the target to decide the
  split (ADR 0006), but it does mean the dataset is read twice.
- `build_graph` is annotated as bare `Graph`: mypy rejects `Graph[...]` type arguments
  with the installed pydantic-graph, so the run's types are not checked end to end.
- Stages are synchronous and run inside `async` node methods, so a long fit blocks the
  event loop. Fine for one run per process.
- Snapshots are saved only on pause and at the end, not after each stage, so resuming
  after a crash (FR-019) is not possible yet.

## Changelog
- 2026-11-26: final outcome revise is terminal; only pre-evaluation plan review can
  return to `plan` (ADR 0006)
- 2026-09-29: scaffold created
- 2026-10-14: purpose, requirements, planned interface, and spike diagram added
- 2026-10-25: skeleton graph with stub nodes, transitions table, replan budget, ask_user pause
- 2026-11-02: final snapshot on every terminal outcome; transition events use the stage entered; removed spike diagram
- 2026-11-17: `GraphDeps.run` added so nodes can call the harness's stage functions (Area E, #46 prep)
- 2026-11-21: nodes call their harness stages and route on the real gates; `GraphDeps.stages` replaces `plan_gate` / `result_gate`; the pause saves the `AskUser` node as pending; `pending_question` added (#46)
- 2026-12-08: resume after `ask_user`: `resume_workflow`, `ask_user_pending`, a start decision so the graph can begin at `ask_user`, and `ask_user` now goes to `ingest` instead of `frame_task`
