"""Pydantic-graph state machine for one workflow run.

Owner: Area B (Isak).
Requirements: FR-017 (explicit nodes), FR-018 (transition events), FR-6.2 (ask_user),
FR-019 (pending node saved for resume), NFR-003 (route on typed decisions),
NFR-007 (bounded retries).

Each node records its transition, calls the harness stage with its name
(``workflow_harness.STAGES``), and routes on the result. Gate stages return a typed
``Decision``; the node routes on that alone, never on model text (NFR-003). Each
node's ``run`` return type is its list of legal next states (FR-017), and
pydantic-graph builds the edges from those hints.

Rules:
    * Nodes hold no ML logic. The work happens in the stage functions, which call
      ml_tools and Area A's gates.
    * Replan loops are bounded by RunConfig.max_iterations.
"""

from __future__ import annotations

import asyncio
from collections.abc import Mapping
from dataclasses import dataclass, field
from functools import cache
from typing import ClassVar

from pydantic_graph import BaseNode, End, EndMarker, Graph, GraphBuilder, GraphRunContext

from kaggle_ml_agent.agents.models import Decision, Event, RunOutcome, WorkflowState
from kaggle_ml_agent.agents.workflow_harness import STAGES, NeedsInputError, RunContext, Stage
from kaggle_ml_agent.memory.node_registry import NodeRegistry
from kaggle_ml_agent.memory.repository import RunStore

NODE_ORDER: tuple[str, ...] = (
    "ingest",
    "profile",
    "frame_task",
    "plan",
    "review_plan",
    "prepare_and_search",
    "evaluate",
    "review_result",
    "persist",
)


@dataclass
class GraphDeps:
    """Services the nodes use. Passed in per run and never saved in a snapshot.

    Attributes:
        store: Where events and snapshots go. Must be ``run.store``.
        run: The harness's context for this run. Stages read their inputs from it
            and write their results to it; ``run.state`` must be the state the
            graph runs on.
        stages: The function each node calls, by stage name. Defaults to the
            harness's ``STAGES``; tests pass fakes to script gate decisions.
    """

    store: RunStore
    run: RunContext
    stages: Mapping[str, Stage] = field(default_factory=lambda: dict(STAGES))


Ctx = GraphRunContext[WorkflowState, GraphDeps]


class WorkflowNode(BaseNode[WorkflowState, GraphDeps, WorkflowState]):
    """Base for every workflow node: a stable stage name and transition logging."""

    name: ClassVar[str]

    @classmethod
    @cache
    def get_node_id(cls: type[WorkflowNode]) -> str:
        """Use the snake_case stage name as the graph ID, so it matches NODE_ORDER."""
        return cls.name

    def enter(self: WorkflowNode, ctx: Ctx) -> None:
        """Record the move into this node as an Event and in the state history.

        ``current_stage`` is updated first, so the transition event's ``stage`` is the
        stage being entered, like every other event.
        """
        state = ctx.state
        previous = state.state_history[-1]["stage"] if state.state_history else None
        state.current_stage = self.name
        _emit(ctx, kind="transition", payload={"from": previous, "to": self.name})
        state.state_history.append({"stage": self.name, "iteration": state.current_iteration})

    def call_stage(self: WorkflowNode, ctx: Ctx) -> Decision | None:
        """Enter this node, then run the harness stage with the same name.

        Returns:
            The stage's ``Decision`` if it is a gate, otherwise None.
        """
        self.enter(ctx)
        return ctx.deps.stages[self.name](ctx.deps.run)

    def call_gate(self: WorkflowNode, ctx: Ctx) -> Decision:
        """Like ``call_stage``, for a stage that must return a ``Decision``.

        Raises:
            RuntimeError: If the stage returned no decision (a wiring bug).
        """
        decision = self.call_stage(ctx)
        if decision is None:
            raise RuntimeError(f"Stage {self.name!r} is a gate but returned no Decision")
        return decision


def _emit(ctx: Ctx, kind: str, payload: dict[str, object]) -> None:
    ctx.deps.store.append_event(
        Event(run_id=ctx.state.run_id, stage=ctx.state.current_stage, kind=kind, payload=payload)
    )


def _finish(state: WorkflowState, outcome: RunOutcome) -> End[WorkflowState]:
    state.outcome = outcome
    return End(state)


def _replan_or_reject(ctx: Ctx, decision: Decision) -> Plan | End[WorkflowState]:
    """Send the run back to ``plan``, or end it once the replan budget is spent (NFR-007).

    ``max_iterations`` counts plan attempts, so with the default of 3 the planner runs
    at most three times.
    """
    state = ctx.state
    # current_iteration starts at 0, so the attempt just finished is current_iteration + 1.
    out_of_budget = state.current_iteration + 1 >= state.config.max_iterations
    if decision is Decision.REJECT or out_of_budget:
        return _finish(state, RunOutcome.REJECTED)
    state.current_iteration += 1
    _emit(ctx, kind="retry", payload={"iteration": state.current_iteration})
    return Plan()


@dataclass
class Ingest(WorkflowNode):
    """Resolve and load the dataset (harness ``ingest``)."""

    name: ClassVar[str] = "ingest"

    async def run(self: Ingest, ctx: Ctx) -> Profile:
        """Run the stage, then go to ``profile``."""
        self.call_stage(ctx)
        return Profile()


@dataclass
class Profile(WorkflowNode):
    """Profile the dataset (harness ``profile``)."""

    name: ClassVar[str] = "profile"

    async def run(self: Profile, ctx: Ctx) -> FrameTask:
        """Run the stage, then go to ``frame_task``."""
        self.call_stage(ctx)
        return FrameTask()


@dataclass
class FrameTask(WorkflowNode):
    """Decide target and task type (harness ``frame_task``)."""

    name: ClassVar[str] = "frame_task"

    async def run(self: FrameTask, ctx: Ctx) -> AskUser | Plan:
        """Go to ``plan``, or to ``ask_user`` when the stage needs an answer (FR-6.2).

        The stage raises ``NeedsInputError`` when the target is missing or the task
        type is ambiguous. Its message becomes the question.
        """
        try:
            self.call_stage(ctx)
        except NeedsInputError as exc:
            return AskUser(question=str(exc))
        return Plan()


@dataclass
class AskUser(WorkflowNode):
    """Clarification point (FR-6.2).

    ``run_workflow`` pauses before this node runs and saves it as the pending node,
    question included. ``run`` only executes once a run is resumed with an answer,
    which is not implemented yet.

    Attributes:
        question: What to ask the user.
    """

    name: ClassVar[str] = "ask_user"
    question: str = ""

    async def run(self: AskUser, ctx: Ctx) -> FrameTask:
        """Go back to ``frame_task`` to re-check the answer."""
        self.enter(ctx)
        return FrameTask()


@dataclass
class Plan(WorkflowNode):
    """Produce an ExecutionPlan (harness ``plan``, Area A's planner)."""

    name: ClassVar[str] = "plan"

    async def run(self: Plan, ctx: Ctx) -> ReviewPlan:
        """Run the stage, then go to ``review_plan``."""
        if ctx.state.config.provider == "gemini":
            # The synchronous harness stage owns the live planner's event loop.
            await asyncio.to_thread(self.call_stage, ctx)
        else:
            self.call_stage(ctx)
        return ReviewPlan()


@dataclass
class ReviewPlan(WorkflowNode):
    """Plan and pre-execution gates (harness ``review_plan``). Routes on the Decision."""

    name: ClassVar[str] = "review_plan"

    async def run(self: ReviewPlan, ctx: Ctx) -> PrepareAndSearch | Plan | End[WorkflowState]:
        """Accept goes to ``prepare_and_search``; revise replans (bounded); reject ends."""
        decision = self.call_gate(ctx)
        if decision is Decision.ACCEPT:
            return PrepareAndSearch()
        return _replan_or_reject(ctx, decision)


@dataclass
class PrepareAndSearch(WorkflowNode):
    """Split, preprocess, and fit the plan's models (harness ``prepare_and_search``)."""

    name: ClassVar[str] = "prepare_and_search"

    async def run(self: PrepareAndSearch, ctx: Ctx) -> Evaluate:
        """Run the stage, then go to ``evaluate``."""
        self.call_stage(ctx)
        return Evaluate()


@dataclass
class Evaluate(WorkflowNode):
    """Score the CV winner and the baseline on the test set (harness ``evaluate``)."""

    name: ClassVar[str] = "evaluate"

    async def run(self: Evaluate, ctx: Ctx) -> ReviewResult:
        """Run the stage, then go to ``review_result``."""
        self.call_stage(ctx)
        return ReviewResult()


@dataclass
class ReviewResult(WorkflowNode):
    """Outcome gate (harness ``review_result``). Routes on the Decision (NFR-003)."""

    name: ClassVar[str] = "review_result"

    async def run(self: ReviewResult, ctx: Ctx) -> Persist | End[WorkflowState]:
        """Accept goes to ``persist``; every other final evaluation ends the run.

        The final test set is terminal evidence. Its metrics may determine whether
        the run is accepted, but can never trigger another plan or fit.
        """
        decision = self.call_gate(ctx)
        if decision is Decision.ACCEPT:
            return Persist()
        return _finish(ctx.state, RunOutcome.REJECTED)


@dataclass
class Persist(WorkflowNode):
    """Final answer gate and summary (harness ``persist``)."""

    name: ClassVar[str] = "persist"

    async def run(self: Persist, ctx: Ctx) -> End[WorkflowState]:
        """End completed if the final answer gate accepts, otherwise rejected."""
        decision = self.call_gate(ctx)
        outcome = RunOutcome.COMPLETED if decision is Decision.ACCEPT else RunOutcome.REJECTED
        return _finish(ctx.state, outcome)


_NODES: tuple[type[WorkflowNode], ...] = (
    Ingest,
    Profile,
    FrameTask,
    AskUser,
    Plan,
    ReviewPlan,
    PrepareAndSearch,
    Evaluate,
    ReviewResult,
    Persist,
)

NODE_REGISTRY: NodeRegistry[WorkflowNode] = NodeRegistry(_NODES)


def build_graph() -> Graph:
    """Build the workflow graph. Edges come from each node's ``run`` return type.

    Returns:
        A graph that starts at ``ingest`` and returns the final WorkflowState.
    """
    g = GraphBuilder(
        state_type=WorkflowState,
        deps_type=GraphDeps,
        input_type=Ingest,
        output_type=WorkflowState,
    )
    g.add(g.edge_from(g.start_node).to(Ingest), *(g.node(node) for node in _NODES))
    return g.build()


def render_graph() -> str:
    """Return the graph as a Mermaid state diagram, for the component doc."""
    return build_graph().render()


async def run_workflow(state: WorkflowState, deps: GraphDeps) -> WorkflowState:
    """Run the graph from ``ingest`` until it ends or needs the user.

    The run pauses before ``ask_user`` executes: it sets ``current_stage`` to
    ``"ask_user"``, saves a snapshot with the ``AskUser`` node as pending (encoded with
    ``NODE_REGISTRY``, so the question is on disk), and returns with ``outcome`` still
    ``None``. Otherwise it saves one final snapshot when the graph ends. A stage error
    propagates to the caller without a snapshot; the harness saves one.

    Args:
        state: Fresh state for this run, the same object as ``deps.run.state``.
            Updated in place.
        deps: Services for the nodes.

    Returns:
        The same state. ``outcome`` is set if the run ended, ``None`` if it paused.
    """
    graph = build_graph()
    async with graph.iter(state=state, deps=deps, inputs=Ingest()) as run:
        async for step in run:
            # The end marker carries the final state, which is the same object as `state`.
            if isinstance(step, EndMarker):
                continue
            # Each step is the set of nodes about to run. Stop before AskUser runs, so its
            # question is saved on disk instead of lost when this function returns.
            paused = [task.inputs for task in step if isinstance(task.inputs, AskUser)]
            if paused:
                state.current_stage = AskUser.name
                deps.store.save_snapshot(state, pending=NODE_REGISTRY.encode_pending(paused))
                return state
    deps.store.save_snapshot(state)
    return state


def run_workflow_sync(state: WorkflowState, deps: GraphDeps) -> WorkflowState:
    """Run ``run_workflow`` from synchronous code such as the CLI harness."""
    return asyncio.run(run_workflow(state, deps))


def pending_question(store: RunStore, run_id: str) -> str | None:
    """Return the question a paused run is waiting on, from its latest snapshot.

    Args:
        store: The run store.
        run_id: Id of the run.

    Returns:
        The ``AskUser`` node's question, or None if the run is not paused there.
    """
    for node in NODE_REGISTRY.decode_pending(store.load_pending(run_id)):
        if isinstance(node, AskUser):
            return node.question
    return None
