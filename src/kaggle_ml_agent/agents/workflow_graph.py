"""Pydantic-graph state machine for one workflow run.

Owner: Area B (Isak).
Requirements: FR-017 (explicit nodes), FR-018 (transition events), FR-6.2 (ask_user),
NFR-007 (bounded retries).

Sprint 1 skeleton. Every node is a stub: it records a transition and routes to the
next node, but does not call ml_tools or the real supervisor gates yet. The routing
is real: each node's ``run`` return type is its list of legal next states (FR-017),
and pydantic-graph builds the edges from those hints.

Rules:
    * Nodes call deterministic functions from ml_tools; they never hold ML logic.
    * Replan loops are bounded by RunConfig.max_iterations.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from dataclasses import dataclass
from functools import cache
from typing import TYPE_CHECKING, ClassVar

from pydantic_graph import BaseNode, End, EndMarker, Graph, GraphBuilder, GraphRunContext

from kaggle_ml_agent.agents.models import Decision, Event, RunOutcome, WorkflowState
from kaggle_ml_agent.memory.repository import RunStore

if TYPE_CHECKING:
    # Annotation only: the harness imports this module to run the graph.
    from kaggle_ml_agent.agents.workflow_harness import RunContext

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

Gate = Callable[[WorkflowState], Decision]


def _always_accept(state: WorkflowState) -> Decision:
    """Stand-in gate that accepts everything."""
    return Decision.ACCEPT


@dataclass
class GraphDeps:
    """Services the nodes use. Passed in per run and never saved in a snapshot.

    Attributes:
        store: Where events and snapshots go (Area D's RunStore protocol).
        plan_gate: Stand-in for the plan gate until Area A's ``review_plan`` is wired in.
        result_gate: Stand-in for the outcome gate until Area A writes it.
        run: The harness's context for this run, when the CLI starts it. Nodes call
            the stage with their name from `workflow_harness` with it, for example
            `workflow_harness.profile(ctx.deps.run)` (#46). None in the graph's own
            unit tests.
    """

    store: RunStore
    plan_gate: Gate = _always_accept
    result_gate: Gate = _always_accept
    run: RunContext | None = None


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
    out_of_budget = state.current_iteration + 1 >= state.config.max_iterations
    if decision is Decision.REJECT or out_of_budget:
        return _finish(state, RunOutcome.REJECTED)
    state.current_iteration += 1
    _emit(ctx, kind="retry", payload={"iteration": state.current_iteration})
    return Plan()


@dataclass
class Ingest(WorkflowNode):
    """Load the dataset. Stub; Sprint 2 calls ml_tools ``load_csv``."""

    name: ClassVar[str] = "ingest"

    async def run(self: Ingest, ctx: Ctx) -> Profile:
        """Go to ``profile``."""
        self.enter(ctx)
        return Profile()


@dataclass
class Profile(WorkflowNode):
    """Profile the dataset. Stub; Sprint 2 calls ml_tools ``profile_dataset``."""

    name: ClassVar[str] = "profile"

    async def run(self: Profile, ctx: Ctx) -> FrameTask:
        """Go to ``frame_task``."""
        self.enter(ctx)
        return FrameTask()


@dataclass
class FrameTask(WorkflowNode):
    """Decide target and task type. Stub; Sprint 2 calls ml_tools ``infer_task``."""

    name: ClassVar[str] = "frame_task"

    async def run(self: FrameTask, ctx: Ctx) -> AskUser | Plan:
        """Go to ``ask_user`` when no target was given, otherwise to ``plan`` (FR-6.2)."""
        self.enter(ctx)
        if ctx.state.config.target is None:
            return AskUser(question="Which column is the target?")
        return Plan()


@dataclass
class AskUser(WorkflowNode):
    """Clarification point (FR-6.2).

    ``run_workflow`` pauses before this node runs, so ``run`` only executes once a
    run is resumed with an answer. Resume is not implemented yet.

    Attributes:
        question: What to ask the user. Not persisted yet: the snapshot holds only
            ``WorkflowState``, which has no field for it (planned for Sprint 2).
    """

    name: ClassVar[str] = "ask_user"
    question: str = ""

    async def run(self: AskUser, ctx: Ctx) -> FrameTask:
        """Go back to ``frame_task`` to re-check the answer."""
        self.enter(ctx)
        return FrameTask()


@dataclass
class Plan(WorkflowNode):
    """Produce an ExecutionPlan. Stub; Sprint 2 calls Area A ``generate_plan``."""

    name: ClassVar[str] = "plan"

    async def run(self: Plan, ctx: Ctx) -> ReviewPlan:
        """Go to ``review_plan``."""
        self.enter(ctx)
        return ReviewPlan()


@dataclass
class ReviewPlan(WorkflowNode):
    """Plan gate. Routes only on the typed Decision, never on LLM text (NFR-003)."""

    name: ClassVar[str] = "review_plan"

    async def run(self: ReviewPlan, ctx: Ctx) -> PrepareAndSearch | Plan | End[WorkflowState]:
        """Accept goes to ``prepare_and_search``; revise replans (bounded); reject ends."""
        self.enter(ctx)
        decision = ctx.deps.plan_gate(ctx.state)
        _emit(ctx, kind="review", payload={"gate": "plan", "decision": decision.value})
        if decision is Decision.ACCEPT:
            return PrepareAndSearch()
        return _replan_or_reject(ctx, decision)


@dataclass
class PrepareAndSearch(WorkflowNode):
    """Split, preprocess, and search models. Stub; Sprint 2 calls ml_tools."""

    name: ClassVar[str] = "prepare_and_search"

    async def run(self: PrepareAndSearch, ctx: Ctx) -> Evaluate:
        """Go to ``evaluate``."""
        self.enter(ctx)
        return Evaluate()


@dataclass
class Evaluate(WorkflowNode):
    """Score the best model on the test set. Stub; Sprint 2 calls ml_tools ``evaluate``."""

    name: ClassVar[str] = "evaluate"

    async def run(self: Evaluate, ctx: Ctx) -> ReviewResult:
        """Go to ``review_result``."""
        self.enter(ctx)
        return ReviewResult()


@dataclass
class ReviewResult(WorkflowNode):
    """Outcome gate. Routes only on the typed Decision (NFR-003)."""

    name: ClassVar[str] = "review_result"

    async def run(self: ReviewResult, ctx: Ctx) -> Persist | Plan | End[WorkflowState]:
        """Accept goes to ``persist``; revise replans (bounded); reject ends."""
        self.enter(ctx)
        decision = ctx.deps.result_gate(ctx.state)
        _emit(ctx, kind="review", payload={"gate": "outcome", "decision": decision.value})
        if decision is Decision.ACCEPT:
            return Persist()
        return _replan_or_reject(ctx, decision)


@dataclass
class Persist(WorkflowNode):
    """Mark the run completed. ``run_workflow`` saves the final snapshot."""

    name: ClassVar[str] = "persist"

    async def run(self: Persist, ctx: Ctx) -> End[WorkflowState]:
        """End the run as completed."""
        self.enter(ctx)
        return _finish(ctx.state, RunOutcome.COMPLETED)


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

    The run pauses before ``ask_user`` executes: it saves a snapshot, sets
    ``current_stage`` to ``"ask_user"``, and returns with ``outcome`` still ``None``.
    Otherwise it saves one final snapshot when the graph ends, so every terminal
    outcome (completed or rejected) is on disk.

    Args:
        state: Fresh state for this run. Updated in place.
        deps: Services for the nodes.

    Returns:
        The same state. ``outcome`` is set if the run ended, ``None`` if it paused.
    """
    graph = build_graph()
    async with graph.iter(state=state, deps=deps, inputs=Ingest()) as run:
        async for step in run:
            if isinstance(step, EndMarker):
                continue
            if any(isinstance(task.inputs, AskUser) for task in step):
                state.current_stage = AskUser.name
                deps.store.save_snapshot(state)
                return state
    deps.store.save_snapshot(state)
    return state


def run_workflow_sync(state: WorkflowState, deps: GraphDeps) -> WorkflowState:
    """Run ``run_workflow`` from synchronous code such as the CLI harness."""
    return asyncio.run(run_workflow(state, deps))
