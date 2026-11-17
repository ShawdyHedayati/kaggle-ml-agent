from collections.abc import Iterator

from kaggle_ml_agent.agents.models import Decision, Event, RunConfig, RunOutcome, WorkflowState
from kaggle_ml_agent.agents.workflow_graph import (
    NODE_ORDER,
    GraphDeps,
    render_graph,
    run_workflow_sync,
)


class InMemoryStore:
    """Fake RunStore: keeps everything in lists."""

    def __init__(self):
        self.events: list[Event] = []
        self.snapshots: list[WorkflowState] = []

    def append_event(self, event: Event) -> None:
        self.events.append(event)

    def save_snapshot(self, state: WorkflowState) -> None:
        self.snapshots.append(state.model_copy(deep=True))

    def load_snapshot(self, run_id: str) -> WorkflowState | None:
        matches = [s for s in self.snapshots if s.run_id == run_id]
        return matches[-1] if matches else None

    def stages(self) -> list[str]:
        return [e.payload["to"] for e in self.events if e.kind == "transition"]


def scripted(*decisions: Decision):
    """Gate that returns the given decisions in order, then keeps returning the last."""
    it: Iterator[Decision] = iter(decisions)
    last = decisions[-1]

    def gate(state: WorkflowState) -> Decision:
        return next(it, last)

    return gate


def make_state(target: str | None = "price", max_iterations: int = 3) -> WorkflowState:
    config = RunConfig(dataset="cars_small.csv", target=target, max_iterations=max_iterations)
    return WorkflowState(config=config)


def test_happy_path_visits_every_stage_in_order():
    store = InMemoryStore()
    state = run_workflow_sync(make_state(), GraphDeps(store=store))

    assert state.outcome is RunOutcome.COMPLETED
    assert tuple(store.stages()) == NODE_ORDER
    assert len(store.snapshots) == 1
    assert store.snapshots[-1].outcome is RunOutcome.COMPLETED


def test_events_carry_run_identity():
    store = InMemoryStore()
    state = run_workflow_sync(make_state(), GraphDeps(store=store))

    assert store.events
    assert all(e.run_id == state.run_id and e.schema_version for e in store.events)


def test_transition_events_use_the_stage_entered():
    store = InMemoryStore()
    run_workflow_sync(make_state(), GraphDeps(store=store))

    transitions = [e for e in store.events if e.kind == "transition"]
    assert all(e.stage == e.payload["to"] for e in transitions)
    assert transitions[0].payload["from"] is None


def test_missing_target_pauses_before_ask_user():
    store = InMemoryStore()
    state = run_workflow_sync(make_state(target=None), GraphDeps(store=store))

    assert state.outcome is None
    assert state.current_stage == "ask_user"
    assert store.stages() == ["ingest", "profile", "frame_task"]
    assert store.snapshots[-1].current_stage == "ask_user"


def test_plan_revisions_are_bounded():
    store = InMemoryStore()
    deps = GraphDeps(store=store, plan_gate=scripted(Decision.REVISE))
    state = run_workflow_sync(make_state(max_iterations=3), deps)

    assert state.outcome is RunOutcome.REJECTED
    assert store.stages().count("plan") == 3
    assert "prepare_and_search" not in store.stages()
    assert store.snapshots[-1].outcome is RunOutcome.REJECTED


def test_plan_reject_ends_immediately():
    store = InMemoryStore()
    deps = GraphDeps(store=store, plan_gate=scripted(Decision.REJECT))
    state = run_workflow_sync(make_state(), deps)

    assert state.outcome is RunOutcome.REJECTED
    assert store.stages().count("plan") == 1
    assert store.snapshots[-1].outcome is RunOutcome.REJECTED


def test_result_revise_replans_then_completes():
    store = InMemoryStore()
    deps = GraphDeps(store=store, result_gate=scripted(Decision.REVISE, Decision.ACCEPT))
    state = run_workflow_sync(make_state(), deps)

    assert state.outcome is RunOutcome.COMPLETED
    assert state.current_iteration == 1
    assert store.stages().count("evaluate") == 2
    assert [e.kind for e in store.events].count("retry") == 1


def test_render_shows_every_node():
    diagram = render_graph()
    for name in (*NODE_ORDER, "ask_user"):
        assert name in diagram


def test_result_revisions_are_bounded():
    store = InMemoryStore()
    deps = GraphDeps(store=store, result_gate=scripted(Decision.REVISE))
    state = run_workflow_sync(make_state(max_iterations=3), deps)

    assert state.outcome is RunOutcome.REJECTED
    assert store.stages().count("evaluate") == 3
    assert "persist" not in store.stages()
    assert store.snapshots[-1].outcome is RunOutcome.REJECTED


def test_result_reject_ends_without_persist():
    store = InMemoryStore()
    deps = GraphDeps(store=store, result_gate=scripted(Decision.REJECT))
    state = run_workflow_sync(make_state(), deps)

    assert state.outcome is RunOutcome.REJECTED
    assert store.stages()[-1] == "review_result"
    assert "persist" not in store.stages()
    assert store.snapshots[-1].outcome is RunOutcome.REJECTED
