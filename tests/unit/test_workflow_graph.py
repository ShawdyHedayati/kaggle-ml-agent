from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from kaggle_ml_agent.agents.models import Decision, Event, RunConfig, RunOutcome, WorkflowState
from kaggle_ml_agent.agents.workflow_graph import (
    NODE_ORDER,
    GraphDeps,
    pending_question,
    render_graph,
    resume_workflow_sync,
    run_workflow_sync,
)
from kaggle_ml_agent.agents.workflow_harness import NeedsInputError, RunContext


class InMemoryStore:
    """Fake RunStore: keeps everything in lists."""

    def __init__(self):
        self.events: list[Event] = []
        self.snapshots: list[WorkflowState] = []
        self.pending: list[list[dict[str, Any]]] = []

    def append_event(self, event: Event) -> None:
        self.events.append(event)

    def save_snapshot(self, state: WorkflowState, pending=None) -> None:
        self.snapshots.append(state.model_copy(deep=True))
        self.pending.append(pending or [])

    def load_snapshot(self, run_id: str) -> WorkflowState | None:
        matches = [s for s in self.snapshots if s.run_id == run_id]
        return matches[-1] if matches else None

    def load_pending(self, run_id: str) -> list[dict[str, Any]]:
        return self.pending[-1] if self.pending else []

    def stages(self) -> list[str]:
        return [e.payload["to"] for e in self.events if e.kind == "transition"]


def scripted(*decisions: Decision):
    """Gate stage that returns the given decisions in order, then keeps returning the last."""
    it: Iterator[Decision] = iter(decisions)
    last = decisions[-1]

    def gate(run: RunContext) -> Decision:
        return next(it, last)

    return gate


def fake_frame_task(run: RunContext) -> None:
    """Like the harness stage: asks for the target when there isn't one."""
    if run.config.target is None:
        raise NeedsInputError("Which column is the target?")


def start(target: str | None = "price", max_iterations: int = 3, **stages):
    """Run the graph with no-op stages, gates that accept, and any overrides.

    Returns:
        The final state and the store.
    """
    config = RunConfig(dataset="cars_small.csv", target=target, max_iterations=max_iterations)
    state = WorkflowState(config=config)
    store = InMemoryStore()
    run = RunContext(store=store, state=state, run_dir=Path("unused"), cache=Path("unused"))
    fakes = {name: (lambda run: None) for name in NODE_ORDER}
    fakes |= {
        "frame_task": fake_frame_task,
        "review_plan": scripted(Decision.ACCEPT),
        "review_result": scripted(Decision.ACCEPT),
        "persist": scripted(Decision.ACCEPT),
    }
    deps = GraphDeps(store=store, run=run, stages=fakes | stages)
    return run_workflow_sync(state, deps), store


def resume(state, store, **answer):
    """Resume a paused run the way the harness does: answer in the config, fresh context."""
    state.config = state.config.model_copy(update=answer)
    run = RunContext(store=store, state=state, run_dir=Path("unused"), cache=Path("unused"))
    fakes = {name: (lambda run: None) for name in NODE_ORDER}
    fakes |= {
        "frame_task": fake_frame_task,
        "review_plan": scripted(Decision.ACCEPT),
        "review_result": scripted(Decision.ACCEPT),
        "persist": scripted(Decision.ACCEPT),
    }
    return resume_workflow_sync(state, GraphDeps(store=store, run=run, stages=fakes))


def test_happy_path_visits_every_stage_in_order():
    state, store = start()

    assert state.outcome is RunOutcome.COMPLETED
    assert tuple(store.stages()) == NODE_ORDER
    assert len(store.snapshots) == 1
    assert store.snapshots[-1].outcome is RunOutcome.COMPLETED


def test_each_node_calls_its_stage_once():
    calls: list[str] = []

    def record(name):
        return lambda run: calls.append(name)

    gates = {"review_plan", "review_result", "persist"}
    recorders = {name: record(name) for name in NODE_ORDER if name not in gates}
    start(**recorders)

    assert calls == [name for name in NODE_ORDER if name not in gates]


def test_events_carry_run_identity():
    state, store = start()

    assert store.events
    assert all(e.run_id == state.run_id and e.schema_version for e in store.events)


def test_transition_events_use_the_stage_entered():
    _, store = start()

    transitions = [e for e in store.events if e.kind == "transition"]
    assert all(e.stage == e.payload["to"] for e in transitions)
    assert transitions[0].payload["from"] is None


def test_missing_target_pauses_before_ask_user():
    state, store = start(target=None)

    assert state.outcome is None
    assert state.current_stage == "ask_user"
    assert store.stages() == ["ingest", "profile", "frame_task"]
    assert store.snapshots[-1].current_stage == "ask_user"


def test_pause_saves_the_question_as_pending():
    state, store = start(target=None)

    assert store.pending[-1] == [
        {"node": "ask_user", "fields": {"question": "Which column is the target?"}}
    ]
    assert pending_question(store, state.run_id) == "Which column is the target?"


def test_no_pending_question_when_the_run_ends():
    state, store = start()

    assert pending_question(store, state.run_id) is None


def test_plan_revisions_are_bounded():
    state, store = start(max_iterations=3, review_plan=scripted(Decision.REVISE))

    assert state.outcome is RunOutcome.REJECTED
    assert store.stages().count("plan") == 3
    assert "prepare_and_search" not in store.stages()
    assert store.snapshots[-1].outcome is RunOutcome.REJECTED


def test_plan_reject_ends_immediately():
    state, store = start(review_plan=scripted(Decision.REJECT))

    assert state.outcome is RunOutcome.REJECTED
    assert store.stages().count("plan") == 1
    assert store.snapshots[-1].outcome is RunOutcome.REJECTED


def test_result_revise_is_terminal_after_final_evaluation():
    state, store = start(review_result=scripted(Decision.REVISE, Decision.ACCEPT))

    assert state.outcome is RunOutcome.REJECTED
    assert state.current_iteration == 0
    assert store.stages().count("evaluate") == 1
    assert [e.kind for e in store.events].count("retry") == 0


def test_result_revisions_are_bounded():
    state, store = start(max_iterations=3, review_result=scripted(Decision.REVISE))

    assert state.outcome is RunOutcome.REJECTED
    assert store.stages().count("evaluate") == 1
    assert "persist" not in store.stages()
    assert store.snapshots[-1].outcome is RunOutcome.REJECTED


def test_result_reject_ends_without_persist():
    state, store = start(review_result=scripted(Decision.REJECT))

    assert state.outcome is RunOutcome.REJECTED
    assert store.stages()[-1] == "review_result"
    assert "persist" not in store.stages()
    assert store.snapshots[-1].outcome is RunOutcome.REJECTED


def test_final_answer_gate_reject_ends_rejected():
    state, store = start(persist=scripted(Decision.REJECT))

    assert state.outcome is RunOutcome.REJECTED
    assert store.stages()[-1] == "persist"


def test_gate_without_a_decision_is_a_wiring_error():
    with pytest.raises(RuntimeError, match="review_plan"):
        start(review_plan=lambda run: None)


def test_resume_with_the_answer_runs_from_ingest_and_completes():
    paused, store = start(target=None)

    state = resume(paused, store, target="price")

    assert state.outcome is RunOutcome.COMPLETED
    first = ["ingest", "profile", "frame_task"]
    assert store.stages() == [*first, "ask_user", *NODE_ORDER]
    assert store.pending[-1] == []
    assert pending_question(store, state.run_id) is None


def test_resume_transition_comes_from_the_paused_stage():
    paused, store = start(target=None)

    resume(paused, store, target="price")

    ask = next(e for e in store.events if e.kind == "transition" and e.payload["to"] == "ask_user")
    assert ask.payload["from"] == "frame_task"


def test_resume_without_a_usable_answer_pauses_again():
    paused, store = start(target=None)

    state = resume(paused, store)

    assert state.outcome is None
    assert state.current_stage == "ask_user"
    assert pending_question(store, state.run_id) == "Which column is the target?"
    assert store.stages().count("frame_task") == 2


def test_resume_refuses_a_run_that_is_not_paused():
    state, store = start()

    with pytest.raises(ValueError, match="not paused at ask_user"):
        resume(state, store, target="price")


def test_render_shows_every_node():
    diagram = render_graph()
    for name in (*NODE_ORDER, "ask_user"):
        assert name in diagram
    assert "ask_user --> ingest" in diagram
