import pytest

from kaggle_ml_agent.agents.models import Decision, Event, SupervisorReview
from kaggle_ml_agent.memory.compaction import (
    TOKEN_BUDGET,
    CompactionError,
    compact,
    compact_run,
    estimate_tokens,
    log_tokens,
    over_budget,
    past_reviews,
)
from kaggle_ml_agent.memory.jsonl_memory import COMPACTION_FILE, EVENTS_FILE, JsonlRunStore
from kaggle_ml_agent.memory.repository import StoredEvent

REVISE = SupervisorReview(
    gate="plan",
    decision=Decision.REVISE,
    evidence=["CV is not stratified"],
    recommendations=["use StratifiedKFold"],
)
ACCEPT = SupervisorReview(gate="plan", decision=Decision.ACCEPT, evidence=["plan ok"])


def _ev(kind, payload, stage="plan", run_id="r1"):
    return Event(run_id=run_id, stage=stage, kind=kind, payload=payload)


def _run_events():
    """A short run shaped like the harness's log."""
    return [
        _ev("transition", {"from": None, "to": "ingest"}, stage="ingest"),
        _ev("artifact", {"file": "manifest.json", "sha256": "abc123"}, stage="ingest"),
        _ev("transition", {"from": "ingest", "to": "plan"}),
        _ev("tool_call", {"tool": "generate_plan", "plan": {"baseline": "ridge"}}),
        _ev("review", REVISE.model_dump(mode="json")),
        _ev("retry", {"iteration": 1}),
        _ev("review", ACCEPT.model_dump(mode="json")),
        _ev("warning", {"estimator": "svc", "reason": "did not converge"}),
        _ev("artifact", {"files": ["summary.json", "report.md"]}),
    ]


def _stored(events, start=0):
    return [StoredEvent(seq, e) for seq, e in enumerate(events, start=start)]


@pytest.fixture
def store(tmp_path):
    with JsonlRunStore(tmp_path) as s:
        s.create_run("r1")
        yield s


def _fill(store, events):
    for e in events:
        store.append_event(e)


def test_estimate_tokens_rounds_up():
    assert estimate_tokens("") == 0
    assert estimate_tokens("abcd") == 1
    assert estimate_tokens("abcde") == 2


def test_log_tokens_and_over_budget():
    events = _stored(_run_events())
    assert log_tokens(events) == sum(estimate_tokens(s.event.model_dump_json()) for s in events)
    assert not over_budget(events)
    assert over_budget(events, budget=1)
    assert TOKEN_BUDGET == 8_000


def test_past_reviews_in_order_including_accepts():
    assert past_reviews(_stored(_run_events())) == [REVISE, ACCEPT]


def test_past_reviews_reads_graph_style_review_without_evidence():
    events = _stored([_ev("review", {"gate": "plan", "decision": "revise"})])
    assert past_reviews(events) == [SupervisorReview(gate="plan", decision=Decision.REVISE)]


def test_invalid_review_payload_raises():
    events = _stored([_ev("review", {"gate": "plan", "decision": "maybe"})])
    with pytest.raises(CompactionError, match="seq 0"):
        past_reviews(events)


def test_compact_keeps_fr020_fields():
    summary = compact(_stored(_run_events()))
    assert summary.run_id == "r1"
    assert (summary.first_seq, summary.last_seq, summary.event_count) == (0, 8, 9)
    assert summary.stages == ["ingest", "plan"]
    assert summary.reviews == [REVISE, ACCEPT]
    assert summary.artifact_digests == {"manifest.json": "abc123"}
    assert summary.warnings == [
        {"seq": 7, "stage": "plan", "payload": {"estimator": "svc", "reason": "did not converge"}}
    ]
    assert summary.unresolved_questions == []


def test_compact_is_deterministic():
    events = _stored(_run_events())
    assert compact(events).model_dump_json() == compact(events).model_dump_json()


def test_needs_input_is_unresolved_until_a_stage_is_entered():
    stopped = _stored([_ev("warning", {"needs_input": "Which column is the target?"})])
    summary = compact(stopped)
    assert summary.unresolved_questions == ["Which column is the target?"]
    resumed = compact(_stored([_ev("transition", {"from": "ask_user", "to": "plan"})], 1), summary)
    assert resumed.unresolved_questions == []


def test_compact_continues_previous_summary():
    events = _stored(_run_events())
    first = compact(events[:5])
    second = compact(events[5:], first)
    assert second == compact(events)
    assert first.last_seq == 4  # previous is not changed


def test_compact_rejects_empty_input():
    with pytest.raises(CompactionError, match="No events"):
        compact([])


def test_compact_rejects_out_of_order_or_repeated_seq():
    events = _stored(_run_events())
    with pytest.raises(CompactionError, match="does not come after"):
        compact([events[1], events[0]])
    with pytest.raises(CompactionError, match="does not come after"):
        compact(events[:3], compact(events[:3]))


def test_compact_rejects_events_from_another_run():
    events = [StoredEvent(0, _ev("retry", {})), StoredEvent(1, _ev("retry", {}, run_id="r2"))]
    with pytest.raises(CompactionError, match="r2"):
        compact(events)


def test_compact_run_saves_summary_and_leaves_log_untouched(store, tmp_path):
    _fill(store, _run_events())
    log = tmp_path / "r1" / EVENTS_FILE
    before = log.read_bytes()
    summary = compact_run(store, "r1")
    assert log.read_bytes() == before
    assert (tmp_path / "r1" / COMPACTION_FILE).exists()
    assert summary == compact(store.read("r1"))
    with JsonlRunStore(tmp_path) as fresh:
        assert fresh.load_compaction("r1") == summary


def test_compact_run_only_reads_new_events(store):
    events = _run_events()
    _fill(store, events[:4])
    compact_run(store, "r1")
    _fill(store, events[4:])
    summary = compact_run(store, "r1")
    assert summary.event_count == len(events)
    assert summary.reviews == [REVISE, ACCEPT]
    assert past_reviews(store.read("r1")) == summary.reviews


def test_compact_run_with_no_new_events_returns_saved_summary(store):
    _fill(store, _run_events())
    first = compact_run(store, "r1")
    assert compact_run(store, "r1") == first


def test_compact_run_with_empty_log_raises(store):
    with pytest.raises(CompactionError):
        compact_run(store, "r1")


def test_load_compaction_missing_returns_none(store):
    assert store.load_compaction("r1") is None


def test_save_compaction_for_unknown_run_raises(store):
    summary = compact(_stored(_run_events())).model_copy(update={"run_id": "nope"})
    with pytest.raises(FileNotFoundError):
        store.save_compaction(summary)
