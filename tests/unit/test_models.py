import pytest
from pydantic import ValidationError

from kaggle_ml_agent.agents.models import (
    Decision,
    Event,
    RunConfig,
    SupervisorReview,
    WorkflowState,
)


def test_state_roundtrips_through_json():
    state = WorkflowState(config=RunConfig(dataset="x.csv", target="price"))
    restored = WorkflowState.model_validate_json(state.model_dump_json())
    assert restored == state


def test_max_iterations_is_bounded():
    with pytest.raises(ValidationError):
        RunConfig(dataset="x.csv", max_iterations=100)


def test_review_decision_is_typed():
    with pytest.raises(ValidationError):
        SupervisorReview(gate="plan", decision="maybe")
    assert SupervisorReview(gate="plan", decision="accept").decision is Decision.ACCEPT


def test_event_has_schema_version_and_run_id():
    e = Event(run_id="abc", stage="ingest", kind="transition")
    assert e.schema_version and e.run_id == "abc"
