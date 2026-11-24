"""Does Area A's output actually fit the rest of the system?

These aren't about my own logic. They check that what I produce survives the
trip through Isak's WorkflowState and Spencer's JSONL log, since that's where
it has to live.
"""

from __future__ import annotations

import json

import pytest

from kaggle_ml_agent.agents.llm_models import ExecutionPlan
from kaggle_ml_agent.agents.models import (
    Decision,
    Event,
    RunConfig,
    RunOutcome,
    TaskType,
    WorkflowState,
)
from kaggle_ml_agent.agents.plan_generator import ProfileInput, offline_plan
from kaggle_ml_agent.agents.supervisors import review_plan


def _profile():
    return ProfileInput(
        target_column="churned_next_30d",
        task_type=TaskType.CLASSIFICATION,
        numeric_columns=["monthly_charge"],
        categorical_columns=["plan_tier"],
        n_rows=48213,
        minority_class_fraction=0.11,
    )


@pytest.mark.integration
def test_my_review_fits_isaks_critique_log():
    """WorkflowState.validation_critique_log is typed list[SupervisorReview].
    What my gate returns has to go in there without conversion."""
    config = RunConfig(dataset="churn.csv")
    profile = _profile()
    review = review_plan(offline_plan(profile, config), profile, config)

    state = WorkflowState(config=config)
    state.validation_critique_log.append(review)

    assert state.validation_critique_log[0].gate == "plan"
    assert state.validation_critique_log[0].decision is Decision.ACCEPT


@pytest.mark.integration
def test_state_round_trips_through_json():
    """Spencer writes a snapshot and reads it back on resume (FR-019). If my
    review can't survive that, resume loses the audit trail."""
    config = RunConfig(dataset="churn.csv")
    profile = _profile()
    review = review_plan(offline_plan(profile, config), profile, config)

    state = WorkflowState(config=config)
    state.validation_critique_log.append(review)
    state.outcome = RunOutcome.COMPLETED

    reloaded = WorkflowState.model_validate_json(state.model_dump_json())

    assert reloaded.validation_critique_log == state.validation_critique_log
    assert reloaded.outcome is RunOutcome.COMPLETED


@pytest.mark.integration
def test_review_fits_in_an_event_payload():
    """Spencer logs reviews as events. The payload is dict[str, Any], so the
    review has to dump to something JSON can hold."""
    config = RunConfig(dataset="churn.csv")
    profile = _profile()
    review = review_plan(offline_plan(profile, config), profile, config)

    event = Event(
        run_id="abc123",
        stage="review_plan",
        kind="review",
        payload=review.model_dump(mode="json"),
    )

    line = event.model_dump_json()
    back = json.loads(line)

    assert back["kind"] == "review"
    assert back["payload"]["gate"] == "plan"
    assert back["payload"]["decision"] == "accept"
    # One JSONL record, one line. A newline in here would corrupt the log.
    assert "\n" not in line


@pytest.mark.integration
def test_plan_round_trips_through_json():
    """Kyle's executor reads the plan back out of the snapshot."""
    config = RunConfig(dataset="churn.csv")
    plan = offline_plan(_profile(), config)

    reloaded = ExecutionPlan.model_validate_json(plan.model_dump_json())

    assert reloaded == plan
    assert reloaded.cv.strategy == "StratifiedKFold"


@pytest.mark.integration
def test_plan_seed_matches_run_config():
    """Two people can set a seed. They have to agree or NFR-4 breaks."""
    config = RunConfig(dataset="churn.csv", seed=1234)
    plan = offline_plan(_profile(), config)

    assert plan.split.random_state == config.seed


@pytest.mark.integration
def test_gate_respects_the_configured_revision_budget():
    """The budget is Isak's RunConfig.max_iterations, counted in plan attempts like the graph."""
    config = RunConfig(dataset="churn.csv", max_iterations=2)
    profile = _profile()
    plan = offline_plan(profile, config)
    plan.cv.strategy = "KFold"

    assert review_plan(plan, profile, config, iteration=0).decision is Decision.REVISE
    assert review_plan(plan, profile, config, iteration=1).decision is Decision.REJECT
