"""Tests for the live planner, using pydantic-ai's FunctionModel so nothing hits a network."""

from __future__ import annotations

import asyncio

import pytest
from pydantic_ai.exceptions import ModelAPIError, ModelHTTPError
from pydantic_ai.messages import ModelResponse, TextPart
from pydantic_ai.models.function import AgentInfo, FunctionModel

from kaggle_ml_agent.agents.models import Decision, RunConfig, SupervisorReview
from kaggle_ml_agent.agents.plan_generator import (
    MAX_COLUMNS_SHOWN,
    agenerate_plan,
    build_plan_prompt,
    live_plan,
    offline_plan,
    with_backoff,
)
from kaggle_ml_agent.agents.supervisors import review_plan


def _model_returning(*replies, seen=None, model_name=None):
    """A fake model that returns each reply in turn. A reply can be an exception."""
    queue = list(replies)

    def respond(messages, info: AgentInfo):
        if seen is not None:
            seen.append(messages)
        reply = queue.pop(0) if len(queue) > 1 else queue[0]
        if isinstance(reply, Exception):
            raise reply
        return ModelResponse(parts=[TextPart(reply)])

    return FunctionModel(respond, model_name=model_name)


def _prompt_text(messages):
    return "\n".join(str(part.content) for m in messages for part in m.parts)


async def _no_wait(_seconds):
    pass


def _recorder(waits):
    async def sleep(seconds):
        waits.append(seconds)

    return sleep


def _run(coro):
    return asyncio.run(coro)


def test_live_plan_parses_the_model_reply(churn_profile, config):
    reply = offline_plan(churn_profile, config).model_dump_json()
    plan = _run(live_plan(churn_profile, config, _model_returning(reply), sleep=_no_wait))
    assert plan == offline_plan(churn_profile, config)


def test_live_plan_records_provider_reported_model_version(churn_profile, config):
    reply = offline_plan(churn_profile, config).model_dump_json()
    metadata = {}
    model = _model_returning(reply, model_name="gemini-2.5-flash-001")

    _run(live_plan(churn_profile, config, model, run_metadata=metadata, sleep=_no_wait))

    assert metadata["resolved_model_version"] == "gemini-2.5-flash-001"


def test_a_live_plan_still_goes_through_the_gate(churn_profile, config):
    """NFR-003. The model's plan is a proposal, the gate decides."""
    bad = offline_plan(churn_profile, config)
    bad.cv.strategy = "KFold"
    model = _model_returning(bad.model_dump_json())
    plan = _run(live_plan(churn_profile, config, model, sleep=_no_wait))
    assert review_plan(plan, churn_profile, config).decision is Decision.REVISE


def test_reviewer_feedback_goes_into_the_prompt(churn_profile, config):
    """Tommy's point: give the model the gate's findings and let it fix the plan."""
    feedback = SupervisorReview(
        gate="plan",
        decision=Decision.REVISE,
        evidence=["Minority class is 11% of rows but cv.strategy is KFold"],
        recommendations=["Use StratifiedKFold"],
    )
    seen = []
    model = _model_returning(offline_plan(churn_profile, config).model_dump_json(), seen=seen)
    _run(live_plan(churn_profile, config, model, feedback=[feedback], sleep=_no_wait))
    sent = _prompt_text(seen[0])
    assert "cv.strategy is KFold" in sent
    assert "Use StratifiedKFold" in sent


def test_every_earlier_review_goes_into_the_prompt_in_order(churn_profile, config):
    """Round 1's fix has to stay in front of the model while it fixes round 2."""
    scaling = SupervisorReview(
        gate="plan",
        decision=Decision.REVISE,
        evidence=["LogisticRegression needs scaling but preprocessing.scale is off"],
    )
    cv = SupervisorReview(
        gate="plan",
        decision=Decision.REVISE,
        evidence=["Minority class is 11% of rows but cv.strategy is KFold"],
    )
    prompt = build_plan_prompt(churn_profile, config, [scaling, cv])
    assert prompt.index("Round 1") < prompt.index("scaling") < prompt.index("Round 2")
    assert prompt.index("Round 2") < prompt.index("cv.strategy is KFold")
    assert "Do not undo a fix" in prompt


def test_accepted_reviews_stay_out_of_the_prompt(churn_profile, config):
    """The gates add evidence on ACCEPT too, so it can't be read as a send-back."""
    accepted = SupervisorReview(
        gate="plan",
        decision=Decision.ACCEPT,
        evidence=["2 candidates against DummyClassifier"],
    )
    assert "reviewer" not in build_plan_prompt(churn_profile, config, [accepted])


def test_prompt_has_profile_facts_and_no_feedback_section_by_default(churn_profile, config):
    prompt = build_plan_prompt(churn_profile, config)
    assert "churned_next_30d" in prompt
    assert "Smallest class: 11% of rows" in prompt
    assert f"Random seed: {config.seed}" in prompt
    assert "reviewer" not in prompt


def test_prompt_lists_only_models_area_c_can_fit(churn_profile, house_profile, config):
    """#41. One list for the prompt and the plan gate: Kyle's allow-list."""
    churn = build_plan_prompt(churn_profile, config)
    house = build_plan_prompt(house_profile, config)
    assert "Models you can use: LogisticRegression, RandomForest" in churn
    assert "Models you can use: Lasso, RandomForest, Ridge" in house
    assert "LightGBM" not in churn + house


def test_prompt_shortens_a_wide_column_list(churn_profile, config):
    wide = churn_profile.model_copy(
        update={"numeric_columns": [f"c{i}" for i in range(MAX_COLUMNS_SHOWN + 5)]}
    )
    assert "and 5 more" in build_plan_prompt(wide, config)


def test_a_bad_reply_gets_retried_by_pydantic_ai(churn_profile, config):
    good = offline_plan(churn_profile, config).model_dump_json()
    model = _model_returning('{"not": "a plan"}', good)
    plan = _run(live_plan(churn_profile, config, model, sleep=_no_wait))
    assert plan.baseline == "DummyClassifier"


def test_backoff_retries_a_rate_limit_then_succeeds(churn_profile, config):
    """NFR-2. Waits 1s then 2s, doubling."""
    waits = []
    good = offline_plan(churn_profile, config).model_dump_json()
    rate_limited = ModelHTTPError(429, "fake")
    model = _model_returning(rate_limited, rate_limited, good)
    _run(live_plan(churn_profile, config, model, sleep=_recorder(waits)))
    assert waits == [1.0, 2.0]


def test_backoff_gives_up_after_the_last_attempt():
    waits = []
    calls = []

    async def always_down():
        calls.append(1)
        raise ModelHTTPError(503, "fake")

    with pytest.raises(ModelHTTPError):
        _run(with_backoff(always_down, max_attempts=3, sleep=_recorder(waits)))
    assert len(calls) == 3
    assert waits == [1.0, 2.0]


def test_backoff_does_not_retry_a_bad_request():
    """A 400 won't fix itself, so it fails straight away."""
    waits = []

    async def bad_request():
        raise ModelHTTPError(400, "fake")

    with pytest.raises(ModelHTTPError):
        _run(with_backoff(bad_request, sleep=_recorder(waits)))
    assert waits == []


def test_backoff_retries_a_connection_error():
    waits = []
    results = iter([ModelAPIError("fake", "connection refused"), "ok"])

    async def flaky():
        r = next(results)
        if isinstance(r, Exception):
            raise r
        return r

    assert _run(with_backoff(flaky, sleep=_recorder(waits))) == "ok"
    assert waits == [1.0]


def test_agenerate_plan_stays_offline_for_provider_none(churn_profile, config):
    """NFR-008. provider none never touches a model, even if one is passed."""
    model = _model_returning(ModelHTTPError(500, "should not be called"))
    plan = _run(agenerate_plan(churn_profile, config, model=model))
    assert plan == offline_plan(churn_profile, config)


def test_agenerate_plan_uses_the_model_for_a_live_provider(churn_profile):
    live = RunConfig(dataset="x.csv", provider="ollama")
    reply = offline_plan(churn_profile, live).model_dump_json()
    plan = _run(agenerate_plan(churn_profile, live, model=_model_returning(reply)))
    assert plan.baseline == "DummyClassifier"


def test_agenerate_plan_needs_a_model_for_a_live_provider(churn_profile):
    live = RunConfig(dataset="x.csv", provider="ollama")
    with pytest.raises(NotImplementedError):
        _run(agenerate_plan(churn_profile, live))
