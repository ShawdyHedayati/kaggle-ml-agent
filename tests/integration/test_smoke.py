import pytest

from kaggle_ml_agent.agents.workflow_graph import NODE_ORDER


@pytest.mark.integration
def test_graph_declares_required_nodes():
    required = {
        "ingest",
        "profile",
        "frame_task",
        "plan",
        "review_plan",
        "prepare_and_search",
        "evaluate",
        "review_result",
        "persist",
    }
    assert required <= set(NODE_ORDER)


# TODO(student5): full offline run on cars_small.csv once the graph exists (NFR-008).
