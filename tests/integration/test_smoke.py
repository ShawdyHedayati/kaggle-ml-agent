import pytest

from kaggle_ml_agent.agents.workflow_graph import NODE_ORDER
from kaggle_ml_agent.cli import main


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


@pytest.mark.integration
def test_offline_run_end_to_end(cars_csv, tmp_path):
    """NFR-008: the CLI runs the whole pipeline offline on the fixture."""
    state_file = tmp_path / "smoke" / "scratchpad.json"
    args = ["--dataset", str(cars_csv), "--target", "price", "--state-file", str(state_file)]

    assert main(args) == 0
    assert (tmp_path / "smoke" / "report.md").exists()
