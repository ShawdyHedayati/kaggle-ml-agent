import hashlib
import json

import pytest

from kaggle_ml_agent.agents.workflow_graph import NODE_ORDER, pending_question
from kaggle_ml_agent.cli import main
from kaggle_ml_agent.memory.jsonl_memory import JsonlRunStore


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


def _sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.mark.integration
def test_graph_cli_run_records_transitions_and_verifiable_artifacts(cars_csv, tmp_path):
    """Acceptance: the graph CLI runs offline, logs every node and binds its outputs."""
    run_dir = tmp_path / "accept"
    args = ["--dataset", str(cars_csv), "--target", "price", "--runner", "graph"]
    args += ["--state-file", str(run_dir / "scratchpad.json")]

    assert main(args) == 0

    with JsonlRunStore(tmp_path) as store:
        transitions = [
            stored.event.payload["to"]
            for stored in store.read("accept")
            if stored.event.kind == "transition"
        ]
    assert list(dict.fromkeys(transitions)) == list(NODE_ORDER)
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["sha256"] == _sha256(cars_csv)
    evidence = json.loads((run_dir / "evidence.json").read_text(encoding="utf-8"))
    assert evidence["status"] == "completed"
    assert evidence["artifacts"]
    for name, digest in evidence["artifacts"].items():
        assert digest == _sha256(run_dir / name)


@pytest.mark.integration
def test_graph_cli_without_a_target_pauses_with_a_question(cars_csv, tmp_path, capsys):
    """Acceptance: a missing target pauses the graph run (exit 3) and saves the question."""
    run_dir = tmp_path / "ask"
    args = ["--dataset", str(cars_csv), "--runner", "graph"]
    args += ["--state-file", str(run_dir / "scratchpad.json")]

    assert main(args) == 3

    assert "--target" in capsys.readouterr().out
    with JsonlRunStore(tmp_path) as store:
        assert pending_question(store, "ask")
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["status"] == "needs_input"
