"""Tests for agents/workflow_harness.py (Area E): both runners and resume."""

import hashlib
import json

import numpy as np
import pandas as pd
import pytest

from kaggle_ml_agent import datasets
from kaggle_ml_agent.agents import workflow_harness as harness
from kaggle_ml_agent.agents.models import RunConfig, RunOutcome, TaskType, WorkflowState
from kaggle_ml_agent.agents.workflow_graph import NODE_ORDER
from kaggle_ml_agent.memory.jsonl_memory import JsonlRunStore

STAGES = [
    "ingest",
    "profile",
    "frame_task",
    "plan",
    "review_plan",
    "prepare_and_search",
    "evaluate",
    "review_result",
    "persist",
]


def _csv(tmp_path, df, name="data.csv"):
    path = tmp_path / name
    df.to_csv(path, index=False)
    return path


def _run(tmp_path, dataset, run_id="r1", **config):
    return harness.run(RunConfig(dataset=str(dataset), **config), tmp_path / "runs", run_id)


def test_cars_fixture_completes_and_writes_artifacts(cars_csv, tmp_path):
    result = _run(tmp_path, cars_csv, target="price")

    assert result.status == "completed", result.summary.get("reviews")
    assert result.exit_code == 0
    assert result.summary["stages"] == STAGES
    for name in ("manifest.json", "summary.json", "report.md", "scratchpad.json", "evidence.json"):
        assert (result.run_dir / name).exists()
    models = {row["model"] for row in result.summary["results"]}
    assert models == {"DummyRegressor", result.summary["selection"]["estimator"]}
    assert result.summary["selection"]["method"] == "development_cv"
    report = (result.run_dir / "report.md").read_text(encoding="utf-8")
    assert "Test-set results" in report
    final = result.summary["final_answer"]
    assert final["best_model"] == result.summary["selection"]["estimator"]
    assert final["text"] in report
    execution = result.summary["execution"]
    assert execution["charged_combinations"] == execution["planned_combinations"]
    assert execution["charged_cv_fits"] == execution["charged_combinations"] * execution["cv_folds"]
    assert execution["charged_refits"] == execution["searches_started"]
    assert execution["completed_combinations"] == execution["charged_combinations"]
    assert execution["completed_refits"] == execution["searches_succeeded"]


def test_manifest_hashes_the_input(cars_csv, tmp_path):
    result = _run(tmp_path, cars_csv, target="price")

    manifest = json.loads((result.run_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["sha256"] == hashlib.sha256(cars_csv.read_bytes()).hexdigest()
    assert (manifest["n_rows"], manifest["n_columns"]) == (60, 6)


def test_json_artifact_write_preserves_previous_file_on_replace_failure(tmp_path, monkeypatch):
    path = tmp_path / "artifact.json"
    path.write_text('{"previous": true}\n', encoding="utf-8")

    def fail_replace(source, destination):
        raise OSError("private filesystem detail")

    monkeypatch.setattr(harness.os, "replace", fail_replace)
    with pytest.raises(OSError, match="private filesystem detail"):
        harness._write_json(path, {"current": True})

    assert path.read_text(encoding="utf-8") == '{"previous": true}\n'
    assert list(tmp_path.glob(".artifact.json.*.tmp")) == []


def test_evidence_binds_final_artifacts_and_records_metrics(cars_csv, tmp_path):
    result = _run(tmp_path, cars_csv, target="price")

    evidence_path = result.run_dir / "evidence.json"
    evidence = json.loads(evidence_path.read_text(encoding="utf-8"))
    assert evidence["status"] == "completed"
    assert evidence["input_sha256"] == result.summary["input"]["sha256"]
    assert evidence["reproducibility"]["seed"] == result.summary["seed"]
    assert evidence["development_metrics"]
    assert evidence["final_test_metrics"]
    assert evidence["planner"]["resolved_model_version"] == "unavailable"
    for filename, digest in evidence["artifacts"].items():
        assert digest == hashlib.sha256((result.run_dir / filename).read_bytes()).hexdigest()
    with JsonlRunStore(tmp_path / "runs") as store:
        artifact_events = [
            stored.event.payload
            for stored in store.read(result.run_id)
            if stored.event.kind == "artifact"
        ]
    assert (
        artifact_events[-1]["evidence_sha256"]
        == hashlib.sha256(evidence_path.read_bytes()).hexdigest()
    )
    (result.run_dir / "report.md").write_text("changed", encoding="utf-8")
    assert evidence["artifacts"]["report.md"] != harness.sha256_of(result.run_dir / "report.md")


def test_rejected_run_keeps_evidence_and_artifact_digests(tmp_path):
    rng = np.random.default_rng(9)
    path = _csv(tmp_path, pd.DataFrame({"x": rng.normal(size=80), "noise": rng.normal(size=80)}))
    result = _run(tmp_path, path, target="noise")

    assert result.status == "rejected"
    evidence = json.loads((result.run_dir / "evidence.json").read_text(encoding="utf-8"))
    assert evidence["status"] == "rejected"
    assert {"manifest.json", "summary.json", "report.md", "scratchpad.json"} <= set(
        evidence["artifacts"]
    )


def test_old_summary_renders_without_an_evidence_section():
    report = harness.render_report({"run_id": "old-run", "status": "completed"})

    assert "# Run old-run" in report
    assert "Reproducibility evidence" not in report


def test_csv_at_configured_file_row_and_column_limits_is_accepted(cars_csv, tmp_path, monkeypatch):
    monkeypatch.setattr(harness, "MAX_DATASET_BYTES", cars_csv.stat().st_size)
    monkeypatch.setattr(harness, "MAX_DATASET_ROWS", 60)
    monkeypatch.setattr(harness, "MAX_DATASET_COLUMNS", 6)
    result = _run(tmp_path, cars_csv, target="price")
    assert result.status == "completed", result.summary.get("message")


@pytest.mark.parametrize(
    ("limit_name", "limit", "message"),
    [
        ("MAX_DATASET_BYTES", 1, "bytes; the limit is"),
        ("MAX_DATASET_ROWS", 59, "more than 59 rows"),
        ("MAX_DATASET_COLUMNS", 5, "has 6 columns"),
    ],
)
def test_local_csv_over_configured_input_limits_is_rejected_before_profile(
    cars_csv, tmp_path, monkeypatch, limit_name, limit, message
):
    monkeypatch.setattr(harness, limit_name, limit)
    result = _run(tmp_path, cars_csv, target="price")
    assert result.status == "failed"
    assert result.summary["failure_class"] == "input"
    assert message in result.summary["message"]
    assert "profile" not in result.summary


def test_kaggle_csv_over_size_limit_is_rejected_before_profile(cars_csv, tmp_path, monkeypatch):
    monkeypatch.setattr(harness, "MAX_DATASET_BYTES", 1)

    def download(ref, folder):
        assert ref == "owner/cars"
        (folder / "cars.csv").write_bytes(cars_csv.read_bytes())

    result = harness.run(
        RunConfig(dataset="owner/cars", target="price"),
        tmp_path / "runs",
        "large-kaggle",
        downloader=download,
    )
    assert result.status == "failed"
    assert result.summary["failure_class"] == "input"
    assert "bytes; the limit is" in result.summary["message"]
    assert "profile" not in result.summary


def test_kaggle_csv_at_size_limit_is_accepted(cars_csv, tmp_path, monkeypatch):
    monkeypatch.setattr(harness, "MAX_DATASET_BYTES", cars_csv.stat().st_size)

    def download(ref, folder):
        (folder / "cars.csv").write_bytes(cars_csv.read_bytes())

    result = harness.run(
        RunConfig(dataset="owner/cars", target="price"),
        tmp_path / "runs",
        "limit-kaggle",
        downloader=download,
    )
    assert result.status == "completed", result.summary.get("message")


def test_plan_feature_exclusions_reach_the_split_and_report(tmp_path, monkeypatch):
    rng = np.random.default_rng(12)
    x = rng.normal(size=80)
    df = pd.DataFrame({"x": x, "omit_me": rng.normal(size=80), "y": 4 * x})
    path = _csv(tmp_path, df)
    original = harness.generate_plan
    original_search = harness.search_and_fit
    received = []

    def exclude_feature(profile, config):
        plan = original(profile, config)
        plan.framing.excluded_columns = ["omit_me"]
        plan.cv.scoring = ["neg_root_mean_squared_error", "neg_mean_absolute_error", "r2"]
        return plan

    def capture_search(split, preprocessor, estimator, param_grid=None, **kwargs):
        received.append((estimator, param_grid, kwargs.get("cv_strategy"), kwargs.get("scoring")))
        return original_search(split, preprocessor, estimator, param_grid, **kwargs)

    monkeypatch.setattr(harness, "generate_plan", exclude_feature)
    monkeypatch.setattr(harness, "search_and_fit", capture_search)
    result = _run(tmp_path, path, target="y")
    assert result.status == "completed", result.summary.get("message")
    assert result.summary["split"]["feature_columns"] == ["x"]
    assert result.summary["execution"]["excluded_columns"] == ["omit_me"]
    assert (
        "Ridge",
        {"alpha": [0.1, 1.0, 10.0]},
        "KFold",
        ["neg_root_mean_squared_error", "neg_mean_absolute_error", "r2"],
    ) in received
    assert result.summary["selection"]["metric"] == "rmse"
    with JsonlRunStore(tmp_path / "runs") as store:
        fit_payloads = [
            stored.event.payload
            for stored in store.read("r1")
            if stored.event.kind == "tool_call"
            and stored.event.payload.get("tool") == "search_and_fit"
        ]
    candidate_scores = {
        payload["estimator"]: payload["cv_scores"]["rmse"]["mean"]
        for payload in fit_payloads
        if payload["estimator"] != "DummyRegressor"
    }
    assert result.summary["selection"]["estimator"] == min(
        candidate_scores, key=candidate_scores.get
    )
    assert "omit_me" in (result.run_dir / "report.md").read_text(encoding="utf-8")


def test_plan_over_total_budget_never_starts_a_search(tmp_path, monkeypatch):
    rng = np.random.default_rng(13)
    x = rng.normal(size=100)
    path = _csv(tmp_path, pd.DataFrame({"x": x, "y": x * 2}))
    original = harness.generate_plan

    def oversized(profile, config):
        plan = original(profile, config)
        plan.candidates[0].param_grid = {"alpha": [0.1 * i for i in range(1, 11)]}
        return plan

    def no_search(*args, **kwargs):
        raise AssertionError("invalid plans must be rejected before fitting")

    monkeypatch.setattr(harness, "generate_plan", oversized)
    monkeypatch.setattr(harness, "search_and_fit", no_search)
    result = _run(tmp_path, path, target="y")
    assert result.status == "rejected"
    evidence = json.loads((result.run_dir / "evidence.json").read_text(encoding="utf-8"))
    assert evidence["status"] == "rejected"
    assert evidence["development_metrics"] == {}
    assert evidence["final_test_metrics"] == {}
    assert evidence["input_sha256"] == result.summary["input"]["sha256"]
    assert any(
        review["gate"] == "plan" and review["decision"] == "revise"
        for review in result.summary["reviews"]
    )


def test_events_and_snapshot_go_through_the_run_store(cars_csv, tmp_path):
    _run(tmp_path, cars_csv, target="price")

    with JsonlRunStore(tmp_path / "runs") as store:
        events = [stored.event for stored in store.read("r1")]
        state = store.load_snapshot("r1")
    transitions = [e.payload["to"] for e in events if e.kind == "transition"]
    assert transitions == STAGES
    assert {e.kind for e in events} >= {"transition", "tool_call", "review", "metric"}
    assert state is not None and state.outcome is RunOutcome.COMPLETED
    gates = [r.gate for r in state.validation_critique_log]
    assert gates == ["plan", "pre_execution", "outcome", "final_answer"]


def test_classification_with_text_and_bool_features(tmp_path):
    rng = np.random.default_rng(0)
    n = 120
    x = rng.normal(size=n)
    df = pd.DataFrame(
        {
            "x": x,
            "flag": x > 0,
            "colour": rng.choice(["red", "blue"], n),
            "label": np.where(x + rng.normal(scale=0.3, size=n) > 0, "yes", "no"),
        }
    )
    result = _run(tmp_path, _csv(tmp_path, df), target="label")

    assert result.status == "completed"
    assert result.summary["framing"]["task_type"] == "classification"
    assert result.summary["split"]["stratified"]


def test_numbers_stored_as_text_are_coerced(tmp_path):
    sizes = [(i * 7) % 40 + 1 for i in range(40)]
    df = pd.DataFrame({"size": sizes, "price": [f"${1000 + 25 * s:,}" for s in sizes]})
    result = _run(tmp_path, _csv(tmp_path, df), target="price")

    assert result.status == "completed"
    assert [c["column"] for c in result.summary["coerced_columns"]] == ["price"]
    report = (result.run_dir / "report.md").read_text(encoding="utf-8")
    assert "Numbers read from text" in report


def test_units_and_ranges_are_read_end_to_end(tmp_path):
    rng = np.random.default_rng(3)
    hp = rng.integers(70, 900, 120)
    df = pd.DataFrame(
        {
            "power": [f"{h} hp" if i % 5 else f"{h - 10}-{h + 10} hp" for i, h in enumerate(hp)],
            "price": [f"${int(h * 180 + rng.normal(0, 9000)):,}" for h in hp],
        }
    )
    result = _run(tmp_path, _csv(tmp_path, df), target="price")

    assert result.status == "completed"
    coerced = {c["column"]: c for c in result.summary["coerced_columns"]}
    assert (coerced["power"]["unit"], coerced["power"]["n_ranges"]) == ("hp", 24)
    assert "in hp: 120 values, 24 of them ranges" in (result.run_dir / "report.md").read_text(
        encoding="utf-8"
    )


def test_missing_target_asks_for_one(cars_csv, tmp_path):
    result = _run(tmp_path, cars_csv)

    assert result.status == "needs_input"
    assert result.exit_code == 3
    assert "--target" in result.summary["message"]
    assert result.summary["stages"] == ["ingest", "profile", "frame_task"]


def test_ambiguous_target_asks_for_task_unless_given(tmp_path):
    # x is not 0, 1, 2, ... so it isn't mistaken for a row id.
    df = pd.DataFrame({"x": [i * 0.7 % 5 for i in range(30)], "rating": [1, 2, 3, 4, 5] * 6})
    path = _csv(tmp_path, df)

    assert _run(tmp_path, path, "a", target="rating").status == "needs_input"
    forced = _run(tmp_path, path, "b", target="rating", task=TaskType.REGRESSION)
    assert forced.summary["framing"]["task_type"] == "regression"


def test_noise_target_is_rejected_by_the_outcome_gate(tmp_path):
    rng = np.random.default_rng(1)
    df = pd.DataFrame({"x": rng.normal(size=80), "y": rng.normal(size=80)})
    result = _run(tmp_path, _csv(tmp_path, df), target="y")

    assert result.status == "rejected"
    assert result.exit_code == 1
    assert result.summary["reviews"][-1]["gate"] == "outcome"


def test_no_candidate_qualifies_before_final_evaluation(tmp_path, monkeypatch):
    rng = np.random.default_rng(5)
    df = pd.DataFrame({"x": rng.normal(size=90), "y": rng.normal(size=90)})
    path = _csv(tmp_path, df)
    original_search = harness.search_and_fit

    def fail_candidates(split, preprocessor, estimator, *args, **kwargs):
        if estimator != "DummyRegressor":
            raise ValueError("candidate fit deliberately unavailable")
        return original_search(split, preprocessor, estimator, *args, **kwargs)

    monkeypatch.setattr(harness, "search_and_fit", fail_candidates)
    result = harness.run(
        RunConfig(dataset=str(path), target="y", task=TaskType.REGRESSION),
        tmp_path / "runs",
        "no-candidate",
        runner="graph",
    )

    assert result.status == "rejected"
    assert result.summary["selection"]["estimator"] is None
    assert [row["model"] for row in result.summary["results"]] == ["DummyRegressor"]
    assert result.summary["stages"].count("plan") == 1
    assert result.summary["stages"].count("evaluate") == 1
    usage = result.summary["execution"]
    assert usage["searches_started"] > usage["searches_succeeded"]
    assert usage["charged_combinations"] > usage["completed_combinations"]
    assert usage["charged_refits"] == usage["searches_started"]


def test_bad_input_is_an_input_failure(tmp_path):
    result = _run(tmp_path, tmp_path / "missing.csv", target="y")

    assert result.status == "failed"
    assert result.summary["failure_class"] == "input"
    assert (result.run_dir / "report.md").exists()
    evidence = json.loads((result.run_dir / "evidence.json").read_text(encoding="utf-8"))
    assert evidence["status"] == "failed"
    assert evidence["input_sha256"] is None
    assert "manifest.json" not in evidence["artifacts"]
    assert {"summary.json", "report.md", "scratchpad.json"} <= set(evidence["artifacts"])


def test_live_provider_is_a_configuration_failure(cars_csv, tmp_path):
    result = _run(tmp_path, cars_csv, target="price", provider="ollama")

    assert result.summary["failure_class"] == "configuration"


def test_unexpected_errors_are_recorded_as_internal(cars_csv, tmp_path, monkeypatch):
    def boom(*args, **kwargs):
        raise RuntimeError("SENSITIVE-ERROR-9f0e")

    monkeypatch.setattr(harness, "profile_dataset", boom)
    result = _run(tmp_path, cars_csv, target="price")

    assert result.status == "failed"
    assert result.summary["failure_class"] == "internal"
    assert "RuntimeError" in result.summary["message"]
    assert "SENSITIVE-ERROR-9f0e" not in json.dumps(result.summary)
    assert "SENSITIVE-ERROR-9f0e" not in (result.run_dir / "report.md").read_text(encoding="utf-8")
    event_bytes = (result.run_dir / "execution_memory.jsonl").read_bytes()
    assert b"SENSITIVE-ERROR-9f0e" not in event_bytes


def test_existing_run_is_not_overwritten(cars_csv, tmp_path):
    _run(tmp_path, cars_csv, target="price")

    with pytest.raises(harness.StageError, match="already exists"):
        _run(tmp_path, cars_csv, target="price")


def test_runs_are_reproducible(cars_csv, tmp_path):
    first_result = _run(tmp_path, cars_csv, "a", target="price")
    second_result = _run(tmp_path, cars_csv, "b", target="price")

    assert first_result.summary["results"] == second_result.summary["results"]
    first = json.loads((first_result.run_dir / "evidence.json").read_text(encoding="utf-8"))
    second = json.loads((second_result.run_dir / "evidence.json").read_text(encoding="utf-8"))
    assert first["run_id"] != second["run_id"]
    assert first["development_metrics"] == second["development_metrics"]
    assert first["final_test_metrics"] == second["final_test_metrics"]
    assert first["reproducibility"]["seed"] == second["reproducibility"]["seed"]
    assert first["reproducibility"]["split"] == second["reproducibility"]["split"]
    assert (
        first["reproducibility"]["effective_plan"]["selection"]
        == second["reproducibility"]["effective_plan"]["selection"]
    )


@pytest.mark.parametrize("runner", ["linear", "graph"])
def test_final_rows_cannot_change_the_development_selection(tmp_path, runner, monkeypatch):
    rng = np.random.default_rng(31)
    n = 120
    x = rng.normal(size=n)
    df = pd.DataFrame({"x": x, "noise": rng.normal(size=n), "y": 5 * x + rng.normal(size=n)})
    _, test_positions = harness.assign_split_positions(df, "y", TaskType.REGRESSION, seed=42)
    changed = df.copy()
    changed.loc[changed.index[test_positions], "x"] += 1_000_000
    changed.loc[changed.index[test_positions], "y"] += 2_000_000
    original_path = _csv(tmp_path, df, "original.csv")
    changed_path = _csv(tmp_path, changed, "changed.csv")
    planner_inputs = []
    original_generate = harness.generate_plan

    def capture(profile, config):
        planner_inputs.append(profile.model_dump())
        return original_generate(profile, config)

    monkeypatch.setattr(harness, "generate_plan", capture)
    first = harness.run(
        RunConfig(dataset=str(original_path), target="y", task=TaskType.REGRESSION),
        tmp_path / "runs",
        f"first-{runner}",
        runner=runner,
    )
    second = harness.run(
        RunConfig(dataset=str(changed_path), target="y", task=TaskType.REGRESSION),
        tmp_path / "runs",
        f"second-{runner}",
        runner=runner,
    )

    assert planner_inputs[0] == planner_inputs[1]
    assert first.summary["profile"] == second.summary["profile"]
    assert first.summary["selection"] == second.summary["selection"]
    assert first.summary["plan"] == second.summary["plan"]
    assert first.summary["stages"].count("plan") == second.summary["stages"].count("plan") == 1
    assert len(first.summary["results"]) == len(second.summary["results"]) == 2
    assert first.summary["results"] != second.summary["results"]


def test_final_answer_leads_with_f1_on_imbalanced_classes(tmp_path):
    # About 1 in 9 rows is "yes": imbalanced, so the run is graded on F1, not accuracy.
    rng = np.random.default_rng(2)
    x = rng.normal(size=200)
    df = pd.DataFrame({"x": x, "label": np.where(x > 1.2, "yes", "no")})
    result = _run(tmp_path, _csv(tmp_path, df), target="label")

    assert result.status == "completed"
    assert result.summary["final_answer"]["headline_metric"] == "f1_macro"
    assert result.summary["reviews"][-1] == {
        **result.summary["reviews"][-1],
        "gate": "final_answer",
        "decision": "accept",
    }


def test_skewed_regression_target_is_fit_on_log1p(tmp_path):
    # Price-like target: multiplicative effects, long right tail (skew well above 1).
    rng = np.random.default_rng(0)
    n = 300
    hp = rng.uniform(100, 800, n)
    brand = rng.choice(["a", "b", "c"], n)
    price = np.exp(8 + hp / 200 + (brand == "a") * 0.5 + rng.normal(0, 0.3, n))
    path = _csv(tmp_path, pd.DataFrame({"hp": hp, "brand": brand, "price": price}))

    result = _run(tmp_path, path, target="price")

    assert result.summary["target_transform"] == "log1p"
    with JsonlRunStore(tmp_path / "runs") as store:
        decisions = [s.event.payload for s in store.read("r1") if s.event.kind == "decision"]
    assert {"target_transform": "log1p", "reason": "skewed target"} in decisions
    assert result.status == "completed", result.summary
    report = (result.run_dir / "report.md").read_text(encoding="utf-8")
    assert "- Target: fit on log1p(price)" in report


def test_unskewed_or_classification_target_is_left_alone(cars_csv, tmp_path):
    result = _run(tmp_path, cars_csv, target="price")

    assert result.summary["target_transform"] == "none"


def _kaggle(files):
    def download(ref, folder):
        for name, df in files.items():
            df.to_csv(folder / name, index=False)

    return download


def test_kaggle_ref_runs_end_to_end(cars_csv, tmp_path):
    cars = pd.read_csv(cars_csv)
    result = harness.run(
        RunConfig(dataset="owner/cars", target="price"),
        tmp_path / "runs",
        "k1",
        downloader=_kaggle({"cars.csv": cars}),
    )

    assert result.status == "completed"
    manifest = json.loads((result.run_dir / "manifest.json").read_text(encoding="utf-8"))
    assert (manifest["kind"], manifest["kaggle_ref"]) == ("kaggle", "owner/cars")
    assert "Kaggle: `owner/cars`" in (result.run_dir / "report.md").read_text(encoding="utf-8")


def test_kaggle_dataset_with_several_csvs_needs_input(cars_csv, tmp_path):
    cars = pd.read_csv(cars_csv)
    result = harness.run(
        RunConfig(dataset="owner/cars", target="price"),
        tmp_path / "runs",
        "k2",
        downloader=_kaggle({"train.csv": cars, "test.csv": cars}),
    )

    assert result.status == "needs_input"
    assert "owner/cars/<file.csv>" in result.summary["message"]


def test_missing_kaggle_token_is_a_configuration_failure(tmp_path):
    def no_token(ref, folder):
        raise datasets.DatasetError("configuration", "Kaggle isn't set up.")

    result = harness.run(
        RunConfig(dataset="owner/cars", target="price"), tmp_path / "runs", "k3", no_token
    )

    assert result.summary["failure_class"] == "configuration"


def test_windows_1252_csv_is_read_and_recorded(tmp_path):
    # Byte 0x96 is an en dash in cp1252 and invalid in UTF-8, like Kaggle files saved by Excel.
    dash = b"\x96"
    sizes = [(i * 7) % 40 + 1 for i in range(40)]
    lines = [b"size,doors,price"]
    lines += [
        f"{s},".encode() + (b"2" if s % 2 else b"4") + dash + f"door,{1000 + 25 * s}".encode()
        for s in sizes
    ]
    path = tmp_path / "excel.csv"
    path.write_bytes(b"\n".join(lines) + b"\n")

    result = _run(tmp_path, path, target="price")

    assert result.status != "failed", result.summary.get("message")
    assert result.summary["profile"]["categorical_columns"] == ["doors"]
    manifest = json.loads((result.run_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["encoding"] == "cp1252"


def test_report_lists_profiling_recommendations(tmp_path):
    rng = np.random.default_rng(4)
    x = rng.normal(size=60)
    # A long right tail, so profiling recommends a log target.
    df = pd.DataFrame({"x": x, "y": np.exp(2 * x + rng.normal(scale=0.2, size=60)) * 1000})
    result = _run(tmp_path, _csv(tmp_path, df), target="y")

    report = (result.run_dir / "report.md").read_text(encoding="utf-8")
    assert "## Recommendations from profiling" in report
    assert "log1p" in report


# ---------- stage functions and the graph runner (#46) ----------


def test_stages_match_the_graph_nodes():
    """Each graph node has a stage function with its name, in the same order."""
    assert [name for name, _ in harness.STAGES] == list(NODE_ORDER)
    for name, stage in harness.STAGES:
        assert getattr(harness, name) is stage


def test_stages_can_be_called_one_at_a_time(cars_csv, tmp_path):
    """What a graph node does: call one stage with the context, then route."""
    store = JsonlRunStore(tmp_path)
    run_id = store.create_run("one")
    ctx = harness.RunContext(
        store=store,
        state=WorkflowState(run_id=run_id, config=RunConfig(dataset=str(cars_csv), target="price")),
        run_dir=tmp_path / run_id,
        cache=tmp_path / "datasets",
    )
    with store:
        harness.ingest(ctx)
        harness.profile(ctx)
        harness.frame_task(ctx)
        harness.plan(ctx)
        decision = harness.review_plan(ctx)

    assert decision.value == "accept"
    assert ctx.plan is not None and ctx.plan.baseline == "DummyRegressor"


def test_a_stage_out_of_order_is_an_error(cars_csv, tmp_path):
    store = JsonlRunStore(tmp_path)
    run_id = store.create_run("early")
    ctx = harness.RunContext(
        store=store,
        state=WorkflowState(run_id=run_id, config=RunConfig(dataset=str(cars_csv))),
        run_dir=tmp_path / run_id,
        cache=tmp_path / "datasets",
    )
    with store, pytest.raises(RuntimeError, match="out of order"):
        harness.prepare_and_search(ctx)


def test_graph_runner_walks_the_graph(cars_csv, tmp_path):
    result = harness.run(
        RunConfig(dataset=str(cars_csv), target="price"), tmp_path / "runs", "g1", runner="graph"
    )

    assert result.summary["runner"] == "graph"
    assert result.status == "completed"
    assert result.summary["stages"] == list(NODE_ORDER)
    assert (result.run_dir / "report.md").exists()


def test_graph_runner_pause_is_needs_input(cars_csv, tmp_path):
    result = harness.run(RunConfig(dataset=str(cars_csv)), tmp_path / "runs", "g2", runner="graph")

    assert result.status == "needs_input"


def test_graph_and_linear_runners_agree(cars_csv, tmp_path):
    """Same stages, results and outcome from both runners (#46)."""
    config = RunConfig(dataset=str(cars_csv), target="price")
    linear = harness.run(config, tmp_path / "runs", "lin", runner="linear").summary
    graph = harness.run(config, tmp_path / "runs", "gra", runner="graph").summary

    for key in ("status", "stages", "results", "final_answer"):
        assert graph.get(key) == linear.get(key), key


# ---------- resume after ask_user ----------


def _pending(result):
    snapshot = json.loads((result.run_dir / "scratchpad.json").read_text(encoding="utf-8"))
    return snapshot["pending"]


@pytest.mark.parametrize("runner", ["linear", "graph"])
def test_pause_saves_the_question_as_pending(cars_csv, tmp_path, runner):
    result = harness.run(RunConfig(dataset=str(cars_csv)), tmp_path / "runs", "p", runner=runner)

    assert _pending(result) == [
        {"node": "ask_user", "fields": {"question": result.summary["message"]}}
    ]


@pytest.mark.parametrize("runner", ["linear", "graph"])
def test_resume_with_the_target_completes(cars_csv, tmp_path, runner):
    root = tmp_path / "runs"
    paused = harness.run(RunConfig(dataset=str(cars_csv)), root, "p", runner=runner)

    result = harness.run(RunConfig(dataset=str(cars_csv), target="price"), root, "p", runner=runner)

    assert result.status == "completed"
    assert result.summary["stages"] == ["ingest", "profile", "frame_task", "ask_user", *STAGES]
    assert result.summary["answer"] == {
        "question": paused.summary["message"],
        "target": "price",
        "task": None,
    }
    assert _pending(result) == []
    store = JsonlRunStore(root)
    events = list(store.read("p"))
    assert [e.seq for e in events] == list(range(len(events)))
    assert any(e.event.kind == "decision" and e.event.payload["target"] == "price" for e in events)


def test_resumed_runners_agree(cars_csv, tmp_path):
    root = tmp_path / "runs"
    summaries = {}
    for runner in ("linear", "graph"):
        harness.run(RunConfig(dataset=str(cars_csv)), root, runner, runner=runner)
        config = RunConfig(dataset=str(cars_csv), target="price")
        summaries[runner] = harness.run(config, root, runner, runner=runner).summary

    for key in ("status", "stages", "results", "final_answer", "answer"):
        assert summaries["graph"].get(key) == summaries["linear"].get(key), key


def test_resumed_run_matches_a_fresh_run(cars_csv, tmp_path):
    root = tmp_path / "runs"
    fresh = harness.run(RunConfig(dataset=str(cars_csv), target="price"), root, "fresh")
    harness.run(RunConfig(dataset=str(cars_csv)), root, "p")
    resumed = harness.run(RunConfig(dataset=str(cars_csv), target="price"), root, "p")

    for key in ("results", "selection", "final_answer", "framing"):
        assert resumed.summary[key] == fresh.summary[key], key


def test_resume_with_the_task_answers_an_ambiguous_target(tmp_path):
    df = pd.DataFrame({"x": [i * 0.7 % 5 for i in range(30)], "rating": [1, 2, 3, 4, 5] * 6})
    path = _csv(tmp_path, df)
    assert _run(tmp_path, path, "a", target="rating").status == "needs_input"

    result = _run(tmp_path, path, "a", target="rating", task=TaskType.REGRESSION)

    # x is noise, so the outcome gate rejects the model; the point is that it got there.
    assert result.status != "needs_input"
    assert result.summary["framing"]["task_type"] == "regression"
    assert result.summary["answer"]["task"] == "regression"


def test_resume_without_an_answer_is_refused_and_stays_paused(cars_csv, tmp_path):
    paused = _run(tmp_path, cars_csv, "p")

    with pytest.raises(harness.StageError, match="waiting for an answer: Which column"):
        _run(tmp_path, cars_csv, "p")
    assert _run(tmp_path, cars_csv, "p", target="price").status == "completed"
    assert paused.status == "needs_input"


def test_resume_that_changes_other_flags_is_refused(cars_csv, tmp_path):
    _run(tmp_path, cars_csv, "p")

    with pytest.raises(harness.StageError, match="Different: --max-iterations, --seed"):
        _run(tmp_path, cars_csv, "p", target="price", seed=7, max_iterations=2)


def test_an_answer_that_does_not_settle_it_pauses_again(tmp_path):
    df = pd.DataFrame({"x": [i * 0.7 % 5 for i in range(30)], "rating": [1, 2, 3, 4, 5] * 6})
    path = _csv(tmp_path, df)
    _run(tmp_path, path, "a")

    again = _run(tmp_path, path, "a", target="rating")

    assert again.status == "needs_input"
    assert "--task" in again.summary["message"]
    assert _pending(again)[0]["fields"]["question"] == again.summary["message"]


def test_a_dataset_question_is_not_resumable(cars_csv, tmp_path):
    cars = pd.read_csv(cars_csv)
    downloader = _kaggle({"train.csv": cars, "test.csv": cars})
    config = RunConfig(dataset="owner/cars", target="price")
    first = harness.run(config, tmp_path / "runs", "k", downloader=downloader)

    assert first.status == "needs_input"
    assert _pending(first) == []
    assert "resume_state_file" not in first.summary
    with pytest.raises(harness.StageError, match="isn't waiting for an answer"):
        harness.run(config, tmp_path / "runs", "k", downloader=downloader)


def test_text_target_that_partly_fails_to_parse_still_runs(tmp_path):
    # Regression for the Kaggle cars dataset: "$" prices are coerced to numbers after the
    # split is fixed (ADR 0006). A few unparseable prices become missing then, and those
    # rows must be dropped instead of reaching the fit as NaN.
    rng = np.random.default_rng(0)
    size = rng.uniform(1, 5, 80)
    price = [f"${int(20000 + 8000 * s):,}" for s in size]
    price[3] = price[41] = "Call for price"
    csv = tmp_path / "cars.csv"
    pd.DataFrame({"engine": size, "doors": rng.integers(2, 5, 80), "price": price}).to_csv(
        csv, index=False
    )

    result = _run(tmp_path, csv, target="price")

    assert result.status == "completed", result.summary.get("message")


def test_exact_duplicate_rows_are_dropped_before_the_split(tmp_path):
    # The mentor review's case (2026-12-08): 30 random rows, each repeated 6 times, with
    # a target that is pure noise. Copies split across training and test scored R² 0.997.
    # With the copies dropped there is nothing to memorize, so the gate must not accept.
    rng = np.random.default_rng(103)
    rows = pd.DataFrame(
        {
            "signal_a": rng.normal(size=30),
            "signal_b": rng.normal(size=30),
            "outcome": rng.normal(size=30),
        }
    )
    path = _csv(tmp_path, rows.loc[np.repeat(np.arange(30), 6)])

    result = _run(tmp_path, path, target="outcome", task=TaskType.REGRESSION)

    assert result.summary["duplicate_rows_dropped"] == 150
    assert result.status != "completed"
    split = result.summary["execution"]["split"]
    assert split["n_train"] + split["n_test"] == 30
    report = (result.run_dir / "report.md").read_text(encoding="utf-8")
    assert "Dropped 150 exact duplicate row(s)" in report


def test_data_without_duplicates_reports_none(cars_csv, tmp_path):
    result = _run(tmp_path, cars_csv, target="price")

    assert "duplicate_rows_dropped" not in result.summary
    assert "## Duplicate rows" not in (result.run_dir / "report.md").read_text(encoding="utf-8")
