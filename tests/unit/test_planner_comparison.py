"""Tests for the planner comparison driver (Area A).

Most tests use a fake `run_fn`, so they check the driver's bookkeeping without
fitting models or calling Gemini. One test runs the real harness offline to prove
no API is touched even when a key is set.
"""

import csv
from pathlib import Path

import pytest

from kaggle_ml_agent import planner_comparison as pc
from kaggle_ml_agent.agents import workflow_harness as harness


def _summary(task="regression", status="completed", model_score=40.0, base_score=60.0, **extra):
    metric = "mae" if task == "regression" else "f1_macro"
    summary = {
        "seed": 42,
        "input": {"sha256": "abc"},
        "stages": ["ingest", "profile", "frame_task", "plan", "review_plan"],
        "reviews": [{"gate": "plan", "decision": "accept"}],
        "execution": {
            "split": {"n_train": 80, "n_test": 20},
            "cv_folds": 5,
            "charged_combinations": 6,
        },
        "results": [
            {"model": "Dummy", "is_baseline": True, "test": {metric: base_score}, "cv_mean": {}},
            {
                "model": "Ridge",
                "is_baseline": False,
                "test": {metric: model_score},
                "cv_mean": {metric: model_score + 1},
            },
        ],
        "status": status,
    }
    summary.update(extra)
    return summary


class FakeRun:
    """Stands in for `workflow_harness.run` and remembers every call."""

    def __init__(self, summary_for=None):
        self.calls = []
        self.summary_for = summary_for or (lambda config: _summary())

    def __call__(self, config, root, run_id=None, runner="linear"):
        self.calls.append({"config": config, "root": root, "run_id": run_id, "runner": runner})
        summary = self.summary_for(config)
        return harness.RunResult(
            run_id=f"run{len(self.calls)}",
            run_dir=Path(root) / f"run{len(self.calls)}",
            status=summary["status"],
            summary=summary,
        )


def _dataset(tmp_path, task="regression", name="d"):
    path = tmp_path / f"{name}.csv"
    path.write_text("x,y\n1,2\n", encoding="utf-8")
    return pc.Dataset(name, path, "y", task, "test data")


def test_every_mode_gets_the_same_data_seed_and_runner(tmp_path):
    fake = FakeRun()
    pc.compare([_dataset(tmp_path)], pc.build_modes(), tmp_path, live=True, seed=7, run_fn=fake)

    configs = [c["config"] for c in fake.calls]
    assert len(configs) == 3
    assert {c.dataset for c in configs} == {str(tmp_path / "d.csv")}
    assert {c.target for c in configs} == {"y"}
    assert {c.seed for c in configs} == {7}
    # Graph for every mode, so only the planner changes.
    assert {c["runner"] for c in fake.calls} == {"graph"}
    # The store picks the id, so repeats can't collide.
    assert {c["run_id"] for c in fake.calls} == {None}
    assert [(c.provider, c.max_iterations) for c in configs] == [
        ("none", 1),
        ("gemini", 1),
        ("gemini", 3),
    ]


def test_offline_skips_gemini_but_still_lists_it(tmp_path, monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    fake = FakeRun()
    cases = pc.compare([_dataset(tmp_path)], pc.build_modes(), tmp_path, live=False, run_fn=fake)

    assert [c["config"].provider for c in fake.calls] == ["none"]
    assert [(c.mode, c.status) for c in cases] == [
        ("rules-1", "completed"),
        ("gemini-1", "skipped"),
        ("gemini-revise", "skipped"),
    ]
    assert "--live" in cases[1].note


def test_offline_run_never_reaches_gemini_even_with_a_key(cars_csv, tmp_path, monkeypatch):
    # The real harness, offline. If anything tried to plan with Gemini it would hit
    # this and the case would come back failed instead of completed.
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")

    async def no_gemini(*args, **kwargs):
        raise AssertionError("Gemini was called in an offline comparison")

    monkeypatch.setattr(harness, "_gemini_plan", no_gemini)
    cars = pc.Dataset("cars", cars_csv, "price", "regression", "fixture")
    cases = pc.compare([cars], pc.build_modes(), tmp_path / "runs", live=False)

    rules = cases[0]
    assert rules.status == "completed"
    assert rules.api_calls == 0
    assert rules.metric == "mae"
    assert rules.final_score is not None
    assert [c.status for c in cases[1:]] == ["skipped", "skipped"]


def test_rejected_and_failed_runs_are_kept(tmp_path):
    def summary_for(config):
        if config.provider == "none":
            return _summary(status="rejected", results=[])
        return _summary(status="failed", message="Gemini returned HTTP 503.", results=[])

    cases = pc.compare(
        [_dataset(tmp_path)], pc.build_modes(), tmp_path, live=True, run_fn=FakeRun(summary_for)
    )

    assert [c.status for c in cases] == ["rejected", "failed", "failed"]
    assert all(c.final_score is None and c.improvement is None for c in cases)
    assert cases[1].note == "Gemini returned HTTP 503."


def test_a_crash_becomes_an_error_row_and_the_rest_still_run(tmp_path):
    fake = FakeRun()

    def crashes_once(config, root, run_id=None, runner="linear"):
        if config.provider == "gemini" and config.max_iterations == 1:
            raise RuntimeError("secret-key-in-message")
        return fake(config, root, run_id, runner)

    cases = pc.compare(
        [_dataset(tmp_path)], pc.build_modes(), tmp_path, live=True, run_fn=crashes_once
    )

    assert [c.status for c in cases] == ["completed", "error", "completed"]
    # Class name only, never the exception text (ADR 0008).
    assert cases[1].note == "RuntimeError before the run finished."
    assert "secret" not in cases[1].note
    assert cases[1].elapsed_s is not None


@pytest.mark.parametrize(
    ("task", "model", "base", "expected"),
    [
        ("regression", 40.0, 60.0, 20.0),  # MAE: lower is better, so 60 - 40
        ("classification", 0.8, 0.5, 0.3),  # F1: higher is better, so 0.8 - 0.5
    ],
)
def test_improvement_is_positive_when_the_model_wins(tmp_path, task, model, base, expected):
    fake = FakeRun(lambda config: _summary(task=task, model_score=model, base_score=base))
    case = pc.compare(
        [_dataset(tmp_path, task)], pc.build_modes()[:1], tmp_path, live=False, run_fn=fake
    )[0]

    assert case.metric == ("mae" if task == "regression" else "f1_macro")
    assert case.improvement == pytest.approx(expected)
    assert case.dev_cv_score == pytest.approx(model + 1)


def test_an_undefined_metric_is_none_not_a_guess(tmp_path):
    fake = FakeRun(lambda config: _summary(task="classification", model_score=None))
    cases = pc.compare(
        [_dataset(tmp_path, "classification")], pc.build_modes(), tmp_path, live=True, run_fn=fake
    )

    assert cases[0].final_score is None
    assert cases[0].improvement is None
    text = pc.render_markdown(cases, [_dataset(tmp_path, "classification")], True, 42)
    assert "n/a" in text


def test_a_message_cannot_break_the_markdown_table(tmp_path):
    fake = FakeRun(lambda config: _summary(status="failed", message="bad | value\nline 2"))
    cases = pc.compare(
        [_dataset(tmp_path)], pc.build_modes()[:1], tmp_path, live=False, run_fn=fake
    )

    text = pc.render_markdown(cases, [_dataset(tmp_path)], False, 42)
    row = next(line for line in text.splitlines() if line.startswith("| d | rules-1 | 1 |"))
    assert "bad \\| value line 2" in row


def test_attempts_and_plan_acceptance_come_from_the_summary(tmp_path):
    def revised(config):
        return _summary(
            stages=["plan", "review_plan", "plan", "review_plan", "prepare_and_search"],
            reviews=[
                {"gate": "plan", "decision": "revise"},
                {"gate": "plan", "decision": "accept"},
            ],
            planner_calls=[{"requested_model": "m"}, {"requested_model": "m"}],
            planner_model="gemini-test",
            planner_model_version="gemini-test-001",
        )

    case = pc.compare(
        [_dataset(tmp_path)], pc.build_modes()[2:], tmp_path, live=True, run_fn=FakeRun(revised)
    )[0]

    assert case.attempts == 2
    assert case.plan_accepted is True
    assert case.api_calls == 2
    assert case.requested_model == "gemini-test"
    assert case.resolved_model == "gemini-test-001"


def test_output_order_is_dataset_then_mode_then_repeat(tmp_path):
    datasets = [_dataset(tmp_path, name="a"), _dataset(tmp_path, name="b")]
    cases = pc.compare(datasets, pc.build_modes(), tmp_path, live=True, repeats=2, run_fn=FakeRun())

    order = [(c.dataset, c.mode, c.repeat) for c in cases]
    expected = [
        (d, m, r)
        for d in ("a", "b")
        for m in ("rules-1", "gemini-1", "gemini-revise")
        for r in (1, 2)
    ]
    assert order == expected


def test_repeats_below_one_is_refused(tmp_path):
    with pytest.raises(ValueError, match="at least 1"):
        pc.compare([_dataset(tmp_path)], pc.build_modes(), tmp_path, live=False, repeats=0)


@pytest.mark.parametrize("args", [["--repeats", "0"], ["--max-attempts", "1"]])
def test_bad_limits_are_usage_errors(args):
    with pytest.raises(SystemExit) as exc:
        pc.build_parser().parse_args(args)
    assert exc.value.code == 2


def test_mismatched_inputs_are_reported(tmp_path):
    def summary_for(config):
        # Pretend the Gemini runs read a different file and split differently.
        if config.provider == "gemini":
            return _summary(input={"sha256": "zzz"}, execution={"split": {"n_test": 25}})
        return _summary()

    cases = pc.compare(
        [_dataset(tmp_path)], pc.build_modes(), tmp_path, live=True, run_fn=FakeRun(summary_for)
    )

    problems = pc.check_same_inputs(cases)
    assert any("different files" in p for p in problems)
    assert any("different holdouts" in p for p in problems)
    assert pc.check_same_inputs(cases[:1]) == []


def test_aggregate_counts_every_status(tmp_path):
    def summary_for(config):
        return _summary(status="rejected", results=[]) if config.max_iterations == 3 else _summary()

    cases = pc.compare(
        [_dataset(tmp_path)],
        pc.build_modes(),
        tmp_path,
        live=True,
        repeats=2,
        run_fn=FakeRun(summary_for),
    )
    rows = {row["mode"]: row for row in pc.aggregate(cases)}

    assert rows["rules-1"]["completed"] == 2
    assert rows["rules-1"]["mean_improvement"] == pytest.approx(20.0)
    assert rows["gemini-revise"]["rejected"] == 2
    assert rows["gemini-revise"]["mean_final"] is None


def test_session_folders_never_overwrite(tmp_path):
    first = pc.new_session_dir(tmp_path)
    second = pc.new_session_dir(tmp_path)

    assert first != second
    assert first.is_dir() and second.is_dir()


def test_main_writes_csv_and_markdown(tmp_path, monkeypatch):
    monkeypatch.delenv("GEMINI_MODEL", raising=False)
    fake = FakeRun()

    assert pc.main(["--out", str(tmp_path)], run_fn=fake) == 0

    session = next(tmp_path.iterdir())
    with (session / "results.csv").open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    # Two datasets times three modes, offline: two ran, four skipped.
    assert len(rows) == 6
    assert [r["status"] for r in rows].count("skipped") == 4
    text = (session / "results.md").read_text(encoding="utf-8")
    assert "## Summary by mode" in text
    assert "Gemini results are pending" in text
    assert (session / "data" / "imbalanced_churn.csv").is_file()


def test_main_exit_code_is_1_only_when_a_case_crashes(tmp_path):
    def always_crashes(config, root, run_id=None, runner="linear"):
        raise RuntimeError("boom")

    assert pc.main(["--out", str(tmp_path)], run_fn=always_crashes) == 1


def test_live_warns_when_the_model_is_not_pinned(tmp_path, monkeypatch, capsys):
    monkeypatch.delenv("GEMINI_MODEL", raising=False)
    monkeypatch.setattr(pc, "load_dotenv", lambda *args, **kwargs: None)

    pc.main(["--out", str(tmp_path), "--live"], run_fn=FakeRun())

    assert "GEMINI_MODEL is not set" in capsys.readouterr().err


def test_imbalanced_dataset_is_actually_imbalanced(tmp_path):
    datasets = {d.name: d for d in pc.write_datasets(tmp_path)}

    with datasets["imbalanced_churn"].path.open(encoding="utf-8") as f:
        labels = [row["churned"] for row in csv.DictReader(f)]
    share = labels.count("yes") / len(labels)
    # Below the plan gate's 20% cutoff, so the gate treats it as imbalanced.
    assert 0.08 < share < 0.20
