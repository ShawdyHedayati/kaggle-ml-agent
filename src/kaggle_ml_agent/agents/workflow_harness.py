"""Glue between the CLI and the pipeline: run store, input manifest, artifacts.

Owner: Area E (Shawdy).
Requirements: FR-002 (input manifest), FR-018 (events), FR-021 (artifact bundle),
FR-023 (failure classes), NFR-004 (seed), NFR-014.

`run` drives one run with a linear runner: the same stages as the graph
(`NODE_ORDER`), called in order, with no LLM. It is a stopgap so the deterministic
pipeline runs end to end before the graph's nodes are wired to the real tools. Each
stage is its own function, so a graph node can call the same code later, and the
harness can switch to `run_workflow` without changing the CLI or the artifacts.

Every stage appends events to the run's JSONL log through the `RunStore`, and the run
folder ends up with:

    <root>/<run_id>/
        execution_memory.jsonl   events (Area D)
        scratchpad.json          final snapshot (Area D)
        manifest.json            input file, size, SHA-256 (FR-002)
        summary.json             everything below, machine readable
        report.md                the same, for people
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import pandas as pd

from kaggle_ml_agent import datasets
from kaggle_ml_agent.agents.llm_models import ExecutionPlan
from kaggle_ml_agent.agents.models import (
    Decision,
    Event,
    RunConfig,
    RunOutcome,
    SupervisorReview,
    TaskType,
    WorkflowState,
)
from kaggle_ml_agent.agents.plan_generator import (
    ProfileInput,
    generate_plan,
    profile_input_from,
)
from kaggle_ml_agent.agents.supervisors import (
    EvaluationInput,
    offline_summary,
    review_final_answer,
    review_outcome,
    review_plan,
    review_pre_execution,
)
from kaggle_ml_agent.memory.jsonl_memory import JsonlRunStore
from kaggle_ml_agent.memory.repository import RunStore
from kaggle_ml_agent.ml_tools.eda import (
    SKEW_WARNING,
    coerce_numeric_columns,
    load_csv,
    profile_dataset,
)
from kaggle_ml_agent.ml_tools.framing import infer_task
from kaggle_ml_agent.ml_tools.metrics import evaluate
from kaggle_ml_agent.ml_tools.modeling import ESTIMATORS, search_and_fit
from kaggle_ml_agent.ml_tools.preprocessing import build_preprocessor, split_data
from kaggle_ml_agent.ml_tools.schemas import (
    DatasetProfile,
    EvaluationReport,
    PreprocessingConfig,
    TargetTransform,
    TaskInference,
)

# Kaggle downloads go under the store root, reused across runs.
DATASET_CACHE = "datasets"
MANIFEST_FILE = "manifest.json"
# Tried in order. Plenty of Kaggle CSVs were saved by Excel on Windows (cp1252), and
# latin-1 accepts any byte, so it is the last resort.
ENCODINGS = ("utf-8-sig", "cp1252", "latin-1")
SUMMARY_FILE = "summary.json"
REPORT_FILE = "report.md"

# FR-023. What kind of problem stopped the run, so the user knows who has to act.
FailureClass = Literal["input", "configuration", "model", "internal"]

# Exit codes the CLI returns. 2 is argparse's usage error, so it is not reused here.
EXIT_CODES: dict[str, int] = {
    "completed": 0,
    "rejected": 1,
    "needs_input": 3,
    "failed": 4,
}


class StageError(Exception):
    """A stage could not finish. Carries the FR-023 failure class."""

    def __init__(self: StageError, failure_class: FailureClass, message: str) -> None:
        """Create the error.

        Args:
            failure_class: Who has to act: the user's data or flags, or the code.
            message: What went wrong, in words the user can act on.
        """
        super().__init__(message)
        self.failure_class = failure_class


class NeedsInputError(Exception):
    """The run needs an answer from the user before it can go on (FR-6.2)."""


@dataclass
class RunResult:
    """What `run` hands back to the CLI.

    Attributes:
        run_id: The run's id in the store.
        run_dir: The run's folder, holding the artifacts.
        status: `completed`, `rejected`, `needs_input` or `failed`.
        summary: The same content as `summary.json`.
    """

    run_id: str
    run_dir: Path
    status: str
    summary: dict[str, Any] = field(default_factory=dict)

    @property
    def exit_code(self: RunResult) -> int:
        """Process exit code for this status."""
        return EXIT_CODES[self.status]


@dataclass
class _Run:
    """Everything one run carries between stages."""

    store: RunStore
    state: WorkflowState
    run_dir: Path
    summary: dict[str, Any] = field(default_factory=dict)

    def enter(self: _Run, stage: str) -> None:
        previous = self.state.current_stage if self.state.state_history else None
        self.state.current_stage = stage
        self.state.state_history.append({"stage": stage, "iteration": self.state.current_iteration})
        self.emit("transition", {"from": previous, "to": stage})

    def emit(self: _Run, kind: str, payload: dict[str, Any]) -> None:
        self.store.append_event(
            Event(
                run_id=self.state.run_id,
                stage=self.state.current_stage,
                kind=kind,
                payload=payload,
            )
        )

    def review(self: _Run, review: SupervisorReview) -> SupervisorReview:
        self.state.validation_critique_log.append(review)
        self.emit("review", review.model_dump(mode="json"))
        self.summary.setdefault("reviews", []).append(review.model_dump(mode="json"))
        return review


def sha256_of(path: Path) -> str:
    """Hash a file in chunks, so large datasets don't have to fit in memory.

    Args:
        path: The file.

    Returns:
        Hex SHA-256 digest.
    """
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_manifest(path: Path, source: str) -> dict[str, Any]:
    """FR-002 record of the exact input file the run used.

    Args:
        path: Local path of the dataset file.
        source: What the user passed to `--dataset`.

    Returns:
        Path, source, size and SHA-256 of the file.
    """
    return {
        "source": source,
        "path": str(path),
        "file_name": path.name,
        "size_bytes": path.stat().st_size,
        "sha256": sha256_of(path),
        "recorded_at": datetime.now(UTC).isoformat(),
    }


def _write_json(path: Path, data: dict[str, Any]) -> None:
    path.write_text(json.dumps(data, indent=2, default=str) + "\n", encoding="utf-8")


def _read_csv(path: Path) -> tuple[pd.DataFrame, str]:
    """Load the CSV with the first encoding in `ENCODINGS` that fits it."""
    for encoding in ENCODINGS:
        try:
            return load_csv(path, encoding=encoding), encoding
        except UnicodeDecodeError:
            continue
        except (ValueError, pd.errors.ParserError) as exc:
            raise StageError("input", f"Could not read {path.name}: {exc}") from exc
    raise StageError("input", f"Could not read {path.name}: unknown text encoding")


def _ingest(
    run: _Run, config: RunConfig, cache: Path, downloader: datasets.Downloader
) -> tuple[pd.DataFrame, Path]:
    run.enter("ingest")
    try:
        resolved = datasets.resolve(config.dataset, cache, downloader)
    except datasets.ChooseFileError as exc:
        raise NeedsInputError(str(exc)) from exc
    except datasets.DatasetError as exc:
        kind: FailureClass = "configuration" if exc.kind == "configuration" else "input"
        raise StageError(kind, str(exc)) from exc
    path = resolved.path
    if resolved.source == "kaggle":
        run.emit(
            "tool_call",
            {
                "tool": "kaggle_download",
                "ref": resolved.kaggle_ref,
                "downloaded": resolved.downloaded,
                "file": path.name,
            },
        )
    manifest = build_manifest(path, config.dataset)
    manifest.update(
        kind=resolved.source,
        kaggle_ref=resolved.kaggle_ref,
        dataset_files=list(resolved.files),
    )
    df, encoding = _read_csv(path)
    if encoding != ENCODINGS[0]:
        run.emit("warning", {"file": path.name, "encoding": encoding, "reason": "not UTF-8"})
    manifest.update(encoding=encoding)
    manifest.update(n_rows=len(df), n_columns=df.shape[1], columns=[str(c) for c in df.columns])
    _write_json(run.run_dir / MANIFEST_FILE, manifest)
    run.emit("artifact", {"file": MANIFEST_FILE, "sha256": manifest["sha256"]})
    run.summary["input"] = {
        k: manifest[k] for k in ("file_name", "sha256", "n_rows", "n_columns", "kaggle_ref")
    }
    return df, path


def _profile(
    run: _Run, df: pd.DataFrame, target: str | None
) -> tuple[pd.DataFrame, DatasetProfile]:
    run.enter("profile")
    try:
        profile = profile_dataset(df, target=target)
        # Numbers stored as text ("$161,000") are converted once, then profiled again.
        if profile.numeric_like_text_columns:
            df, reports = coerce_numeric_columns(df, profile.numeric_like_text_columns)
            run.emit(
                "tool_call",
                {"tool": "coerce_numeric_columns", "reports": [r.model_dump() for r in reports]},
            )
            run.summary["coerced_columns"] = [r.model_dump() for r in reports]
            profile = profile_dataset(df, target=target)
    except ValueError as exc:
        raise StageError("input", str(exc)) from exc
    run.emit(
        "tool_call",
        {
            "tool": "profile_dataset",
            "n_rows": profile.n_rows,
            "excluded_columns": profile.excluded_columns,
            "recommendations": profile.recommendations,
        },
    )
    run.summary["profile"] = {
        "n_rows": profile.n_rows,
        "n_columns": profile.n_columns,
        "numeric_columns": profile.numeric_columns,
        "categorical_columns": profile.categorical_columns,
        "excluded_columns": profile.excluded_columns,
        "observations": profile.observations,
        "recommendations": profile.recommendations,
    }
    return df, profile


def _frame_task(run: _Run, profile: DatasetProfile, config: RunConfig) -> TaskInference:
    run.enter("frame_task")
    if config.target is None:
        usable = profile.numeric_columns + profile.categorical_columns
        raise NeedsInputError(f"Which column is the target? Pass --target. Columns: {usable}")
    try:
        framing = infer_task(profile, task=config.task)
    except ValueError as exc:
        raise StageError("input", str(exc)) from exc
    if framing.needs_confirmation:
        raise NeedsInputError(
            f"{framing.reason}. Pass --task regression or --task classification to confirm."
        )
    run.emit("tool_call", {"tool": "infer_task", **framing.model_dump(mode="json")})
    run.summary["framing"] = {
        "task_type": framing.task_type.value,
        "target": framing.target_column,
        "reason": framing.reason,
        "evidence": framing.evidence,
    }
    return framing


def _plan(run: _Run, planner_input: ProfileInput, config: RunConfig) -> ExecutionPlan:
    run.enter("plan")
    try:
        plan = generate_plan(planner_input, config)
    except NotImplementedError as exc:
        raise StageError(
            "configuration",
            f"--provider {config.provider} can't run from the CLI yet. Use --provider none.",
        ) from exc
    run.emit("tool_call", {"tool": "generate_plan", "plan": plan.model_dump(mode="json")})
    run.summary["plan"] = {
        "baseline": plan.baseline,
        "candidates": [c.estimator for c in plan.candidates],
        "cv": f"{plan.cv.strategy}, {plan.cv.n_splits} folds",
        "scoring": plan.cv.scoring,
    }
    return plan


def _review_plan(
    run: _Run, plan: ExecutionPlan, planner_input: ProfileInput, path: Path, config: RunConfig
) -> bool:
    run.enter("review_plan")
    plan_review = run.review(review_plan(plan, planner_input, config, run.state.current_iteration))
    pre_review = run.review(review_pre_execution(path, plan))
    # The offline planner returns the same plan every time, so a revise can't be fixed
    # by planning again. The run ends with the gate's evidence instead of looping.
    return plan_review.decision is Decision.ACCEPT and pre_review.decision is Decision.ACCEPT


def _target_transform(profile: DatasetProfile, framing: TaskInference) -> TargetTransform:
    """Fit on log1p(target) when a regression target is heavily right-skewed.

    Prices and similar targets have a long tail that makes MAE and R2 swing between
    CV folds (the outcome gate rejects that). The profile already recommends log1p
    above `SKEW_WARNING`; this applies it. Metrics stay on the original scale.
    """
    target = profile.target
    if framing.task_type is not TaskType.REGRESSION or target is None or target.skew is None:
        return "none"
    column = next((c for c in profile.columns if c.name == target.name), None)
    # log1p is only defined above -1; search_and_fit would reject the run otherwise.
    if column is None or column.min is None or column.min <= -1:
        return "none"
    return "log1p" if target.skew > SKEW_WARNING else "none"


def _prepare_and_search(
    run: _Run,
    df: pd.DataFrame,
    framing: TaskInference,
    plan: ExecutionPlan,
    target_transform: TargetTransform = "none",
) -> tuple[dict[str, Any], list[str]]:
    run.enter("prepare_and_search")
    run.summary["target_transform"] = target_transform
    if target_transform != "none":
        run.emit("decision", {"target_transform": target_transform, "reason": "skewed target"})
    options = plan.preprocessing.model_dump(exclude={"scaling_reason"})
    preprocessor = build_preprocessor(
        framing.numeric_columns, framing.categorical_columns, PreprocessingConfig(**options)
    )
    try:
        # True means "stratify if possible"; split_data falls back with a note.
        split = split_data(
            df,
            framing,
            test_size=plan.split.test_size,
            seed=plan.split.random_state,
            stratify=None if plan.split.stratify else False,
        )
    except ValueError as exc:
        raise StageError("input", str(exc)) from exc
    run.emit("tool_call", {"tool": "split_data", **split.summary.model_dump(mode="json")})
    run.summary["split"] = split.summary.model_dump(mode="json")

    fitted: dict[str, Any] = {}
    errors: list[str] = []
    models = [(plan.baseline, {}), *((c.estimator, c.param_grid) for c in plan.candidates)]
    task = framing.task_type
    for name, grid in models:
        if (name, task) not in ESTIMATORS:
            errors.append(f"{name} is in the plan but not on Area C's allow-list yet")
            run.emit("warning", {"estimator": name, "reason": errors[-1]})
            continue
        try:
            model = search_and_fit(
                split,
                preprocessor,
                name,
                grid,
                cv_folds=plan.cv.n_splits,
                scoring=plan.cv.scoring,
                max_combinations=plan.cv.max_param_combinations,
                target_transform=target_transform,
            )
        except ValueError as exc:
            errors.append(f"{name}: {exc}")
            run.emit("warning", {"estimator": name, "reason": str(exc)})
            continue
        fitted[name] = model
        run.emit("tool_call", {"tool": "search_and_fit", **model.result.model_dump(mode="json")})
    if plan.baseline not in fitted:
        raise StageError("model", f"The baseline {plan.baseline} could not be fitted: {errors}")
    return {"split": split, "fitted": fitted}, errors


def _evaluate(run: _Run, prepared: dict[str, Any]) -> dict[str, EvaluationReport]:
    run.enter("evaluate")
    reports = {
        name: evaluate(model, prepared["split"]) for name, model in prepared["fitted"].items()
    }
    for report in reports.values():
        payload = report.model_dump(mode="json")
        run.emit("metric", payload)
        run.state.cv_results.append(payload)
    return reports


@dataclass
class _Outcome:
    """The outcome gate's verdict plus the results it judged, for the final answer gate."""

    review: SupervisorReview
    baseline: EvaluationInput
    candidates: list[EvaluationInput]


def _review_result(
    run: _Run,
    reports: dict[str, EvaluationReport],
    plan: ExecutionPlan,
    config: RunConfig,
    errors: list[str],
) -> _Outcome:
    run.enter("review_result")
    baseline = EvaluationInput.model_validate(reports[plan.baseline].model_dump())
    candidates = [
        EvaluationInput.model_validate(r.model_dump())
        for name, r in reports.items()
        if name != plan.baseline
    ]
    review = run.review(
        review_outcome(candidates, baseline, plan, config, run.state.current_iteration, errors)
    )
    return _Outcome(review=review, baseline=baseline, candidates=candidates)


def _results_table(reports: dict[str, EvaluationReport], baseline: str) -> list[dict[str, Any]]:
    rows = []
    for name, report in reports.items():
        rows.append(
            {
                "model": name,
                "is_baseline": name == baseline,
                "test": {m.name: m.value for m in report.metrics},
                "cv_mean": {k: round(v.mean, 4) for k, v in report.cv_scores.items()},
            }
        )
    return rows


def _persist(
    run: _Run, outcome: _Outcome, plan: ExecutionPlan, config: RunConfig, errors: list[str]
) -> bool:
    """Write the final summary and check it with the final answer gate (FR-6.1, FR-016)."""
    run.enter("persist")
    summary = offline_summary(outcome.candidates, outcome.baseline, plan, warnings=errors)
    review = run.review(
        review_final_answer(
            summary,
            outcome.candidates,
            outcome.baseline,
            plan,
            outcome.review,
            config,
            run.state.current_iteration,
        )
    )
    if review.decision is not Decision.ACCEPT:
        return False
    run.summary["final_answer"] = summary.model_dump(mode="json")
    run.emit("artifact", {"final_answer": summary.text})
    return True


def _fmt(value: object) -> str:
    return f"{value:.4f}" if isinstance(value, float) else "n/a" if value is None else str(value)


def _coercion_line(report: dict[str, Any]) -> str:
    unit = f" in {report['unit']}" if report.get("unit") else ""
    line = f"- `{report['column']}`{unit}: {report['n_converted']} values"
    if report.get("n_ranges"):
        line += f", {report['n_ranges']} of them ranges read as the midpoint"
    if report["n_failed"]:
        line += f"; {report['n_failed']} didn't parse (e.g. {report['failed_examples'][:3]})"
    return line


def render_report(summary: dict[str, Any]) -> str:
    """Write the summary as Markdown for people (FR-021).

    Args:
        summary: The content of `summary.json`.

    Returns:
        The report text.
    """
    lines = [f"# Run {summary['run_id']}", "", f"**Status:** {summary['status']}", ""]
    if message := summary.get("message"):
        lines += [f"> {message}", ""]
    if final := summary.get("final_answer"):
        lines += ["## Summary", final["text"], ""]
        lines += [f"- Caveat: {c}" for c in final["caveats"]]
        if final["caveats"]:
            lines += [""]
    if data := summary.get("input"):
        lines += [
            "## Input",
            f"- File: `{data['file_name']}` ({data['n_rows']} rows, {data['n_columns']} columns)",
            *([f"- Kaggle: `{data['kaggle_ref']}`"] if data.get("kaggle_ref") else []),
            f"- SHA-256: `{data['sha256']}`",
            "",
        ]
    if framing := summary.get("framing"):
        lines += [
            "## Task",
            f"- {framing['task_type']} on `{framing['target']}`: {framing['reason']}",
            "",
        ]
    if profile := summary.get("profile"):
        lines += ["## Data profile"]
        lines += [f"- {o}" for o in profile["observations"]]
        if profile["excluded_columns"]:
            lines += [f"- Excluded `{k}`: {v}" for k, v in profile["excluded_columns"].items()]
        lines += [""]
    if profile and profile["recommendations"]:
        lines += ["## Recommendations from profiling"]
        lines += [f"- {r}" for r in profile["recommendations"]]
        lines += [""]
    if coerced := summary.get("coerced_columns"):
        lines += ["## Numbers read from text"]
        lines += [_coercion_line(c) for c in coerced]
        lines += [""]
    if plan := summary.get("plan"):
        lines += [
            "## Plan",
            f"- Baseline {plan['baseline']}, candidates {', '.join(plan['candidates'])}",
            f"- CV: {plan['cv']}, scoring {', '.join(plan['scoring'])}",
            *(
                [
                    f"- Target: fit on log1p({summary['framing']['target']}) because it's "
                    "right-skewed; metrics are on the original scale"
                ]
                if summary.get("target_transform") == "log1p"
                else []
            ),
            "",
        ]
    if results := summary.get("results"):
        metrics = list(results[0]["test"])
        lines += [
            "## Test-set results",
            "| Model | " + " | ".join(metrics) + " |",
            "| -- | " + " | ".join("--" for _ in metrics) + " |",
        ]
        for row in results:
            name = f"{row['model']} (baseline)" if row["is_baseline"] else row["model"]
            lines.append(f"| {name} | " + " | ".join(_fmt(row["test"][m]) for m in metrics) + " |")
        lines += [""]
    for review in summary.get("reviews", []):
        lines += [f"## Gate: {review['gate']} ({review['decision']})"]
        lines += [f"- {e}" for e in review["evidence"]]
        lines += [f"- Suggestion: {r}" for r in review["recommendations"]]
        lines += [""]
    return "\n".join(lines)


def _open_store(root: Path, run_id: str | None) -> tuple[JsonlRunStore, str]:
    store = JsonlRunStore(root)
    if run_id is not None and run_id in store.list_runs():
        store.close()
        raise StageError(
            "configuration",
            f"Run {run_id!r} already exists under {root}. Resume isn't supported yet; "
            "pick a new run folder or leave out --state-file.",
        )
    return store, store.create_run(run_id)


def run(
    config: RunConfig,
    root: Path,
    run_id: str | None = None,
    downloader: datasets.Downloader = datasets.kaggle_download,
) -> RunResult:
    """Run the deterministic pipeline once, end to end, and write the artifacts.

    Args:
        config: The user's inputs.
        root: Run store root (`RunLocation.root` from the CLI).
        run_id: Run folder name, or None to let the store pick one.
        downloader: Fetches Kaggle datasets. Injected so tests stay offline.

    Returns:
        The run's id, folder, status and summary.

    Raises:
        StageError: Only if the run can't even be created (for example the run
            already exists). Anything after that ends up in the result as `failed`.
    """
    store, run_id = _open_store(root, run_id)
    with store:
        state = WorkflowState(run_id=run_id, config=config, current_stage="ingest")
        current = _Run(store=store, state=state, run_dir=root / run_id)
        current.summary.update(run_id=run_id, seed=config.seed, provider=config.provider)
        status = "failed"
        try:
            df, path = _ingest(current, config, root / DATASET_CACHE, downloader)
            df, profile = _profile(current, df, config.target)
            framing = _frame_task(current, profile, config)
            planner_input = profile_input_from(profile, framing)
            plan = _plan(current, planner_input, config)
            if _review_plan(current, plan, planner_input, path, config):
                prepared, errors = _prepare_and_search(
                    current, df, framing, plan, _target_transform(profile, framing)
                )
                reports = _evaluate(current, prepared)
                current.summary["results"] = _results_table(reports, plan.baseline)
                outcome = _review_result(current, reports, plan, config, errors)
                if outcome.review.decision is Decision.ACCEPT and _persist(
                    current, outcome, plan, config, errors
                ):
                    state.outcome, status = RunOutcome.COMPLETED, "completed"
                else:
                    state.outcome, status = RunOutcome.REJECTED, "rejected"
            else:
                state.outcome, status = RunOutcome.REJECTED, "rejected"
        except NeedsInputError as exc:
            status = "needs_input"
            current.summary["message"] = str(exc)
            current.emit("warning", {"needs_input": str(exc)})
        except StageError as exc:
            state.outcome = RunOutcome.FAILED
            current.summary.update(failure_class=exc.failure_class, message=str(exc))
            current.emit("warning", {"failure_class": exc.failure_class, "error": str(exc)})
        except Exception as exc:
            # Anything unexpected is still recorded, as an internal failure (FR-023).
            state.outcome = RunOutcome.FAILED
            message = f"{type(exc).__name__}: {exc}"
            current.summary.update(failure_class="internal", message=message)
            current.emit("warning", {"failure_class": "internal", "error": message})
        current.summary["status"] = status
        current.summary["stages"] = [h["stage"] for h in state.state_history]
        store.save_snapshot(state)
        _write_json(current.run_dir / SUMMARY_FILE, current.summary)
        (current.run_dir / REPORT_FILE).write_text(render_report(current.summary), encoding="utf-8")
        current.emit("artifact", {"files": [SUMMARY_FILE, REPORT_FILE]})
    return RunResult(run_id=run_id, run_dir=current.run_dir, status=status, summary=current.summary)
