"""Glue between the CLI and the pipeline: run store, input manifest, artifacts.

Owner: Area E (Shawdy).
Requirements: FR-002 (input manifest), FR-018 (events), FR-021 (artifact bundle),
FR-023 (failure classes), NFR-004 (seed), NFR-014.

Each stage in the graph's `NODE_ORDER` is a public function here that takes a
`RunContext` (`ingest`, `profile`, ..., `persist`). `run` calls them two ways:

- `runner="linear"` (the default): `STAGES` in order, with no LLM. Any gate that
  doesn't accept ends the run.
- `runner="graph"`: the pydantic-graph workflow, with the same `RunContext` in
  `GraphDeps.run`. Each node calls its stage and routes on the gate's `Decision`;
  a revise replans (bounded by `max_iterations`) instead of ending the run (#46).

Either way the CLI, the events and the artifacts are the same.

A run that stopped to ask for the target or task (`needs_input` from `frame_task`)
can be resumed: run the same command again with the same `--state-file` and the
answer (`--target` or `--task`). `run` reopens the run, puts the answer in its
config, and continues it from `ask_user` on either runner. A run that finished,
failed, or stopped anywhere else is still refused.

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

import asyncio
import csv
import hashlib
import importlib.metadata
import json
import os
import platform
import tempfile
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import pandas as pd
from pydantic_ai.exceptions import ModelAPIError, ModelHTTPError, UnexpectedModelBehavior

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
    agenerate_plan,
    generate_plan,
    profile_input_from,
)
from kaggle_ml_agent.agents.supervisors import (
    EvaluationInput,
    offline_summary,
    review_final_answer,
    review_outcome,
    review_pre_execution,
)
from kaggle_ml_agent.agents.supervisors import review_plan as plan_gate
from kaggle_ml_agent.memory.jsonl_memory import SNAPSHOT_FILE, JsonlRunStore
from kaggle_ml_agent.memory.repository import RunStore
from kaggle_ml_agent.ml_tools.eda import (
    SKEW_WARNING,
    coerce_numeric_columns,
    load_csv,
    profile_dataset,
)
from kaggle_ml_agent.ml_tools.framing import infer_task
from kaggle_ml_agent.ml_tools.metrics import evaluate as evaluate_model
from kaggle_ml_agent.ml_tools.modeling import (
    ESTIMATORS,
    MAX_RUN_PARAM_COMBINATIONS,
    search_and_fit,
    validate_param_grid,
)
from kaggle_ml_agent.ml_tools.preprocessing import (
    DEFAULT_TEST_SIZE,
    assign_split_positions,
    build_preprocessor,
    split_data,
)
from kaggle_ml_agent.ml_tools.schemas import (
    DatasetProfile,
    DataSplit,
    EvaluationReport,
    FittedModel,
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
# Input limits (ADR 0007). Oversized files are refused before they're hashed or loaded,
# so one huge CSV can't stall a run.
MAX_DATASET_BYTES = datasets.MAX_CSV_BYTES
MAX_DATASET_ROWS = 50_000
MAX_DATASET_COLUMNS = 500
SUMMARY_FILE = "summary.json"
REPORT_FILE = "report.md"
EVIDENCE_FILE = "evidence.json"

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
class RunContext:
    """Everything one run carries between stages.

    The stage functions below read their inputs from here and write their results
    back. The DataFrame, split and fitted models can't be saved in a JSON snapshot,
    so they live here, not in `WorkflowState`; `state` is what gets snapshotted.

    Attributes:
        store: Where events and the snapshot go.
        state: The run's `WorkflowState`.
        run_dir: The run's folder, for the artifacts.
        config: The user's inputs (same object as `state.config`).
        cache: Folder for Kaggle downloads.
        downloader: Fetches Kaggle datasets.
        summary: What ends up in `summary.json` and `report.md`.
    """

    store: RunStore
    state: WorkflowState
    run_dir: Path
    cache: Path
    downloader: datasets.Downloader = datasets.kaggle_download
    summary: dict[str, Any] = field(default_factory=dict)
    # Filled in by the stages, in order.
    df: pd.DataFrame | None = None
    path: Path | None = None
    profile: DatasetProfile | None = None
    framing: TaskInference | None = None
    planner_input: ProfileInput | None = None
    plan: ExecutionPlan | None = None
    split: DataSplit | None = None
    fitted: dict[str, FittedModel] = field(default_factory=dict)
    errors: list[str] = field(default_factory=list)
    reports: dict[str, EvaluationReport] = field(default_factory=dict)
    outcome_review: SupervisorReview | None = None
    assigned_positions: tuple[list[int], list[int]] | None = None
    selected_estimator: str | None = None

    @property
    def config(self: RunContext) -> RunConfig:
        """The user's inputs."""
        return self.state.config

    def enter(self: RunContext, stage: str) -> None:
        """Record moving into a stage, the same way the graph's nodes do.

        The linear runner calls this before each stage. A graph node uses its own
        `enter` instead, so the stage functions never call it themselves.

        Args:
            stage: The stage's name from `NODE_ORDER`.
        """
        # The last stage entered, not current_stage: a resumed run's snapshot says
        # ask_user there before ask_user has been entered.
        history = self.state.state_history
        previous = history[-1]["stage"] if history else None
        self.state.current_stage = stage
        self.emit("transition", {"from": previous, "to": stage})
        self.state.state_history.append({"stage": stage, "iteration": self.state.current_iteration})

    def emit(self: RunContext, kind: str, payload: dict[str, Any]) -> None:
        """Append one event to the run's log, tagged with the current stage.

        Args:
            kind: Event kind, for example `tool_call` or `warning`.
            payload: JSON-safe details.
        """
        self.store.append_event(
            Event(
                run_id=self.state.run_id,
                stage=self.state.current_stage,
                kind=kind,
                payload=payload,
            )
        )

    def review(self: RunContext, review: SupervisorReview) -> SupervisorReview:
        """Record a gate's review in the state, the log and the summary.

        Args:
            review: What the gate returned.

        Returns:
            The same review.
        """
        self.state.validation_critique_log.append(review)
        self.emit("review", review.model_dump(mode="json"))
        self.summary.setdefault("reviews", []).append(review.model_dump(mode="json"))
        return review


def _need[T](value: T | None, what: str) -> T:
    # A stage ran before the one that makes its input: a wiring bug, not a data problem.
    if value is None:
        raise RuntimeError(f"{what} isn't set; a stage ran out of order")
    return value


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
    _write_text_atomic(path, json.dumps(data, indent=2, default=str) + "\n")


def _write_text_atomic(path: Path, text: str) -> None:
    """Replace a text artifact atomically after its contents are durable.

    Args:
        path: Final artifact path.
        text: Complete UTF-8 content to publish.
    """
    temp_path: Path | None = None
    try:
        # Write next to the final file (same folder, same disk) so os.replace is an atomic
        # rename, and fsync first so a crash can't leave a renamed but empty file. Readers
        # see either the old complete file or the new one, never a partial write.
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="\n",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            temp_path = Path(handle.name)
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp_path, path)
    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)


def _build_evidence(ctx: RunContext, artifact_names: list[str]) -> dict[str, Any]:
    """Build a provenance record after the listed run artifacts are final.

    Args:
        ctx: The finished run context.
        artifact_names: Finalized files to bind by SHA-256.

    Returns:
        JSON-safe run provenance. The evidence file and append-only event log are
        deliberately excluded from its own artifact digest map.
    """
    # src/kaggle_ml_agent/agents/<this file> -> repo root. Only a source checkout has
    # uv.lock there; an installed package records the lock digest as None.
    repo_root = Path(__file__).resolve().parents[3]
    lockfile = repo_root / "uv.lock"
    try:
        project_version = importlib.metadata.version("kaggle-ml-agent")
    except importlib.metadata.PackageNotFoundError:
        project_version = "unavailable"
    input_info = ctx.summary.get("input", {})
    execution = ctx.summary.get("execution", {})
    results = ctx.summary.get("results", [])
    try:
        lock_digest = sha256_of(lockfile) if lockfile.is_file() else None
    except OSError:
        lock_digest = None
    return {
        "schema_version": 1,
        "run_id": ctx.state.run_id,
        "status": ctx.summary.get("status", "unavailable"),
        "code_version": project_version,
        "python_version": platform.python_version(),
        "dependency_lock_sha256": lock_digest,
        "input_sha256": input_info.get("sha256"),
        "planner": {
            "provider": ctx.config.provider,
            "requested_model": ctx.summary.get("planner_model"),
            "resolved_model_version": ctx.summary.get("planner_model_version", "unavailable"),
            "calls": ctx.summary.get("planner_calls", []),
        },
        "reproducibility": {
            "seed": ctx.config.seed,
            "split": execution.get("split"),
            "effective_plan": {
                "plan": ctx.summary.get("plan"),
                "selection": ctx.summary.get("selection"),
                "execution": execution,
            },
        },
        # CV means and final test scores stay under separate keys: they answer different
        # questions (ADR 0006).
        "development_metrics": {row["model"]: row.get("cv_mean", {}) for row in results},
        "final_test_metrics": {row["model"]: row.get("test", {}) for row in results},
        # The evidence file can't hash itself, and the JSONL log is still being appended to,
        # so neither is listed. The log records this file's digest instead (ADR 0008).
        "artifacts": {
            name: sha256_of(ctx.run_dir / name)
            for name in artifact_names
            if (ctx.run_dir / name).is_file()
        },
    }


def _read_csv(path: Path) -> tuple[pd.DataFrame, str]:
    """Check the configured CSV envelope, then load the first supported encoding."""
    size = path.stat().st_size
    if size > MAX_DATASET_BYTES:
        raise StageError(
            "input",
            f"CSV is {size} bytes; the limit is {MAX_DATASET_BYTES} bytes. Use a smaller file.",
        )
    # For each encoding, stream the file once with the csv module to enforce the column
    # and row limits before pandas loads it. A UnicodeDecodeError anywhere in that pass
    # means the encoding is wrong, so the next one is tried.
    for encoding in ENCODINGS:
        try:
            with path.open(encoding=encoding, newline="") as handle:
                reader = csv.reader(handle, skipinitialspace=True)
                header = next(reader, [])
                if len(header) > MAX_DATASET_COLUMNS:
                    raise StageError(
                        "input",
                        f"CSV has {len(header)} columns; the limit is {MAX_DATASET_COLUMNS}.",
                    )
                for rows, _ in enumerate(reader, start=1):
                    if rows > MAX_DATASET_ROWS:
                        raise StageError(
                            "input",
                            f"CSV has more than {MAX_DATASET_ROWS} rows; use a smaller dataset.",
                        )
            return load_csv(path, encoding=encoding), encoding
        except UnicodeDecodeError:
            continue
        except csv.Error as exc:
            raise StageError("input", f"Could not parse {path.name}: {exc}") from exc
        except (ValueError, pd.errors.ParserError) as exc:
            raise StageError("input", f"Could not read {path.name}: {exc}") from exc
    raise StageError("input", f"Could not read {path.name}: unknown text encoding")


# ---------- stages ----------
# One function per stage in NODE_ORDER. Each takes the RunContext, reads what earlier
# stages left there, and writes its own results back. The two gate stages and persist
# return the gate's Decision for the caller to route on. They raise StageError or
# NeedsInputError to stop the run; neither runner catches them per stage.


def ingest(ctx: RunContext) -> None:
    """Resolve `--dataset`, record the manifest (FR-002), and load the CSV."""
    config = ctx.config
    try:
        resolved = datasets.resolve(config.dataset, ctx.cache, ctx.downloader)
    except datasets.ChooseFileError as exc:
        raise NeedsInputError(str(exc)) from exc
    except datasets.DatasetError as exc:
        kind: FailureClass = "configuration" if exc.kind == "configuration" else "input"
        raise StageError(kind, str(exc)) from exc
    path = resolved.path
    if resolved.source == "kaggle":
        ctx.emit(
            "tool_call",
            {
                "tool": "kaggle_download",
                "ref": resolved.kaggle_ref,
                "downloaded": resolved.downloaded,
                "file": path.name,
            },
        )
    try:
        # Checked here as well as in _read_csv, because build_manifest hashes the whole
        # file first and hashing a huge file is slow.
        size = path.stat().st_size
    except OSError as exc:
        raise StageError("input", f"Could not inspect {path.name}: {exc}") from exc
    if size > MAX_DATASET_BYTES:
        raise StageError(
            "input",
            f"CSV is {size} bytes; the limit is {MAX_DATASET_BYTES} bytes. Use a smaller file.",
        )
    manifest = build_manifest(path, config.dataset)
    manifest.update(
        kind=resolved.source,
        kaggle_ref=resolved.kaggle_ref,
        dataset_files=list(resolved.files),
    )
    df, encoding = _read_csv(path)
    if encoding != ENCODINGS[0]:
        ctx.emit("warning", {"file": path.name, "encoding": encoding, "reason": "not UTF-8"})
    manifest.update(encoding=encoding)
    manifest.update(n_rows=len(df), n_columns=df.shape[1], columns=[str(c) for c in df.columns])
    _write_json(ctx.run_dir / MANIFEST_FILE, manifest)
    ctx.emit("artifact", {"file": MANIFEST_FILE, "sha256": manifest["sha256"]})
    ctx.summary["input"] = {
        k: manifest[k] for k in ("file_name", "sha256", "n_rows", "n_columns", "kaggle_ref")
    }
    ctx.df, ctx.path = df, path


def profile(ctx: RunContext) -> None:
    """Lock row membership, then profile only development rows (FR-003, FR-004)."""
    df = _need(ctx.df, "The data")
    # Exact copies of a row (every column equal) are dropped before the split. Rows are
    # split at random, so copies would otherwise land in training and in the final test,
    # and the test score would reward memorizing them (mentor review, 2026-12-08). Rows
    # that are related but not identical (one patient's visits) need a group column,
    # which isn't supported yet.
    duplicated = df.duplicated(keep="first")
    if n_duplicates := int(duplicated.sum()):
        df = df.loc[~duplicated]
        ctx.summary["duplicate_rows_dropped"] = n_duplicates
        ctx.emit("warning", {"duplicate_rows_dropped": n_duplicates})
    target = ctx.config.target
    if target is not None:
        try:
            # ADR 0006: fix which rows are development and which are final test before any
            # profiling, so nothing the planner sees comes from the test rows. Only the target
            # is read here, to drop missing targets and to stratify.
            ctx.assigned_positions = assign_split_positions(
                df, target, ctx.config.task, DEFAULT_TEST_SIZE, ctx.config.seed
            )
        except ValueError as exc:
            raise StageError("input", str(exc)) from exc
        development = df.iloc[ctx.assigned_positions[0]]
    else:
        # Target clarification happens in frame_task; no feature-derived decision is
        # made before the user supplies it.
        development = df
    try:
        result = profile_dataset(development, target=target)
        # Numbers stored as text ("$161,000") are converted once, then profiled again.
        if result.numeric_like_text_columns:
            # Learn each column's unit from the development rows only, then apply those units
            # to every row. Letting the test rows vote on the unit would leak them.
            _, fit_reports = coerce_numeric_columns(development, result.numeric_like_text_columns)
            fitted_units: dict[str, str | None] = {r.column: r.unit or "" for r in fit_reports}
            df, reports = coerce_numeric_columns(
                df, result.numeric_like_text_columns, units=fitted_units
            )
            ctx.emit(
                "tool_call",
                {"tool": "coerce_numeric_columns", "reports": [r.model_dump() for r in reports]},
            )
            ctx.summary["coerced_columns"] = [r.model_dump() for r in reports]
            development = df.iloc[ctx.assigned_positions[0]] if ctx.assigned_positions else df
            result = profile_dataset(development, target=target)
    except ValueError as exc:
        raise StageError("input", str(exc)) from exc
    ctx.emit(
        "tool_call",
        {
            "tool": "profile_dataset",
            "n_rows": result.n_rows,
            "excluded_columns": result.excluded_columns,
            "recommendations": result.recommendations,
        },
    )
    ctx.summary["profile"] = {
        "n_rows": result.n_rows,
        "n_columns": result.n_columns,
        "numeric_columns": result.numeric_columns,
        "categorical_columns": result.categorical_columns,
        "excluded_columns": result.excluded_columns,
        "observations": result.observations,
        "recommendations": result.recommendations,
    }
    ctx.df, ctx.profile = df, result


def frame_task(ctx: RunContext) -> None:
    """Decide regression or classification (FR-005), or ask via NeedsInputError (FR-6.2)."""
    data_profile = _need(ctx.profile, "The profile")
    config = ctx.config
    if config.target is None:
        usable = data_profile.numeric_columns + data_profile.categorical_columns
        raise NeedsInputError(f"Which column is the target? Pass --target. Columns: {usable}")
    try:
        framing = infer_task(data_profile, task=config.task)
    except ValueError as exc:
        raise StageError("input", str(exc)) from exc
    # For example an integer target with only a few values: classes or a count? The user
    # decides with --task instead of the code guessing.
    if framing.needs_confirmation:
        raise NeedsInputError(
            f"{framing.reason}. Pass --task regression or --task classification to confirm."
        )
    ctx.emit("tool_call", {"tool": "infer_task", **framing.model_dump(mode="json")})
    ctx.summary["framing"] = {
        "task_type": framing.task_type.value,
        "target": framing.target_column,
        "reason": framing.reason,
        "evidence": framing.evidence,
    }
    ctx.framing = framing


async def _gemini_plan(ctx: RunContext, profile: ProfileInput) -> ExecutionPlan:
    from pydantic_ai.models.google import GoogleModel
    from pydantic_ai.providers.google import GoogleProvider

    # The key is read here and only here (NFR-006). It never goes into RunConfig, the
    # state, an event or the prompt; tests/integration/test_no_secrets.py checks that.
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise StageError("configuration", "Set GEMINI_API_KEY in .env to use --provider gemini.")
    model_name = os.getenv("GEMINI_MODEL", "").strip() or "gemini-flash-latest"
    run_metadata: dict[str, str | None] = {}
    try:
        async with GoogleProvider(api_key=api_key) as provider:
            proposal = await agenerate_plan(
                profile,
                ctx.config,
                feedback=ctx.state.validation_critique_log,
                model=GoogleModel(model_name, provider=provider),
                run_metadata=run_metadata,
            )
    # Provider errors become fixed messages with a failure class. The exception text is
    # never copied in, because provider errors can echo request details.
    except ModelHTTPError as exc:
        status = exc.status_code
        if status in (401, 403, 404):
            raise StageError(
                "configuration",
                f"Gemini returned HTTP {status}. Check GEMINI_API_KEY and GEMINI_MODEL.",
            ) from exc
        raise StageError("model", f"Gemini planning failed with HTTP {status}.") from exc
    except ModelAPIError as exc:
        raise StageError(
            "model", "Could not complete a request to Gemini. Check your connection."
        ) from exc
    except UnexpectedModelBehavior as exc:
        raise StageError("model", "Gemini did not return a valid execution plan.") from exc
    # Only successful calls are recorded. Failed requests and backoff retries are not
    # (Future work in docs/PLAN.md).
    ctx.summary["planner_model"] = model_name
    resolved_version = run_metadata.get("resolved_model_version", "unavailable")
    ctx.summary["planner_model_version"] = resolved_version
    ctx.summary.setdefault("planner_calls", []).append(
        {"requested_model": model_name, "resolved_model_version": resolved_version}
    )
    return proposal


def plan(ctx: RunContext) -> None:
    """Build a typed plan from the profile using the selected planner."""
    config = ctx.config
    planner_input = profile_input_from(
        _need(ctx.profile, "The profile"), _need(ctx.framing, "The framing")
    )
    if config.provider == "gemini":
        # The stage stays synchronous so both runners can call it. The graph runs it in a
        # worker thread for Gemini, so asyncio.run gets a thread with no loop of its own.
        result = asyncio.run(_gemini_plan(ctx, planner_input))
    elif config.provider == "none":
        result = generate_plan(planner_input, config)
    else:
        raise StageError(
            "configuration",
            f"--provider {config.provider} is unavailable. Use --provider none or gemini.",
        )
    ctx.emit("tool_call", {"tool": "generate_plan", "plan": result.model_dump(mode="json")})
    ctx.summary["plan"] = {
        "baseline": result.baseline,
        "candidates": [c.estimator for c in result.candidates],
        "candidate_options": [
            {"estimator": c.estimator, "param_grid": c.param_grid} for c in result.candidates
        ],
        "cv": f"{result.cv.strategy}, {result.cv.n_splits} folds",
        "cv_options": result.cv.model_dump(mode="json"),
        "scoring": result.cv.scoring,
        "search_method": result.cv.search_method,
        "max_param_combinations_per_candidate": result.cv.max_param_combinations,
        "split": result.split.model_dump(mode="json"),
        "preprocessing": result.preprocessing.model_dump(mode="json"),
        "excluded_columns": result.framing.excluded_columns,
    }
    ctx.planner_input, ctx.plan = planner_input, result


def _combined(*decisions: Decision) -> Decision:
    # Reject beats revise beats accept.
    if Decision.REJECT in decisions:
        return Decision.REJECT
    if Decision.REVISE in decisions:
        return Decision.REVISE
    return Decision.ACCEPT


def review_plan(ctx: RunContext) -> Decision:
    """Plan gate, then pre-execution gate. Returns the stricter of the two decisions."""
    current = _need(ctx.plan, "The plan")
    planner_input = _need(ctx.planner_input, "The planner input")
    plan_review = ctx.review(
        plan_gate(current, planner_input, ctx.config, ctx.state.current_iteration)
    )
    pre_review = ctx.review(review_pre_execution(_need(ctx.path, "The dataset path"), current))
    return _combined(plan_review.decision, pre_review.decision)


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


def prepare_and_search(ctx: RunContext) -> None:
    """Split, build the preprocessor, and fit the baseline and each candidate (Area C)."""
    framing = _need(ctx.framing, "The framing")
    current = _need(ctx.plan, "The plan")
    # Apply the plan's feature exclusions to the framing the tools actually use, so an
    # excluded column really is left out of the preprocessor and the split (ADR 0007).
    excluded = set(current.framing.excluded_columns)
    effective_framing = framing.model_copy(
        update={
            "numeric_columns": [c for c in framing.numeric_columns if c not in excluded],
            "categorical_columns": [c for c in framing.categorical_columns if c not in excluded],
        }
    )
    if not effective_framing.numeric_columns and not effective_framing.categorical_columns:
        raise StageError(
            "input", "The plan excludes every usable feature; keep at least one feature."
        )
    # Re-check the whole run's grid budget before anything is fitted. The plan gate
    # already did, but this stage can also be called without it. The 1 is the
    # baseline's single combination.
    combinations = 1
    for candidate in current.candidates:
        try:
            combinations += validate_param_grid(
                candidate.estimator, framing.task_type, candidate.param_grid
            )
        except ValueError as exc:
            raise StageError(
                "input", f"Rejected plan before fitting: {candidate.estimator}: {exc}"
            ) from exc
    if combinations > MAX_RUN_PARAM_COMBINATIONS:
        raise StageError(
            "input",
            f"Rejected plan before fitting: {combinations} parameter combinations including "
            f"the baseline exceed the run-wide budget of {MAX_RUN_PARAM_COMBINATIONS}.",
        )
    target_transform = _target_transform(_need(ctx.profile, "The profile"), framing)
    ctx.summary["target_transform"] = target_transform
    if target_transform != "none":
        ctx.emit("decision", {"target_transform": target_transform, "reason": "skewed target"})
    options = current.preprocessing.model_dump(exclude={"scaling_reason"})
    preprocessor = build_preprocessor(
        effective_framing.numeric_columns,
        effective_framing.categorical_columns,
        PreprocessingConfig(**options),
    )
    try:
        # True means "stratify if possible"; split_data falls back with a note.
        split = split_data(
            _need(ctx.df, "The data"),
            effective_framing,
            test_size=current.split.test_size,
            seed=current.split.random_state,
            stratify=None if current.split.stratify else False,
            assigned_positions=ctx.assigned_positions,
        )
    except ValueError as exc:
        raise StageError("input", str(exc)) from exc
    ctx.emit("tool_call", {"tool": "split_data", **split.summary.model_dump(mode="json")})
    ctx.summary["split"] = split.summary.model_dump(mode="json")
    ctx.summary["execution"] = {
        "split": {
            "test_size": split.summary.test_size,
            "random_state": split.summary.random_state,
            "stratified": split.summary.stratified,
            "n_train": split.summary.n_train,
            "n_test": split.summary.n_test,
            "features": split.summary.feature_columns,
        },
        "cv_strategy": current.cv.strategy,
        "cv_folds": current.cv.n_splits,
        "search_method": current.cv.search_method,
        "planned_combinations": combinations,
        "planned_searches": 1 + len(current.candidates),
        "combination_budget": MAX_RUN_PARAM_COMBINATIONS,
        "planned_cv_fits": combinations * current.cv.n_splits,
        "planned_refits": 1 + len(current.candidates),
        "charged_combinations": 0,
        "charged_cv_fits": 0,
        "charged_refits": 0,
        "completed_combinations": 0,
        "completed_cv_fits": 0,
        "completed_refits": 0,
        "searches_started": 0,
        "searches_succeeded": 0,
        "fit_accounting_policy": (
            "Charge each search its full planned combinations times folds plus one refit; "
            "failed searches retain the full reservation."
        ),
        "preprocessing": current.preprocessing.model_dump(mode="json"),
        "excluded_columns": current.framing.excluded_columns,
    }
    # Fail before fitting anything if the folds can't be built, rather than after the
    # baseline has already used part of the budget.
    if current.cv.strategy == "StratifiedKFold":
        class_counts = split.y_train.value_counts()
        if class_counts.empty or int(class_counts.min()) < current.cv.n_splits:
            raise StageError(
                "input",
                f"StratifiedKFold with {current.cv.n_splits} folds needs at least "
                f"{current.cv.n_splits} development rows per class; no model was fitted.",
            )
    elif split.summary.n_train < current.cv.n_splits:
        raise StageError(
            "input",
            f"KFold with {current.cv.n_splits} folds needs at least "
            f"{current.cv.n_splits} development rows; no model was fitted.",
        )

    fitted: dict[str, FittedModel] = {}
    errors: list[str] = []
    models = [(current.baseline, {}), *((c.estimator, c.param_grid) for c in current.candidates)]
    for name, grid in models:
        if (name, framing.task_type) not in ESTIMATORS:
            errors.append(f"{name} is in the plan but not on Area C's allow-list yet")
            ctx.emit("warning", {"estimator": name, "reason": errors[-1]})
            continue
        try:
            # Charge the full reservation before the search starts, so a search that fails
            # partway still counts against the budget (ADR 0007's accounting rule).
            requested_combinations = validate_param_grid(name, framing.task_type, grid)
            ctx.summary["execution"]["charged_combinations"] += requested_combinations
            ctx.summary["execution"]["charged_cv_fits"] += (
                requested_combinations * current.cv.n_splits
            )
            ctx.summary["execution"]["charged_refits"] += 1
            ctx.summary["execution"]["searches_started"] += 1
            model = search_and_fit(
                split,
                preprocessor,
                name,
                grid,
                cv_folds=current.cv.n_splits,
                scoring=current.cv.scoring,
                max_combinations=current.cv.max_param_combinations,
                target_transform=target_transform,
                cv_strategy=current.cv.strategy,
            )
        except ValueError as exc:
            errors.append(f"{name}: {exc}")
            ctx.emit("warning", {"estimator": name, "reason": str(exc)})
            continue
        # The executor must have run exactly what was validated and charged. A mismatch is
        # a bug in our code, not a problem with the user's data.
        if model.result.n_combinations != requested_combinations:
            raise StageError(
                "internal", "Executor combination count differs from the validated plan."
            )
        ctx.summary["execution"]["searches_succeeded"] += 1
        ctx.summary["execution"]["completed_combinations"] += model.result.n_combinations
        ctx.summary["execution"]["completed_cv_fits"] += (
            model.result.n_combinations * model.result.cv_folds
        )
        ctx.summary["execution"]["completed_refits"] += 1
        fitted[name] = model
        ctx.emit("tool_call", {"tool": "search_and_fit", **model.result.model_dump(mode="json")})
    if current.baseline not in fitted:
        raise StageError("model", f"The baseline {current.baseline} could not be fitted: {errors}")
    # ADR 0006: pick the winner on development CV with the plan's first scorer, before
    # any test score exists. Short names match FitResult.cv_scores (mae, rmse, r2, ...).
    metric = current.cv.scoring[0].removeprefix("neg_")
    metric = {"mean_absolute_error": "mae", "root_mean_squared_error": "rmse"}.get(metric, metric)
    candidates = [c.estimator for c in current.candidates if c.estimator in fitted]
    scored = [
        (name, fitted[name].result.cv_scores[metric].mean)
        for name in candidates
        if metric in fitted[name].result.cv_scores
    ]
    if scored:
        # Preserve the first planned candidate on an exact tie.
        choose = min if metric in {"mae", "rmse"} else max
        ctx.selected_estimator = choose(scored, key=lambda pair: pair[1])[0]
    ctx.summary["selection"] = {
        "method": "development_cv",
        "metric": metric,
        "estimator": ctx.selected_estimator,
    }
    ctx.split, ctx.fitted, ctx.errors = split, fitted, errors


def evaluate(ctx: RunContext) -> None:
    """Score the CV-locked winner and dummy baseline on the final test set (FR-014)."""
    split = _need(ctx.split, "The split")
    baseline = _need(ctx.plan, "The plan").baseline
    # Only the baseline and the CV winner are scored on the test set, once each. The
    # other candidates never see it, so the test set can't be used to pick the winner.
    names: list[str] = [baseline]
    if ctx.selected_estimator is not None:
        names.append(ctx.selected_estimator)
    reports = {name: evaluate_model(ctx.fitted[name], split) for name in names}
    for report in reports.values():
        payload = report.model_dump(mode="json")
        ctx.emit("metric", payload)
        ctx.state.cv_results.append(payload)
    ctx.summary["results"] = _results_table(reports, _need(ctx.plan, "The plan").baseline)
    ctx.reports = reports


def _evaluation_inputs(
    ctx: RunContext,
) -> tuple[EvaluationInput, list[EvaluationInput]]:
    baseline_name = _need(ctx.plan, "The plan").baseline
    baseline = EvaluationInput.model_validate(ctx.reports[baseline_name].model_dump())
    candidates = [
        EvaluationInput.model_validate(r.model_dump())
        for name, r in ctx.reports.items()
        if name != baseline_name
    ]
    return baseline, candidates


def _selected_plan(ctx: RunContext) -> ExecutionPlan:
    """Narrow outcome/final-answer checks to the model actually scored on the test set."""
    current = _need(ctx.plan, "The plan")
    selected = ctx.selected_estimator
    candidates = [c for c in current.candidates if c.estimator == selected]
    return current.model_copy(update={"candidates": candidates})


def review_result(ctx: RunContext) -> Decision:
    """Outcome gate (Area A) on the evaluated models."""
    baseline, candidates = _evaluation_inputs(ctx)
    review = ctx.review(
        review_outcome(
            candidates,
            baseline,
            _selected_plan(ctx),
            ctx.config,
            ctx.state.current_iteration,
            ctx.errors,
        )
    )
    ctx.outcome_review = review
    return review.decision


def persist(ctx: RunContext) -> Decision:
    """Write the final summary and check it with the final answer gate (FR-6.1, FR-016)."""
    current = _selected_plan(ctx)
    baseline, candidates = _evaluation_inputs(ctx)
    summary = offline_summary(candidates, baseline, current, warnings=ctx.errors)
    review = ctx.review(
        review_final_answer(
            summary,
            candidates,
            baseline,
            current,
            _need(ctx.outcome_review, "The outcome review"),
            ctx.config,
            ctx.state.current_iteration,
        )
    )
    if review.decision is Decision.ACCEPT:
        ctx.summary["final_answer"] = summary.model_dump(mode="json")
        ctx.emit("artifact", {"final_answer": summary.text})
    return review.decision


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


Stage = Callable[[RunContext], Decision | None]

# NODE_ORDER, with the function each stage runs. A stage that returns a Decision is a
# gate: anything but ACCEPT ends the linear run as rejected.
STAGES: tuple[tuple[str, Stage], ...] = (
    ("ingest", ingest),
    ("profile", profile),
    ("frame_task", frame_task),
    ("plan", plan),
    ("review_plan", review_plan),
    ("prepare_and_search", prepare_and_search),
    ("evaluate", evaluate),
    ("review_result", review_result),
    ("persist", persist),
)


def _run_linear(ctx: RunContext, resumed: bool = False) -> RunOutcome:
    if resumed:
        # The same move the graph's AskUser node makes before going back to ingest.
        ctx.enter("ask_user")
    for name, stage in STAGES:
        ctx.enter(name)
        decision = stage(ctx)
        # The linear runner makes one pass. The graph handles bounded replanning.
        if decision is not None and decision is not Decision.ACCEPT:
            return RunOutcome.REJECTED
    return RunOutcome.COMPLETED


def _run_graph(ctx: RunContext, resumed: bool = False) -> RunOutcome | None:
    # Imported here: the graph imports this module for the stage functions.
    from kaggle_ml_agent.agents.workflow_graph import (
        GraphDeps,
        pending_question,
        resume_workflow_sync,
        run_workflow_sync,
    )

    drive = resume_workflow_sync if resumed else run_workflow_sync
    state = drive(ctx.state, GraphDeps(store=ctx.store, run=ctx))
    # No outcome and a stop at ask_user means the graph paused for the user. Report the
    # question the paused node saved, so the CLI can show it and exit with needs_input.
    if state.outcome is None and state.current_stage == "ask_user":
        question = pending_question(ctx.store, state.run_id)
        raise NeedsInputError(question or "The graph paused for an answer.")
    return state.outcome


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
    if dropped := summary.get("duplicate_rows_dropped"):
        lines += ["## Duplicate rows"]
        lines += [
            f"- Dropped {dropped} exact duplicate row(s) before the split, so no copy can be "
            "in both training and the final test."
        ]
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
            f"- Candidate parameters: `{json.dumps(plan['candidate_options'], sort_keys=True)}`",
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

    if execution := summary.get("execution"):
        split = execution["split"]
        lines += [
            "## Execution",
            f"- Split: {split['n_train']} development rows and {split['n_test']} final test rows "
            f"({split['test_size']:.0%} holdout), seed {split['random_state']}, "
            f"stratified={split['stratified']}",
            f"- Search: {execution['search_method']}, {execution['cv_strategy']} with "
            f"{execution['cv_folds']} folds; {execution['charged_combinations']} of "
            f"{execution['combination_budget']} combinations charged, "
            f"{execution['charged_cv_fits']} CV fits and "
            f"{execution['charged_refits']} refits charged",
            f"- Completed searches: {execution['completed_combinations']} combinations, "
            f"{execution['completed_cv_fits']} CV fits, "
            f"{execution['completed_refits']} refits",
            f"- Searches started/succeeded: {execution['searches_started']}/"
            f"{execution['searches_succeeded']}",
            f"- Features used: {', '.join(split['features'])}",
            *(
                [f"- Plan exclusions applied: {', '.join(execution['excluded_columns'])}"]
                if execution["excluded_columns"]
                else []
            ),
            f"- Fit accounting: {execution['fit_accounting_policy']}",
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
    if evidence_file := summary.get("evidence_file"):
        lines += [
            "## Reproducibility evidence",
            f"- Verify the input and finalized artifact digests in `{evidence_file}`.",
            "- The evidence file and append-only event log are not self-hashed.",
            "",
        ]
    for review in summary.get("reviews", []):
        lines += [f"## Gate: {review['gate']} ({review['decision']})"]
        lines += [f"- {e}" for e in review["evidence"]]
        lines += [f"- Suggestion: {r}" for r in review["recommendations"]]
        lines += [""]
    return "\n".join(lines)


# Flags that must be the same when a paused run is resumed. Only the answer,
# --target or --task, may change.
_FIXED_ON_RESUME = ("dataset", "provider", "max_iterations", "seed")


@dataclass
class _Paused:
    """A run that stopped at ask_user, as its snapshot saved it."""

    state: WorkflowState
    question: str


def _open_store(root: Path, run_id: str | None) -> tuple[JsonlRunStore, str, _Paused | None]:
    """Create the run, or reopen it if it exists and is waiting for an answer.

    Raises:
        StageError: If the run exists and is not paused at ask_user.
    """
    from kaggle_ml_agent.agents.workflow_graph import pending_question

    store = JsonlRunStore(root)
    if run_id is None or run_id not in store.list_runs():
        return store, store.create_run(run_id), None
    saved = store.load_snapshot(run_id)
    question = pending_question(store, run_id)
    if saved is None or saved.outcome is not None or question is None:
        store.close()
        raise StageError(
            "configuration",
            f"Run {run_id!r} already exists under {root} and isn't waiting for an answer, "
            "so it can't be resumed. Pick a new run folder or leave out --state-file.",
        )
    store.open_run(run_id)
    return store, run_id, _Paused(saved, question)


def _answered_config(paused: _Paused, given: RunConfig) -> RunConfig:
    """The paused run's config with the user's answer (`--target`, `--task`) applied.

    Raises:
        StageError: If another flag differs from the paused run, or no answer was given.
    """
    saved = paused.state.config
    changed = [name for name in _FIXED_ON_RESUME if getattr(given, name) != getattr(saved, name)]
    if changed:
        flags = ", ".join("--" + name.replace("_", "-") for name in changed)
        raise StageError(
            "configuration",
            f"Resume with the same flags as the paused run; only --target and --task can "
            f"change. Different: {flags}.",
        )
    answered = saved.model_copy(
        update={"target": given.target or saved.target, "task": given.task or saved.task}
    )
    if answered == saved:
        raise StageError(
            "configuration",
            f"The run is waiting for an answer: {paused.question} Rerun with the answer.",
        )
    return answered


Runner = Literal["linear", "graph"]


def run(
    config: RunConfig,
    root: Path,
    run_id: str | None = None,
    downloader: datasets.Downloader = datasets.kaggle_download,
    runner: Runner = "linear",
) -> RunResult:
    """Run the pipeline once, end to end, and write the artifacts.

    Args:
        config: The user's inputs.
        root: Run store root (`RunLocation.root` from the CLI).
        run_id: Run folder name, or None to let the store pick one.
        downloader: Fetches Kaggle datasets. Injected so tests stay offline.
        runner: `linear` calls `STAGES` in order. `graph` runs the pydantic-graph
            workflow with this run's context in its deps; each node calls its
            stage (#46).

    Returns:
        The run's id, folder, status and summary.

    Raises:
        StageError: Only if the run can't even be started: it already exists and
            isn't waiting for an answer, or a resume changes more than the answer.
            Anything after that ends up in the result as `failed`.
    """
    from kaggle_ml_agent.agents.workflow_graph import ask_user_pending

    store, run_id, paused = _open_store(root, run_id)
    with store:
        if paused is None:
            state = WorkflowState(run_id=run_id, config=config, current_stage="ingest")
        else:
            config = _answered_config(paused, config)
            # The answer replaces the config, so frame_task finds it like any --target.
            state = paused.state.model_copy(update={"config": config})
        ctx = RunContext(
            store=store,
            state=state,
            run_dir=root / run_id,
            cache=root / DATASET_CACHE,
            downloader=downloader,
        )
        ctx.summary.update(run_id=run_id, seed=config.seed, provider=config.provider, runner=runner)
        if paused is not None:
            answer = {"question": paused.question, "target": config.target}
            answer["task"] = config.task.value if config.task else None
            ctx.summary["answer"] = answer
            ctx.emit("decision", {"source": "user", **answer})
        # A run paused at ask_user saves that node as pending; anything else saves none.
        pending: list[dict[str, Any]] = []
        # Stays failed unless a runner finishes or the run pauses for input.
        status = "failed"
        try:
            drive = _run_graph if runner == "graph" else _run_linear
            outcome = drive(ctx, paused is not None)
            state.outcome = outcome
            status = "completed" if outcome is RunOutcome.COMPLETED else "rejected"
        except NeedsInputError as exc:
            status = "needs_input"
            ctx.summary["message"] = str(exc)
            ctx.emit("warning", {"needs_input": str(exc)})
            # Questions about the target or task can be answered by resuming the run.
            # An ingest question (which file in a Kaggle dataset) needs a new --dataset,
            # so it is a new run.
            if state.current_stage in ("frame_task", "ask_user"):
                state.current_stage = "ask_user"
                pending = ask_user_pending(str(exc))
                ctx.summary["resume_state_file"] = str(ctx.run_dir / SNAPSHOT_FILE)
        except StageError as exc:
            state.outcome = RunOutcome.FAILED
            ctx.summary.update(failure_class=exc.failure_class, message=str(exc))
            ctx.emit("warning", {"failure_class": exc.failure_class, "error": str(exc)})
        except Exception as exc:
            # Anything unexpected is still recorded, as an internal failure (FR-023).
            state.outcome = RunOutcome.FAILED
            # Class and stage only, never str(exc): library and provider errors can echo keys
            # or data into the artifacts (ADR 0008, NFR-006).
            message = f"Unexpected {type(exc).__name__} during {state.current_stage}."
            ctx.summary.update(failure_class="internal", message=message)
            ctx.emit("warning", {"failure_class": "internal", "error": message})
        ctx.summary["status"] = status
        ctx.summary["stages"] = [h["stage"] for h in state.state_history]
        # Same pending node from either runner, so either can resume the run.
        store.save_snapshot(state, pending)
        # ADR 0008 order: the snapshot, summary and report are final first, then
        # evidence.json hashes them, then the log records evidence.json's own digest.
        ctx.summary["evidence_file"] = EVIDENCE_FILE
        _write_json(ctx.run_dir / SUMMARY_FILE, ctx.summary)
        _write_text_atomic(ctx.run_dir / REPORT_FILE, render_report(ctx.summary))
        evidence = _build_evidence(ctx, [MANIFEST_FILE, SUMMARY_FILE, REPORT_FILE, SNAPSHOT_FILE])
        _write_json(ctx.run_dir / EVIDENCE_FILE, evidence)
        ctx.emit(
            "artifact",
            {
                "files": [SUMMARY_FILE, REPORT_FILE, EVIDENCE_FILE],
                "evidence_sha256": sha256_of(ctx.run_dir / EVIDENCE_FILE),
            },
        )
    return RunResult(run_id=run_id, run_dir=ctx.run_dir, status=status, summary=ctx.summary)
