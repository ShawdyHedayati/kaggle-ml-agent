"""Command line entry point.

Owner: Area E (Shawdy).
Requirements: proposal section 4 (mandatory flags), FR-018, FR-019, FR-022 (user
overrides), NFR-014.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import NamedTuple

from dotenv import find_dotenv, load_dotenv

from kaggle_ml_agent.agents import workflow_harness
from kaggle_ml_agent.agents.models import RunConfig, TaskType
from kaggle_ml_agent.memory.jsonl_memory import SNAPSHOT_FILE

PROVIDERS = ("none", "ollama", "gemini", "anthropic", "litellm")

# Run layout owned by the run store: <root>/<run_id>/scratchpad.json
DEFAULT_ROOT = Path("artifacts")


class RunLocation(NamedTuple):
    """Where a run lives in the run store, derived from `--state-file`.

    Attributes:
        root: Store root directory, passed to `JsonlRunStore(root)`.
        run_id: Run folder name under `root`. None means "start a new run and let the
            store pick the id" (`create_run()`), so the CLI never invents ids.
    """

    root: Path
    run_id: str | None

    @property
    def snapshot_path(self: RunLocation) -> Path | None:
        """Path of the run's `scratchpad.json`, or None for a run not created yet."""
        return None if self.run_id is None else self.root / self.run_id / SNAPSHOT_FILE


def parse_state_file(value: str) -> Path:
    """Validate a `--state-file` value against the run store layout.

    The store, not the CLI, owns the snapshot file and its format
    (`{"run_id", "last_seq", "state", "pending"}`). So the flag has to point at
    `<root>/<run_id>/scratchpad.json`; anything else could never be found by the
    store on resume.

    Args:
        value: Raw flag value.

    Returns:
        The value as a Path.

    Raises:
        argparse.ArgumentTypeError: If the file name or run folder is wrong.
    """
    path = Path(value)
    if path.name != SNAPSHOT_FILE:
        raise argparse.ArgumentTypeError(
            f"must be <root>/<run_id>/{SNAPSHOT_FILE}, got {value!r} "
            f"(e.g. artifacts/demo/{SNAPSHOT_FILE})"
        )
    if path.parent.name in ("", ".", ".."):
        raise argparse.ArgumentTypeError(
            f"needs a run folder before {SNAPSHOT_FILE}, got {value!r} "
            f"(e.g. artifacts/demo/{SNAPSHOT_FILE})"
        )
    return path


def run_location(state_file: Path | None) -> RunLocation:
    """Map `--state-file` to the store root and run id.

    Args:
        state_file: Validated flag value, or None if the flag was omitted.

    Returns:
        `RunLocation(DEFAULT_ROOT, None)` for a new run when the flag is omitted,
        otherwise the snapshot's grandparent as root and its parent folder as run id.
    """
    if state_file is None:
        return RunLocation(DEFAULT_ROOT, None)
    return RunLocation(state_file.parent.parent, state_file.parent.name)


def build_parser() -> argparse.ArgumentParser:
    """Build the argument parser.

    Returns:
        Configured parser with the sponsor-mandated flags plus user overrides.
    """
    parser = argparse.ArgumentParser(
        prog="kaggle-ml-agent",
        description="Run the supervised ML workflow on a tabular dataset.",
    )
    # Sponsor-mandated flags
    parser.add_argument(
        "--dataset",
        required=True,
        help="Local CSV, Kaggle ref (owner/dataset or owner/dataset/file.csv), or Kaggle URL.",
    )
    parser.add_argument(
        "--state-file",
        type=parse_state_file,
        default=None,
        help=(
            f"Where the run lives: <root>/<run_id>/{SNAPSHOT_FILE}. A new folder starts a "
            f"run. A run that stopped to ask for --target or --task resumes when you rerun "
            f"the same command with the answer; any other existing run is refused. Omit to "
            f"start a new run under {DEFAULT_ROOT}/."
        ),
    )
    parser.add_argument(
        "--provider",
        choices=PROVIDERS,
        default="none",
        help="Planner backend. 'none' runs offline. 'gemini' uses GEMINI_API_KEY.",
    )
    parser.add_argument(
        "--max-iterations", type=int, default=3, help="Plan attempts allowed, the first included."
    )
    # User overrides (FR-022)
    parser.add_argument(
        "--target",
        help="Target column. If missing, the run stops and asks for it (exit 3); rerun "
        "with --target and the same --state-file to resume.",
    )
    parser.add_argument("--task", choices=("regression", "classification"), help="Force task.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed (NFR-004).")
    parser.add_argument(
        "--runner",
        choices=("linear", "graph"),
        default="linear",
        help="linear runs the stages in order. graph runs the same stages through the "
        "pydantic-graph workflow, which replans when a gate asks for a revision.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Parse arguments and run the workflow.

    Args:
        argv: Argument list. Defaults to sys.argv when None.

    Returns:
        Process exit code (0 on success).
    """
    args = build_parser().parse_args(argv)
    # Credentials in a .env in the working folder or above it (KAGGLE_USERNAME /
    # KAGGLE_KEY and friends). Values already in the environment win. Nothing from it
    # is ever logged.
    load_dotenv(find_dotenv(usecwd=True), override=False)
    location = run_location(args.state_file)
    config = RunConfig(
        dataset=args.dataset,
        target=args.target,
        task=TaskType(args.task) if args.task else None,
        provider=args.provider,
        max_iterations=args.max_iterations,
        seed=args.seed,
    )
    try:
        result = workflow_harness.run(config, location.root, location.run_id, runner=args.runner)
    except workflow_harness.StageError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return workflow_harness.EXIT_CODES["failed"]
    print(_console_summary(result))
    return result.exit_code


def _console_summary(result: workflow_harness.RunResult) -> str:
    """A few lines for the terminal; the full story is in report.md."""
    s = result.summary
    lines = [f"run {result.run_id}: {result.status}"]
    if framing := s.get("framing"):
        lines.append(f"  task: {framing['task_type']} on '{framing['target']}'")
    for row in s.get("results", []):
        label = f"{row['model']} (baseline)" if row["is_baseline"] else row["model"]
        metrics = ", ".join(f"{k}={v:.3f}" for k, v in row["test"].items() if isinstance(v, float))
        lines.append(f"  {label}: {metrics}")
    for review in s.get("reviews", []):
        if review["decision"] != "accept":
            lines.append(f"  {review['gate']} gate: {review['decision']}")
            lines.extend(f"    - {e}" for e in review["evidence"])
    if final := s.get("final_answer"):
        lines.append(f"  {final['text']}")
    if message := s.get("message"):
        lines.append(f"  {message}")
    if resume := s.get("resume_state_file"):
        lines.append(f"  to resume, rerun with the answer and --state-file {resume}")
    lines.append(f"  artifacts: {result.run_dir}")
    return "\n".join(lines)
