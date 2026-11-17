"""Command line entry point.

Owner: Area E (Shawdy).
Requirements: proposal section 4 (mandatory flags), FR-018, FR-019, FR-022 (user
overrides), NFR-014.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path
from typing import NamedTuple

PROVIDERS = ("none", "ollama", "gemini", "anthropic", "litellm")

# Run layout owned by the run store (memory/jsonl_memory.py, PR #17):
#   <root>/<run_id>/scratchpad.json
# TODO(student5): import SNAPSHOT_FILE from kaggle_ml_agent.memory.jsonl_memory once #17 merges.
SNAPSHOT_FILE = "scratchpad.json"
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
    parser.add_argument("--dataset", required=True, help="Kaggle ref, URL, or local CSV path.")
    parser.add_argument(
        "--state-file",
        type=parse_state_file,
        default=None,
        help=(
            f"Run snapshot, <root>/<run_id>/{SNAPSHOT_FILE}. Resumes that run if it exists, "
            f"otherwise starts it. Omit to start a new run under {DEFAULT_ROOT}/."
        ),
    )
    parser.add_argument(
        "--provider",
        choices=PROVIDERS,
        default="none",
        help="LLM backend. 'none' runs the deterministic planner (offline).",
    )
    parser.add_argument(
        "--max-iterations", type=int, default=3, help="Cap on self-critique loop cycles."
    )
    # User overrides (FR-022)
    parser.add_argument("--target", help="Target column. Asked interactively if ambiguous.")
    parser.add_argument("--task", choices=("regression", "classification"), help="Force task.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed (NFR-004).")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Parse arguments and run the workflow.

    Args:
        argv: Argument list. Defaults to sys.argv when None.

    Returns:
        Process exit code (0 on success).
    """
    args = build_parser().parse_args(argv)
    location = run_location(args.state_file)
    # TODO(student5): hand off to workflow_harness.run(...) once the graph exists. It
    # opens JsonlRunStore(location.root), then resume_workflow(run_id) if that run is in
    # the store, else create_run(location.run_id) + run_workflow(...).
    run = location.run_id or "<new>"
    print(
        f"[scaffold] dataset={args.dataset} target={args.target} provider={args.provider} "
        f"max_iterations={args.max_iterations} seed={args.seed} "
        f"store_root={location.root} run_id={run}"
    )
    print("[scaffold] workflow not implemented yet. See docs/PLAN.md.")
    return 0
