"""Command line entry point.

Owner: Area E (Shawdy).
Requirements: proposal section 4 (mandatory flags), FR-022 (user overrides), NFR-014.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

PROVIDERS = ("none", "ollama", "gemini", "anthropic", "litellm")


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
        type=Path,
        default=Path("artifacts/scratchpad.json"),
        help="Path to the JSON state snapshot used for resume.",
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
    # TODO(student5): hand off to workflow_harness.run(RunConfig(...)) once the graph exists.
    print(
        f"[scaffold] dataset={args.dataset} target={args.target} provider={args.provider} "
        f"max_iterations={args.max_iterations} seed={args.seed} state_file={args.state_file}"
    )
    print("[scaffold] workflow not implemented yet. See docs/PLAN.md.")
    return 0
