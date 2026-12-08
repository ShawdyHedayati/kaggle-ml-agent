"""Controlled comparison of the rule-based planner and the Gemini planner.

Owner: Area A (Bellarose).
Requirements: FR-006, FR-008, NFR-001, NFR-005, NFR-008. Sponsor delivery plan,
step 4 ("Compare the offline and Gemini planners fairly").

The question this answers: does letting Gemini write the plan beat the rule-based
planner, once everything else is held the same? Each dataset runs in three modes,
all through the graph runner so the only thing that changes is the planner and
whether it gets to revise:

    rules-1         offline rule-based planner, one plan attempt
    gemini-1        Gemini planner, one plan attempt
    gemini-revise   Gemini planner, up to `--max-attempts` plan attempts, with the
                    plan gate's feedback passed back between attempts

Held fixed for every mode: the same CSV (checked by SHA-256), the same seed, so the
same 80/20 holdout (ADR 0006), the same estimator allow-list, the same 10-combination
fit budget (ADR 0007), and the same comparison metric. The CV fold count is part of
the plan, so it's recorded per run instead of forced.

Every case gets a row, including runs that were rejected, failed, or skipped. A
comparison that only shows the runs that worked would hide exactly the cases
the sponsor asked about (Gemini costs more, gets rejected, or doesn't help).

Offline by default: the Gemini modes are skipped unless `--live` is passed, so tests,
CI and the classroom demo never call an API even when a key is in `.env` (NFR-008).

    mise run compare-planners                         # offline, Gemini rows skipped
    uv run python -m kaggle_ml_agent.planner_comparison --live --repeats 3

Results go under `artifacts/planner_comparison/<session>/` (gitignored): one folder
per run plus `results.csv` and `results.md`.
"""

from __future__ import annotations

import argparse
import csv
import importlib.metadata
import os
import platform
import sys
import time
import tracemalloc
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, fields
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import pandas as pd
from dotenv import find_dotenv, load_dotenv
from sklearn.datasets import load_diabetes, make_classification

from kaggle_ml_agent.agents import workflow_harness
from kaggle_ml_agent.agents.models import RunConfig
from kaggle_ml_agent.ml_tools.modeling import MAX_RUN_PARAM_COMBINATIONS

DEFAULT_OUT = Path("artifacts/planner_comparison")
DEFAULT_SEED = 42
DEFAULT_MAX_ATTEMPTS = 3

# The metric each kind of task is compared on, and whether lower is better.
# MAE for regression and macro F1 for the imbalanced set, as the sponsor plan asks.
# Fixed here on purpose: if the planner picked its own metric, two modes could each
# "win" on a different number and the comparison would mean nothing.
COMPARISON_METRICS: dict[str, tuple[str, bool]] = {
    "regression": ("mae", True),
    "classification": ("f1_macro", False),
}

# Kept so the CSVs are the same every time. Separate from the run seed so changing
# --seed changes the split, not the data.
DATA_SEED = 7

RunFn = Callable[..., workflow_harness.RunResult]


@dataclass(frozen=True)
class Mode:
    """One way of planning a run.

    Attributes:
        name: Short label used in the results.
        provider: `none` for the rule-based planner, `gemini` for the live one.
        max_attempts: Plan attempts allowed (`RunConfig.max_iterations`).
    """

    name: str
    provider: Literal["none", "gemini"]
    max_attempts: int

    @property
    def needs_api(self: Mode) -> bool:
        """True when this mode calls Gemini."""
        return self.provider == "gemini"


def build_modes(max_attempts: int = DEFAULT_MAX_ATTEMPTS) -> list[Mode]:
    """The three modes in the order they run and are reported.

    Args:
        max_attempts: Plan attempts for `gemini-revise`.

    Returns:
        rules-1, gemini-1, gemini-revise.
    """
    return [
        Mode("rules-1", "none", 1),
        Mode("gemini-1", "gemini", 1),
        Mode("gemini-revise", "gemini", max_attempts),
    ]


@dataclass(frozen=True)
class Dataset:
    """One dataset in the comparison.

    Attributes:
        name: Short label used in the results.
        path: The CSV every mode reads.
        target: Target column.
        task: `regression` or `classification`, which picks the comparison metric.
        why: Why it's included (the inclusion criterion).
    """

    name: str
    path: Path
    target: str
    task: Literal["regression", "classification"]
    why: str


def write_datasets(data_dir: Path) -> list[Dataset]:
    """Write the comparison datasets as CSVs.

    Both come from scikit-learn, so this needs no network and nothing in git.

    Args:
        data_dir: Folder for the CSVs.

    Returns:
        The datasets, regression first.
    """
    data_dir.mkdir(parents=True, exist_ok=True)

    # Regression: scikit-learn's diabetes data, 442 rows, 10 numeric features.
    diabetes = load_diabetes(as_frame=True).frame
    diabetes_path = data_dir / "diabetes.csv"
    diabetes.to_csv(diabetes_path, index=False)

    # Imbalanced classification: about 13% "yes", close to the accuracy trap case.
    # An always-"no" model gets about 87% accuracy here and a low macro F1, so this
    # is where a bad plan (accuracy scoring, unstratified folds) shows up.
    # class_sep and flip_y make it hard enough that models land around 0.8 macro F1
    # instead of 0.98. If every plan scored near perfect, the comparison couldn't
    # tell the planners apart.
    x, y = make_classification(
        n_samples=1000,
        n_features=8,
        n_informative=4,
        weights=[0.89],
        flip_y=0.03,
        class_sep=0.6,
        random_state=DATA_SEED,
    )
    churn = pd.DataFrame(x, columns=[f"feature_{i}" for i in range(1, 9)])
    churn["churned"] = ["yes" if label == 1 else "no" for label in y]
    churn_path = data_dir / "imbalanced_churn.csv"
    churn.to_csv(churn_path, index=False)

    return [
        Dataset(
            "diabetes",
            diabetes_path,
            "target",
            "regression",
            "Regression with only numeric features; scored on MAE.",
        ),
        Dataset(
            "imbalanced_churn",
            churn_path,
            "churned",
            "classification",
            "About 13% minority class; tests whether the plan avoids the accuracy trap.",
        ),
    ]


@dataclass
class CaseResult:
    """One row of the results table: one dataset, one mode, one repeat.

    Scores are on the final test set and labeled that way. `dev_cv_score` is the
    development CV mean for the same model, kept separate because it answers a
    different question (ADR 0006).

    `improvement` is always "positive means better than the baseline": baseline
    minus model for MAE, model minus baseline for F1.
    """

    dataset: str
    task: str
    metric: str
    mode: str
    provider: str
    max_attempts: int
    repeat: int
    status: str
    plan_accepted: bool | None = None
    attempts: int | None = None
    selected_model: str | None = None
    final_score: float | None = None
    baseline_score: float | None = None
    improvement: float | None = None
    dev_cv_score: float | None = None
    dataset_sha256: str | None = None
    seed: int | None = None
    n_train: int | None = None
    n_test: int | None = None
    cv_folds: int | None = None
    charged_combinations: int | None = None
    combination_budget: int = MAX_RUN_PARAM_COMBINATIONS
    elapsed_s: float | None = None
    python_peak_mb: float | None = None
    api_calls: int | None = None
    requested_model: str | None = None
    resolved_model: str | None = None
    run_id: str | None = None
    note: str = ""


def _score(row: dict[str, Any], section: str, metric: str) -> float | None:
    # A metric can be missing or None (for example F1 on a test set with one
    # class). Return None instead of guessing, so the table shows "n/a".
    value = row.get(section, {}).get(metric)
    return value if isinstance(value, float) else None


def _improvement(
    model: float | None, baseline: float | None, lower_is_better: bool
) -> float | None:
    if model is None or baseline is None:
        return None
    return baseline - model if lower_is_better else model - baseline


def case_from_summary(
    dataset: Dataset, mode: Mode, repeat: int, result: workflow_harness.RunResult
) -> CaseResult:
    """Turn one finished run into a results row.

    Reads only `summary.json` fields the harness already writes, so the comparison
    and the run's own report can't disagree.

    Args:
        dataset: The dataset the run used.
        mode: The mode the run used.
        repeat: Which repeat this is, starting at 1.
        result: What `workflow_harness.run` returned.

    Returns:
        The row, with anything the run didn't reach left as None.
    """
    summary = result.summary
    metric, lower_is_better = COMPARISON_METRICS[dataset.task]
    execution = summary.get("execution", {})
    split = execution.get("split", {})

    # Attempts = how many times the run reached the plan stage.
    attempts = summary.get("stages", []).count("plan")
    # The last plan-gate review is the one that let the run go on (or stopped it).
    plan_reviews = [r for r in summary.get("reviews", []) if r["gate"] == "plan"]
    plan_accepted = plan_reviews[-1]["decision"] == "accept" if plan_reviews else None

    results = summary.get("results", [])
    baseline = next((r for r in results if r["is_baseline"]), None)
    # After ADR 0006 only one non-baseline model is scored on the test set: the
    # one development CV picked. So there's at most one other row.
    selected = next((r for r in results if not r["is_baseline"]), None)
    final_score = _score(selected, "test", metric) if selected else None
    baseline_score = _score(baseline, "test", metric) if baseline else None

    calls = summary.get("planner_calls", [])
    return CaseResult(
        dataset=dataset.name,
        task=dataset.task,
        metric=metric,
        mode=mode.name,
        provider=mode.provider,
        max_attempts=mode.max_attempts,
        repeat=repeat,
        status=result.status,
        plan_accepted=plan_accepted,
        attempts=attempts or None,
        selected_model=selected["model"] if selected else None,
        final_score=final_score,
        baseline_score=baseline_score,
        improvement=_improvement(final_score, baseline_score, lower_is_better),
        dev_cv_score=_score(selected, "cv_mean", metric) if selected else None,
        dataset_sha256=summary.get("input", {}).get("sha256"),
        seed=summary.get("seed"),
        n_train=split.get("n_train"),
        n_test=split.get("n_test"),
        cv_folds=execution.get("cv_folds"),
        charged_combinations=execution.get("charged_combinations"),
        api_calls=len(calls) if mode.needs_api else 0,
        requested_model=summary.get("planner_model"),
        resolved_model=summary.get("planner_model_version"),
        run_id=result.run_id,
        note=summary.get("message", ""),
    )


def run_case(
    dataset: Dataset,
    mode: Mode,
    repeat: int,
    seed: int,
    runs_root: Path,
    run_fn: RunFn,
) -> CaseResult:
    """Run one dataset in one mode and measure it.

    Args:
        dataset: What to run on.
        mode: How to plan it.
        repeat: Which repeat this is, starting at 1.
        seed: Run seed, the same for every mode so the holdout is the same.
        runs_root: Run store root for this session.
        run_fn: `workflow_harness.run`, or a fake in tests.

    Returns:
        The row. A crash becomes an `error` row instead of stopping the whole
        comparison, so one bad case can't hide the others.
    """
    config = RunConfig(
        dataset=str(dataset.path),
        target=dataset.target,
        provider=mode.provider,
        max_iterations=mode.max_attempts,
        seed=seed,
    )
    tracemalloc.start()
    started = time.perf_counter()
    try:
        # run_id=None lets the run store pick a fresh id, so repeats never collide.
        result = run_fn(config, runs_root, None, runner="graph")
    except Exception as exc:
        # Class name only: provider messages can echo keys or data (ADR 0008).
        case = CaseResult(
            dataset=dataset.name,
            task=dataset.task,
            metric=COMPARISON_METRICS[dataset.task][0],
            mode=mode.name,
            provider=mode.provider,
            max_attempts=mode.max_attempts,
            repeat=repeat,
            status="error",
            note=f"{type(exc).__name__} before the run finished.",
        )
    else:
        case = case_from_summary(dataset, mode, repeat, result)
    finally:
        elapsed = time.perf_counter() - started
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
    case.elapsed_s = round(elapsed, 2)
    # tracemalloc only sees memory Python allocates (numpy included), not the
    # whole process, so the column says "python" to not overclaim.
    case.python_peak_mb = round(peak / 1_000_000, 1)
    return case


def skipped_case(dataset: Dataset, mode: Mode, repeat: int, reason: str) -> CaseResult:
    """A row for a case that wasn't run, so it still shows up in the table.

    Args:
        dataset: The dataset it would have used.
        mode: The mode it would have used.
        repeat: Which repeat, starting at 1.
        reason: Why it was skipped.

    Returns:
        The row with status `skipped`.
    """
    return CaseResult(
        dataset=dataset.name,
        task=dataset.task,
        metric=COMPARISON_METRICS[dataset.task][0],
        mode=mode.name,
        provider=mode.provider,
        max_attempts=mode.max_attempts,
        repeat=repeat,
        status="skipped",
        note=reason,
    )


def compare(
    datasets: Sequence[Dataset],
    modes: Sequence[Mode],
    runs_root: Path,
    *,
    live: bool,
    repeats: int = 1,
    seed: int = DEFAULT_SEED,
    run_fn: RunFn = workflow_harness.run,
) -> list[CaseResult]:
    """Run every dataset in every mode and collect one row per case.

    The order is fixed (dataset, then mode, then repeat) so two comparisons can be
    lined up row by row.

    Args:
        datasets: What to run on.
        modes: How to plan.
        runs_root: Run store root for this session.
        live: Run the Gemini modes. If False they're recorded as skipped and no
            API is called, even if a key is set.
        repeats: Runs per dataset and mode. Gemini can answer differently each
            time, so repeats show how much its plans vary.
        seed: Run seed, shared by every case.
        run_fn: `workflow_harness.run`, or a fake in tests.

    Returns:
        One row per dataset, mode and repeat, in run order.

    Raises:
        ValueError: If `repeats` is below 1.
    """
    if repeats < 1:
        raise ValueError(f"repeats must be at least 1, got {repeats}")
    cases: list[CaseResult] = []
    for dataset in datasets:
        for mode in modes:
            for repeat in range(1, repeats + 1):
                if mode.needs_api and not live:
                    cases.append(skipped_case(dataset, mode, repeat, "offline (pass --live)"))
                    continue
                cases.append(run_case(dataset, mode, repeat, seed, runs_root, run_fn))
    return cases


def check_same_inputs(cases: Sequence[CaseResult]) -> list[str]:
    """Check the fixed inputs really were the same across modes.

    If two modes saw a different file or a different holdout, their scores
    aren't comparable, so the results note says so instead of hiding it.

    Args:
        cases: The rows from `compare`.

    Returns:
        One line per dataset where the inputs differed. Empty when they matched.
    """
    problems = []
    for name in dict.fromkeys(c.dataset for c in cases):
        ran = [c for c in cases if c.dataset == name and c.dataset_sha256 is not None]
        digests = {c.dataset_sha256 for c in ran}
        holdouts = {(c.seed, c.n_train, c.n_test) for c in ran if c.n_test is not None}
        if len(digests) > 1:
            problems.append(f"{name}: modes read different files ({len(digests)} digests).")
        if len(holdouts) > 1:
            # sorted() on the string form, since a field can be None and None
            # can't be compared with an int.
            shown = ", ".join(sorted(str(h) for h in holdouts))
            problems.append(f"{name}: modes used different holdouts ({shown}).")
    return problems


def _fmt(value: object) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, float):
        return f"{value:.3f}"
    # A "|" or a line break in a run's message would split the markdown table row.
    return str(value).replace("|", "\\|").replace("\n", " ")


def _mean(values: Sequence[float | None]) -> float | None:
    numbers = [v for v in values if v is not None]
    return sum(numbers) / len(numbers) if numbers else None


def aggregate(cases: Sequence[CaseResult]) -> list[dict[str, Any]]:
    """Summarize each dataset and mode across repeats.

    Means only use runs that produced a score. The counts show how many that was,
    so a mode that's usually rejected can't look good off its one lucky run.

    Args:
        cases: The rows from `compare`.

    Returns:
        One dict per dataset and mode, in run order.
    """
    rows = []
    groups = dict.fromkeys((c.dataset, c.mode) for c in cases)
    for dataset, mode in groups:
        group = [c for c in cases if c.dataset == dataset and c.mode == mode]
        rows.append(
            {
                "dataset": dataset,
                "mode": mode,
                "metric": group[0].metric,
                "runs": len(group),
                "completed": sum(c.status == "completed" for c in group),
                "rejected": sum(c.status == "rejected" for c in group),
                "failed": sum(c.status in ("failed", "error") for c in group),
                "skipped": sum(c.status == "skipped" for c in group),
                "mean_final": _mean([c.final_score for c in group]),
                "mean_improvement": _mean([c.improvement for c in group]),
                "mean_attempts": _mean([c.attempts for c in group if c.attempts is not None]),
                "mean_elapsed_s": _mean([c.elapsed_s for c in group]),
                "api_calls": sum(c.api_calls or 0 for c in group),
            }
        )
    return rows


def write_csv(cases: Sequence[CaseResult], path: Path) -> None:
    """Write every row, every column, for anyone who wants to redo the analysis.

    Args:
        cases: The rows from `compare`.
        path: Where to write.
    """
    columns = [f.name for f in fields(CaseResult)]
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(asdict(c) for c in cases)


def render_markdown(
    cases: Sequence[CaseResult], datasets: Sequence[Dataset], live: bool, seed: int
) -> str:
    """The results note: setup, per-mode summary, every case, and caveats.

    Args:
        cases: The rows from `compare`.
        datasets: The datasets, for the inclusion criteria.
        live: Whether the Gemini modes ran.
        seed: The run seed.

    Returns:
        Markdown text.
    """
    try:
        version = importlib.metadata.version("kaggle-ml-agent")
    except importlib.metadata.PackageNotFoundError:
        version = "unavailable"
    pinned = os.getenv("GEMINI_MODEL", "").strip()
    lines = [
        "# Planner comparison",
        "",
        f"- Date (UTC): {datetime.now(UTC):%Y-%m-%d %H:%M}",
        f"- Code version: {version}, Python {platform.python_version()} on {platform.system()}",
        f"- Seed: {seed} (same 80/20 holdout for every mode)",
        f"- Fit budget: {MAX_RUN_PARAM_COMBINATIONS} parameter combinations per run",
        f"- Gemini: {'ran' if live else 'skipped (offline)'}; "
        f"GEMINI_MODEL={pinned or 'not pinned (gemini-flash-latest alias can change)'}",
        "- Scores are on the final test set. Development CV is a separate column.",
        "- Improvement is positive when the model beats the dummy baseline.",
        "- Memory is Python allocations (tracemalloc), not the whole process.",
        "",
        "## Datasets",
        "",
    ]
    lines += [f"- {d.name} ({d.task}, target `{d.target}`): {d.why}" for d in datasets]
    if problems := check_same_inputs(cases):
        lines += ["", "## Input mismatches (scores below are not comparable)", ""]
        lines += [f"- {p}" for p in problems]

    lines += [
        "",
        "## Summary by mode",
        "",
        "| dataset | mode | metric | runs | completed | rejected | failed | skipped "
        "| mean final | mean improvement | mean attempts | mean seconds | API calls |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for row in aggregate(cases):
        lines.append("| " + " | ".join(_fmt(v) for v in row.values()) + " |")

    columns = (
        "dataset",
        "mode",
        "repeat",
        "status",
        "plan_accepted",
        "attempts",
        "selected_model",
        "final_score",
        "baseline_score",
        "improvement",
        "dev_cv_score",
        "cv_folds",
        "elapsed_s",
        "api_calls",
        "resolved_model",
        "note",
    )
    lines += [
        "",
        "## Every case",
        "",
        "| " + " | ".join(columns) + " |",
        "|" + "---|" * len(columns),
    ]
    for case in cases:
        values = asdict(case)
        lines.append("| " + " | ".join(_fmt(values[c]) for c in columns) + " |")
    if not live:
        lines += ["", "Gemini results are pending: rerun with `--live` and a GEMINI_API_KEY."]
    return "\n".join(lines) + "\n"


def new_session_dir(out: Path) -> Path:
    """A fresh folder for one comparison, so an earlier table is never overwritten.

    Args:
        out: Parent folder.

    Returns:
        `out/<UTC timestamp>`, with `-2`, `-3`, ... added if that name is taken.
    """
    stamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
    candidate, n = out / stamp, 1
    while candidate.exists():
        n += 1
        candidate = out / f"{stamp}-{n}"
    candidate.mkdir(parents=True)
    return candidate


def _at_least(minimum: int) -> Callable[[str], int]:
    # argparse type that rejects numbers below `minimum` with a usage error.
    def parse(value: str) -> int:
        number = int(value)
        if number < minimum:
            raise argparse.ArgumentTypeError(f"must be at least {minimum}, got {number}")
        return number

    return parse


def build_parser() -> argparse.ArgumentParser:
    """Build the argument parser.

    Returns:
        The parser.
    """
    parser = argparse.ArgumentParser(
        prog="compare-planners",
        description="Compare the rule-based and Gemini planners on the same data and budget.",
    )
    parser.add_argument(
        "--live",
        action="store_true",
        help="Also run the Gemini modes (needs GEMINI_API_KEY). Off by default.",
    )
    parser.add_argument(
        "--repeats", type=_at_least(1), default=1, help="Runs per dataset and mode."
    )
    parser.add_argument(
        "--max-attempts",
        type=_at_least(2),
        default=DEFAULT_MAX_ATTEMPTS,
        help="Plan attempts for gemini-revise (at least 2, or it's the same as gemini-1).",
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="Run seed for every case.")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="Parent output folder.")
    return parser


def main(argv: Sequence[str] | None = None, run_fn: RunFn = workflow_harness.run) -> int:
    """Run the comparison and write `results.csv` and `results.md`.

    Args:
        argv: Arguments. Defaults to sys.argv when None.
        run_fn: `workflow_harness.run`, or a fake in tests.

    Returns:
        0 if no case crashed. Rejected and skipped cases are real outcomes, not
        errors, so they don't change the exit code.
    """
    args = build_parser().parse_args(argv)
    load_dotenv(find_dotenv(usecwd=True), override=False)
    if args.live and not os.getenv("GEMINI_MODEL", "").strip():
        print(
            "warning: GEMINI_MODEL is not set, so the gemini-flash-latest alias is used and "
            "may change between runs. Pin it for results you plan to publish.",
            file=sys.stderr,
        )
    session = new_session_dir(args.out)
    datasets = write_datasets(session / "data")
    cases = compare(
        datasets,
        build_modes(args.max_attempts),
        session / "runs",
        live=args.live,
        repeats=args.repeats,
        seed=args.seed,
        run_fn=run_fn,
    )
    write_csv(cases, session / "results.csv")
    (session / "results.md").write_text(
        render_markdown(cases, datasets, args.live, args.seed), encoding="utf-8"
    )

    print(f"{'dataset':<18}{'mode':<15}{'status':<10}{'metric':<10}{'final':>8}{'vs base':>9}")
    for c in cases:
        print(
            f"{c.dataset:<18}{c.mode:<15}{c.status:<10}{c.metric:<10}"
            f"{_fmt(c.final_score):>8}{_fmt(c.improvement):>9}"
        )
    for problem in check_same_inputs(cases):
        print(f"warning: {problem}", file=sys.stderr)
    print(f"\nResults: {session}/results.md")
    return 1 if any(c.status == "error" for c in cases) else 0


if __name__ == "__main__":
    sys.exit(main())
