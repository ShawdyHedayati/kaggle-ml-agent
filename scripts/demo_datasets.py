"""Run the offline pipeline on several datasets and print one line per run.

Owner: Area E (Shawdy).

Shows the same code handling regression and classification on data it was not
written for. Uses the car fixture plus scikit-learn's bundled datasets, which ship
with the library, so this works with no network and nothing committed to git. The
CSVs and runs go under `artifacts/` (gitignored).

    mise run demo-datasets
"""

from __future__ import annotations

import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pandas as pd
from sklearn import datasets

from kaggle_ml_agent.agents import workflow_harness
from kaggle_ml_agent.agents.models import RunConfig

ROOT = Path("artifacts")
DATA_DIR = ROOT / "demo_datasets"
CARS = Path("tests/fixtures/cars_small.csv")

# name -> (loader, has class labels)
SKLEARN: dict[str, tuple[Callable[..., Any], bool]] = {
    "iris": (datasets.load_iris, True),
    "wine": (datasets.load_wine, True),
    "breast_cancer": (datasets.load_breast_cancer, True),
    "diabetes": (datasets.load_diabetes, False),
}


def write_sklearn_csv(name: str) -> Path:
    """Save one bundled scikit-learn dataset as a CSV with a `target` column.

    Args:
        name: Key in `SKLEARN`.

    Returns:
        Path of the CSV.
    """
    loader, has_labels = SKLEARN[name]
    bunch = loader(as_frame=True)
    df: pd.DataFrame = bunch.frame
    if has_labels:
        # Class names instead of 0/1/2, like a real dataset would have.
        df["target"] = [bunch.target_names[i] for i in bunch.target]
    path = DATA_DIR / f"{name}.csv"
    df.to_csv(path, index=False)
    return path


def best_line(summary: dict[str, Any]) -> str:
    """Describe the best non-baseline model against the baseline.

    Args:
        summary: A run's summary.

    Returns:
        For example `Ridge r2=0.914 (baseline -1.118)`.
    """
    if final := summary.get("final_answer"):
        # The checked summary: the metric the run was graded on, not one we pick here.
        metric = final["headline_metric"]
        return (
            f"{final['best_model']} {metric}={final['best_score']:.3f} "
            f"(baseline {final['baseline_score']:.3f})"
        )
    results = summary.get("results", [])
    task = summary.get("framing", {}).get("task_type")
    metric = "r2" if task == "regression" else "f1_macro"
    baseline = next((r for r in results if r["is_baseline"]), None)
    scored = [r for r in results if not r["is_baseline"] and r["test"].get(metric) is not None]
    if baseline is None or not scored:
        return summary.get("message", "")
    best = max(scored, key=lambda r: r["test"][metric])
    base = baseline["test"].get(metric)
    base_text = f"{base:.3f}" if isinstance(base, float) else "n/a"
    return f"{best['model']} {metric}={best['test'][metric]:.3f} (baseline {base_text})"


def main() -> int:
    """Run every demo dataset and print a summary table.

    Returns:
        0 if every run completed, otherwise 1.
    """
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    jobs = [("cars_small", CARS, "price")]
    jobs += [(name, write_sklearn_csv(name), "target") for name in SKLEARN]

    all_ok = True
    print(f"{'dataset':<15}{'task':<16}{'status':<11}best model")
    for name, path, target in jobs:
        result = workflow_harness.run(RunConfig(dataset=str(path), target=target), ROOT)
        task = result.summary.get("framing", {}).get("task_type", "-")
        print(f"{name:<15}{task:<16}{result.status:<11}{best_line(result.summary)}")
        all_ok = all_ok and result.status == "completed"
    print(f"\nReports: {ROOT}/<run_id>/report.md")
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
