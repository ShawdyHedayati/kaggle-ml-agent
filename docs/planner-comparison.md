# Planner comparison: rule-based vs. Gemini

- Owner: Area A (Bellarose)
- Status: Driver and offline results recorded. Live Gemini results pending.
- Requirements: FR-006, FR-008, NFR-001, NFR-005, NFR-008. Sponsor delivery plan, step 4.
- Code: `src/kaggle_ml_agent/planner_comparison.py`
- Tests: `tests/unit/test_planner_comparison.py`

## Question

Does letting Gemini write the plan beat the rule-based planner when everything else is
held the same? "No measurable improvement" and "Gemini costs more or gets rejected" are
valid answers. The protocol reports them the same way it reports a win.

## Modes

All three run through the graph runner (`--runner graph`), so the only differences are
the planner and the number of plan attempts.

| Mode | Provider | Plan attempts | What it isolates |
| -- | -- | -- | -- |
| `rules-1` | `none` | 1 | The deterministic baseline planner |
| `gemini-1` | `gemini` | 1 | Gemini's first plan, no help from the gates |
| `gemini-revise` | `gemini` | `--max-attempts` (default 3) | Gemini plus plan-gate feedback between attempts |

## What is held fixed

| Input | How it's held fixed | Checked by |
| -- | -- | -- |
| Dataset | Every mode reads the same CSV | SHA-256 from each run's manifest |
| Holdout | Same seed, fixed 80/20 split assigned before profiling (ADR 0006) | `seed`, `n_train`, `n_test` per row |
| Model choices | Same estimator allow-list for both planners | Plan gate |
| Fit budget | 10 parameter combinations per run, baseline included (ADR 0007) | `charged_combinations` per row |
| Comparison metric | MAE for regression, macro F1 for classification, set by the driver | `metric` column |
| Winner selection | Locked by development CV before the test set is scored (ADR 0006) | Harness |

`check_same_inputs` compares the digests and holdouts after every comparison. If they
differ, `results.md` gets an "Input mismatches" section and the console prints a warning.

Not held fixed: the CV fold count. It is part of the plan being compared, so it is
recorded per run (`cv_folds`) instead of forced.

## Datasets

Both are generated from scikit-learn, so no download or committed data is needed.

| Dataset | Task | Target | Why it's included |
| -- | -- | -- | -- |
| `diabetes` | Regression, 442 rows, 10 numeric features | `target` | Plain regression; compared on MAE. |
| `imbalanced_churn` | Classification, 1,000 rows, 8 features, about 13% "yes" | `churned` | Below the 20% imbalance line. A plan that scores on accuracy or skips stratification shows up here. Generated with `make_classification(weights=[0.89], flip_y=0.03, class_sep=0.6, random_state=7)` so models land well below 1.0 macro F1 (the rule-based plan gets 0.89). |

## Commands

```bash
# Offline: rule-based mode runs, Gemini rows are listed as skipped. No API calls,
# even with GEMINI_API_KEY set.
mise run compare-planners

# Live: needs GEMINI_API_KEY in .env. Pin the model so reruns use the same version.
GEMINI_MODEL=<model-id> uv run python -m kaggle_ml_agent.planner_comparison --live --repeats 3
```

| Flag | Default | Meaning |
| -- | -- | -- |
| `--live` | off | Also run the two Gemini modes |
| `--repeats` | 1 | Runs per dataset and mode (at least 1). Gemini can answer differently each time. |
| `--max-attempts` | 3 | Plan attempts for `gemini-revise` (at least 2) |
| `--seed` | 42 | Run seed for every case |
| `--out` | `artifacts/planner_comparison` | Parent folder; each comparison gets a new timestamped folder |

Run count: 2 datasets × 3 modes × `--repeats`. Offline, only the 2 `rules-1` cases fit
models.

## Output

Each comparison writes `artifacts/planner_comparison/<UTC timestamp>/` (gitignored):

- `data/`: the two CSVs
- `runs/<run_id>/`: each run's normal artifacts, including `report.md` and `evidence.json`
- `results.csv`: every row, every column
- `results.md`: setup, a summary per dataset and mode, every case, and caveats

| Column | Meaning |
| -- | -- |
| `status` | `completed`, `rejected`, `failed`, `needs_input`, `error` (crashed before finishing), or `skipped` |
| `plan_accepted` | Whether the last plan-gate review accepted |
| `attempts` | Times the run reached the plan stage |
| `final_score`, `baseline_score` | Comparison metric on the final test set |
| `improvement` | Positive when the model beats the dummy baseline (baseline − model for MAE, model − baseline for F1) |
| `dev_cv_score` | Development CV mean for the same model; a different question from the final score |
| `elapsed_s` | Wall time for the run |
| `python_peak_mb` | Peak Python allocations (tracemalloc), not whole-process memory |
| `api_calls` | Gemini planning calls. Token counts aren't recorded by the harness, so they're not reported. |
| `requested_model`, `resolved_model` | Model asked for and the version Gemini reported |

Means in the summary only use runs that produced a score; the counts next to them show
how many that was. A crash in one case becomes an `error` row with the exception class
only (no message text, ADR 0008) and the rest of the comparison keeps running. The exit
code is 1 only if a case crashed.

## Reproducing a table

1. Check out the same commit and run `mise run setup`.
2. Run the same command with the same `--seed`, `--repeats`, `--max-attempts` and
   `GEMINI_MODEL`.
3. Compare `dataset_sha256`, `seed`, `n_train` and `n_test` with the published
   `results.csv`. `rules-1` rows should match exactly. Gemini rows can differ if the
   provider changes the model behind the version it reports.

## Results

**Offline, 2026-12-07** (`mise run compare-planners`, seed 42, one repeat, Windows):

| dataset | mode | status | metric | final | vs. baseline |
| -- | -- | -- | -- | -- | -- |
| diabetes | rules-1 | completed | MAE | 42.857 | 21.150 better |
| diabetes | gemini-1, gemini-revise | skipped | MAE | n/a | n/a |
| imbalanced_churn | rules-1 | completed | macro F1 | 0.887 | 0.421 better |
| imbalanced_churn | gemini-1, gemini-revise | skipped | macro F1 | n/a | n/a |

The same numbers came out on Linux, so the rule-based rows are reproducible across
platforms.

**Live Gemini: pending.** It needs an authorized run with `--live`; record the date,
commit, `GEMINI_MODEL`, and `--repeats` here when it exists. No claim of improvement is
made until then.
