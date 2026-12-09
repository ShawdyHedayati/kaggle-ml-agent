# Capstone acceptance and handoff

- Owner: Area E (Shawdy), with every area owner for their rows
- Status: Released. v1.0.0 (2026-12-08) passed the independent walkthrough below;
  v1.0.1 drops exact duplicate rows before the split (mentor review, #88).
- Requirements: every FR and NFR in [the sponsor requirements](sponsor/requirements.md),
  checked against its Verification and Acceptance Matrix

This page is for someone who didn't build the project: how to run it, where the
evidence for each requirement is, and what was deferred.

## Acceptance runbook

From a clean checkout on Windows or Linux, with `mise` installed:

| # | Command | Expected |
| -- | -- | -- |
| 1 | `mise run setup` | Installs Python 3.12, uv, dependencies and hooks; exit 0 |
| 2 | `mise run check` | Lint, format, mypy strict and every offline test pass; exit 0 |
| 3 | `mise run demo-graph` | `completed` through the graph runner; prints the run folder |
| 4 | `mise run demo` | Same result through the linear runner |
| 5 | `mise run compare-planners` | 2 `rules-1` rows completed, 4 Gemini rows skipped |

No API keys or network are needed for any of these (NFR-008). Step 3 should match the
[sample report](sample-report.md): Ridge at R² 0.91 against -1.12 for the baseline.

To verify a run's evidence (ADR 0008), recompute a digest and compare it with
`evidence.json`:

```powershell
$run = 'artifacts\<run_id>'
(Get-FileHash "$run\report.md" -Algorithm SHA256).Hash.ToLower()
(Get-Content "$run\evidence.json" -Raw | ConvertFrom-Json).artifacts.'report.md'
```

On Linux: `sha256sum "$run/report.md"` and `jq '.artifacts["report.md"]' "$run/evidence.json"`.
The two values must match. Edit the report and they won't.

## Requirements matrix

Status: **Met** means the behavior exists and the evidence column tests it. **Partial**
means some of it exists and the gap is listed. **Not met** means it needs a sponsor
decision before it can be called deferred.

Tests are in `tests/unit/` unless the path says otherwise.

| ID | Requirement | Owner | Status | Evidence |
| -- | -- | -- | -- | -- |
| FR-001 | Dataset intake | E | Met | `test_datasets.py`, `test_workflow_harness.py::test_kaggle_ref_runs_end_to_end` |
| FR-002 | Input manifest | E | Met | `test_workflow_harness.py::test_manifest_hashes_the_input`, `tests/integration/test_smoke.py` |
| FR-003 | Schema validation | C, E | Met | `test_eda.py`, input-limit tests in `test_workflow_harness.py` |
| FR-004 | EDA | C | Met | `test_eda.py`, `test_report_lists_profiling_recommendations`, [sample report](sample-report.md) |
| FR-005 | Task framing | C | Met | `test_framing.py`, `test_ambiguous_target_asks_for_task_unless_given` |
| FR-006 | Candidate plan | A | Met | `test_plan_generator.py`, `test_live_planner.py` |
| FR-007 | Baselines | A, C | Met | `test_supervisors.py`, every run's results table |
| FR-008 | Plan review gate | A | Met | `test_supervisors.py`, ADR 0007 |
| FR-009 | Leakage-safe preprocessing | C | Met | `test_leakage_and_reproducibility.py` |
| FR-010 | Transformations | C | Met | `test_preprocessing.py`, `test_skewed_regression_target_is_fit_on_log1p` |
| FR-011 | Data split | C, E | Met | `test_final_rows_cannot_change_the_development_selection`, ADR 0006 |
| FR-012 | CV plan | C | Met | `test_modeling.py` |
| FR-013 | Fit and predict | C | Met | `test_modeling.py`, `tests/integration/test_ml_tools_pipeline.py` |
| FR-014 | Evaluation | C | Met | `test_metrics.py` |
| FR-015 | Model diagnostics | C | Partial | `test_diagnostics.py`. `diagnose` isn't shown in the report yet (Future work in PLAN.md) |
| FR-016 | Result review gate | A | Met | `test_outcome_gate.py`, `test_final_answer_gate.py` |
| FR-017 | Explicit state graph | B | Met | `test_workflow_graph.py`, `tests/integration/test_smoke.py` |
| FR-018 | Stateful memory | D | Met | `test_jsonl_memory.py`, transition events in `test_smoke.py` |
| FR-019 | Resume | B, D, E | Partial | A run paused at `ask_user` resumes with the answer on either runner (#85: `test_resume_with_the_target_completes`, `test_resumed_run_matches_a_fresh_run`, `test_workflow_graph.py`). Resume after a crash is deferred, approved by Tommy on 2026-12-08 (open question 10) |
| FR-020 | Compaction | D | Met | `test_compaction.py` (implemented; not triggered automatically) |
| FR-021 | Artifact bundle | E | Met | `test_evidence_binds_final_artifacts_and_records_metrics`, `test_rejected_run_keeps_evidence_and_artifact_digests` |
| FR-022 | User control | E | Partial | `--target`, `--task`, `--seed`, `--max-iterations`. No CLI overrides yet for excluded columns, split, metrics or budget |
| FR-023 | Failure handling | E | Met | Failure-class tests in `test_workflow_harness.py`, exit codes in `test_cli.py` |
| FR-024 | Reproducible report | E | Met | `report.md` sections, [sample report](sample-report.md) |
| NFR-001 | Reproducibility | C, E | Met | `test_runs_are_reproducible`, `test_graph_and_linear_runners_agree` |
| NFR-002 | Leakage prevention | C, E | Met | `test_leakage_and_reproducibility.py`, ADR 0006, `test_exact_duplicate_rows_are_dropped_before_the_split`. Related-row grouping is Future work |
| NFR-003 | Bounded autonomy | A, B | Met | `test_supervisors.py`, `test_workflow_graph.py` |
| NFR-004 | Execution isolation | C | Met | Estimator and parameter allow-lists in `test_modeling.py`; no generated code runs |
| NFR-005 | Auditability | D, E | Met | `evidence.json` and the JSONL log, ADR 0008 |
| NFR-006 | Data protection | E | Met | `tests/integration/test_no_secrets.py` |
| NFR-007 | Resilience | A, B | Met | Backoff tests in `test_live_planner.py`, bounded replans in `test_workflow_graph.py` |
| NFR-008 | Deterministic mode | All | Met | Runbook steps 2 to 5 run offline |
| NFR-009 | Performance bounds | C, E | Partial | Row, column, file-size, fold and combination limits (ADR 0007). No wall-clock or memory budget |
| NFR-010 | Portability | E | Met | CI on Windows and Ubuntu, `mise.toml` |
| NFR-011 | Maintainability | All | Met | mypy strict and ruff in `mise run check` |
| NFR-012 | Testability | All | Met | 498 offline tests, 95% line coverage |
| NFR-013 | Observability | D | Met | JSONL events keyed by `run_id` and `seq` |
| NFR-014 | Usability | E | Met | Independent walkthrough below: all 13 steps passed on a fresh Windows 11 clone (2026-12-08). Its two papercuts are fixed in the docs (#89) |
| NFR-015 | Dependency discipline | E | Met | `pyproject.toml` and `uv.lock`, pinned pre-commit hooks |
| NFR-016 | Documentation | All | Met | README worked example, component docs, ADRs 0001 to 0008 |

## Independent walkthrough

Done by a teammate who didn't build the harness, on a clean checkout. Fill in the
blanks and commit the result to this page.

- Tester: Spencer Purcell Date: 2026-12-08 Release commit: 3b9920c (v1.0.0)
- Platform: Windows 11 Pro (10.0.26300) `mise --version`: 2026.12.0 `uv --version`: 0.13.13
  `uv run python --version`: 3.12.16
- Steps 2, 3, 7, 8 and 13 were run on 3b9920c (v1.0.0). The rest were first run on
  e6f1b18, before the resume change (#85), and weren't repeated.

Steps 6 to 13 list only the flags. The full command is
`mise exec -- uv run python agent_cli.py <flags>`, for example
`mise exec -- uv run python agent_cli.py --dataset "my data/cars.csv" --target price`.

| # | What | Command | Exit code | Notes |
| -- | -- | -- | -- | -- |
| 1 | Setup | `mise run setup` | 0 | Fresh clone, mise installed with `winget install jdx.mise`. Installs Python 3.12.16, uv, deps and both hooks. After setup, bare `uv` isn't on PATH in PowerShell; later steps used `mise exec -- uv ...` (#89) |
| 2 | Checks | `mise run check` | 0 | 496 passed, 1 sklearn warning ("y_pred contains classes not in y_true") in 153.87s |
| 3 | Graph demo | `mise run demo-graph` | 0 | Run folder: `artifacts\a9503a430df242948cc63ecb5e9bda41`. `completed`; Ridge R² 0.914 vs baseline -1.118, matches the sample report |
| 4 | Verify a digest | Steps under "Acceptance runbook" | 0 | Match? Yes, `report.md` SHA-256 equals the value in `evidence.json` |
| 5 | No keys, offline | Rename `.env` away, repeat step 3 | 0 | No `.env` in a fresh clone, so step 3 already ran with no keys. Re-ran `mise run demo-graph` with the network disconnected: `completed`, same metrics |
| 6 | Path with spaces | Copy the fixture to `my data/cars.csv`, run with `--dataset "my data/cars.csv" --target price` | 0 | `completed`, same metrics as step 3 |
| 7 | Missing target | Run step 3's command without `--target` | 3 | Question shown? Yes: `needs_input`, "Which column is the target? Pass --target. Columns: ['year', 'mileage', 'engine_size', 'price', 'make', 'fuel']", then "to resume, rerun with the answer and --state-file artifacts\3fb8dcb9e7054288bf6c2407de8e6df0\scratchpad.json" |
| 8 | Existing run | Run with the same `--state-file` twice | 0, then 4 | Message clear? Yes: "Run 'run8' already exists under runs and isn't waiting for an answer, so it can't be resumed. Pick a new run folder or leave out --state-file." |
| 9 | Find the outputs | From the CLI output alone, open `report.md` and `execution_memory.jsonl` | 0 | The `artifacts:` line printed the folder; both files there, plus `evidence.json`, `manifest.json`, `summary.json`, `scratchpad.json` |
| 10 | Kaggle datasets | `--dataset mirichoi0218/insurance --target charges` | 0 | Outcome: `completed`; RandomForest R² 0.876 vs baseline -0.098 |
| 11 | | `--dataset blastchar/telco-customer-churn --target Churn` | 0 | Outcome: `completed`; LogisticRegression balanced accuracy 0.727, ROC AUC 0.841 vs baseline 0.500 / 0.500 (accuracy 0.806 vs 0.735) |
| 12 | | `--dataset abdulmalik1518/cars-datasets-2025 --target "Cars Prices"` | 1 | Expected: `rejected` by the outcome gate, with its reasons listed (#65). Got it: RandomForest R² -0.178 vs baseline -0.029, test R² below 0, and fold swing (std 0.17; folds 0.38, 0.74, 0.74) |
| 13 | Resume | After step 7, rerun the same command with `--target price` and the `--state-file` it printed | 0 | Same scores as step 3? Yes: run `3fb8dcb9…` resumed and `completed`; Ridge R² 0.914 vs baseline -1.118 |

Steps 10 to 12 need a Kaggle token in `.env`. Record what happened, including
rejections; those are results, not failures. Anything else unexpected goes into an
issue with the exact command.

## Demo script (about 10 minutes)

1. **Successful graph run.** `mise run demo-graph`. Open `report.md`: the split happens
   first, the plan passes its gate, and only the CV winner is scored on test. Verify one
   digest against `evidence.json`.
2. **Controlled clarification and resume.** Run the same command without `--target`. The
   run stops with exit code 3, asks which column to predict and prints the `--state-file`
   to resume with; nothing is fitted. Rerun with `--target price` and that `--state-file`:
   the run resumes from the question, goes back through the split, and gets the same
   scores as step 1.
3. **Planner comparison.** `mise run compare-planners`, then open `results.md`. Offline,
   the Gemini rows are listed as skipped instead of hidden.

Each student explains one design decision and the test or result behind it:

| Student | Decision | Evidence |
| -- | -- | -- |
| Bellarose (A) | Plans are checked by a deterministic gate before fitting, with bounded revisions; the planner comparison holds everything but the planner fixed | `test_supervisors.py`, `test_planner_comparison.py` |
| Isak (B) | The graph routes only on typed decisions, a final test result can never send the run back to planning, and a paused run resumes back through `ingest` so the split still comes first | `test_workflow_graph.py`, `test_graph_and_linear_runners_agree`, `test_resumed_run_matches_a_fresh_run` |
| Kyle (C) | Preprocessing is fit inside each CV fold, and search is bounded by an allow-list and a budget | `test_leakage_and_reproducibility.py`, `test_modeling.py` |
| Spencer (D) | The event log is append-only and snapshots are atomic, so a crash never leaves half-written state | `test_jsonl_memory.py`, `test_compaction.py` |
| Shawdy (E) | Every run writes evidence another person can verify, and secrets never reach it | `evidence.json`, `test_no_secrets.py` |

## Releases

- **v1.0.0** (2026-12-08): the release the walkthrough above was run against.
- **v1.0.1** (2026-12-08): exact duplicate rows are dropped before the split, after the
  mentor review showed copies on both sides of the split scoring R² 0.997 on noise (#88).
