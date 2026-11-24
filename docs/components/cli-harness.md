# CLI, Kaggle Integration & Harness

- Owner: Area E (Shawdy)
- Status: Partially implemented. The CLI runs the whole offline pipeline through a linear
  runner in the harness. Kaggle download, resume, and the graph runner are not implemented.
- Requirements: proposal section 4 (mandatory flags), FR-002, FR-018, FR-019, FR-021, FR-022, FR-023,
  NFR-008, NFR-014

## Purpose
The CLI is the only way a user starts or resumes a run. It parses the sponsor-mandated
flags plus user overrides, works out where the run lives in the run store, and hands off
to the harness. The harness opens the run in the run store, records the input file,
runs the pipeline, and writes the artifact bundle.

For now the harness runs the pipeline with a **linear runner**: the same stages as the
graph (`NODE_ORDER`), called in order. It is a stopgap so the deterministic pipeline
runs end to end while the graph's nodes are still stubs. Each stage is its own function
in `workflow_harness.py`, so a graph node can call the same code, and switching the
harness to `run_workflow` doesn't change the CLI, the events, or the artifacts.

It does not:
- read or write `scratchpad.json` itself: the run store owns the file and its format
  (see [memory.md](memory.md))
- decide graph routing or resume points: that is `resume_workflow` (Area B)
- generate run ids: the store's `create_run` does

## Public interface
| Function / class | Signature | Notes |
| -- | -- | -- |
| `main` | `(argv: Sequence[str] \| None = None) -> int` | Entry point (`kaggle-ml-agent`, `agent_cli.py`). Runs the harness, prints a short summary, returns the exit code below. |
| `build_parser` | `() -> ArgumentParser` | Flags below. |
| `parse_state_file` | `(value: str) -> Path` | argparse `type` for `--state-file`. Rejects paths not shaped `<root>/<run_id>/scratchpad.json`. |
| `run_location` | `(state_file: Path \| None) -> RunLocation` | Maps the flag to store root + run id. |
| `RunLocation` | `NamedTuple(root: Path, run_id: str \| None)` | `run_id=None` means a new run. `.snapshot_path` gives the file path, or `None`. |
| `workflow_harness.run` | `(config: RunConfig, root: Path, run_id: str \| None = None) -> RunResult` | One run, end to end. Raises `StageError` only if the run can't be created. |
| `RunResult` | dataclass: `run_id`, `run_dir`, `status`, `summary`, `.exit_code` | `status` is `completed`, `rejected`, `needs_input` or `failed`. |
| `build_manifest` | `(path: Path, source: str) -> dict` | FR-002: file name, size, SHA-256. |
| `render_report` | `(summary: dict) -> str` | `report.md` text. |

## Inputs and outputs
- Builds `RunConfig` (from `agents/models.py`) from the flags and passes it to the harness.
- The harness builds Area A's `ProfileInput` from Area C's `DatasetProfile` /
  `TaskInference` with `profile_input_from` (ADR 0003), and Area C's `EvaluationReport`
  into Area A's `EvaluationInput` for the outcome gate.
- Every stage appends `Event`s through `RunStore` (kinds `transition`, `tool_call`,
  `review`, `metric`, `warning`, `artifact`), and the final `WorkflowState` is saved as
  the run's snapshot.
- `RunLocation.root` is what the harness passes to `JsonlRunStore(root)`;
  `RunLocation.run_id` is what it passes to `create_run` / `resume_workflow`.

## Behavior
`--state-file` names a run, not a free-standing file. The store keeps each run in one
folder, so the flag must point at that run's snapshot:

```
--state-file artifacts/demo/scratchpad.json
             └─root──┘ └run_id┘
```

| `--state-file` | Store root | Run id | Harness does |
| -- | -- | -- | -- |
| omitted | `artifacts` | `None` | `create_run()` (store picks the id), then runs |
| `<root>/<id>/scratchpad.json`, run does not exist | `<root>` | `<id>` | `create_run(<id>)`, then runs |
| `<root>/<id>/scratchpad.json`, run exists in store | `<root>` | `<id>` | Refuses (exit 4) until resume exists; planned: `resume_workflow(<id>)` |

"Run exists" means the store has its event log, not that the snapshot exists: a run can
crash after its first events but before its first snapshot, and it should still resume
under the same id rather than be recreated.

The snapshot format (`{"run_id", "last_seq", "state", "pending"}`) is owned by
`JsonlRunStore`. The CLI never writes a bare `WorkflowState` anywhere.

### Linear runner
1. `ingest`: resolve `--dataset` to a local CSV, write `manifest.json` (SHA-256), load it.
2. `profile`: `profile_dataset`. Numbers stored as text (`$161,000`) are converted with
   `coerce_numeric_columns`, then profiled again.
3. `frame_task`: `infer_task`. No `--target`, or an ambiguous target with no `--task`,
   stops the run with `needs_input` and says which flag to pass. A headless run can't
   ask, so the flag is the answer (FR-6.2).
4. `plan`: Area A's `generate_plan` (offline with `--provider none`).
5. `review_plan`: plan gate, then pre-execution gate. The offline planner returns the
   same plan every time, so anything but accept ends the run `rejected` with the gate's
   evidence instead of looping.
6. `prepare_and_search`: `build_preprocessor` with the plan's options, `split_data` with
   the plan's seed and test size, then `search_and_fit` for the baseline and each
   candidate with the plan's folds, scoring and grid. A candidate Area C can't fit yet
   (for example LightGBM) is skipped with a warning and passed to the outcome gate as an
   error. A regression target with skew above `SKEW_WARNING` (1.0) and no value at or
   below -1 is fit on `log1p(target)` (`target_transform="log1p"`); metrics stay on the
   original scale. The choice is a `decision` event and `summary.json`'s
   `target_transform`.
7. `evaluate`: `evaluate` on the test set for every fitted model.
8. `review_result`: outcome gate. Accept goes on, anything else ends `rejected`.
9. `persist`: Area A's `offline_summary` writes the plain-language result, and the
   final answer gate checks every claim in it against the numbers. Accept gives
   `completed` and the summary goes at the top of `report.md`; anything else ends
   `rejected`.

### Artifacts (FR-021)
```
<root>/<run_id>/
    execution_memory.jsonl   events (Area D)
    scratchpad.json          final snapshot (Area D)
    manifest.json            input file, size, SHA-256 (FR-002)
    summary.json             input, profile, task, plan, results, gate reviews, status
    report.md                the same, for people
```
`summary.json` and `report.md` are written for every outcome, including failures.

### Exit codes and failure classes (FR-023)
| Status | Exit code | When |
| -- | -- | -- |
| `completed` | 0 | All gates accepted |
| `rejected` | 1 | A gate didn't accept; `report.md` has its evidence |
| `needs_input` | 3 | Missing `--target`, or `--task` needed to confirm |
| `failed` | 4 | `failure_class` in `summary.json` says who has to act |

| `failure_class` | Meaning |
| -- | -- |
| `input` | The data or `--dataset` (missing file, unreadable CSV, unusable target) |
| `configuration` | The flags (live provider not wired, run already exists) |
| `model` | The baseline couldn't be fitted |
| `internal` | Anything unexpected; a bug for us |

## Failure modes
| What goes wrong | How it is detected | What the caller sees |
| -- | -- | -- |
| `--state-file` not named `scratchpad.json` | `parse_state_file` | Usage error, exit code 2, with an example path |
| `--state-file` with no run folder (`scratchpad.json`, `./scratchpad.json`, `x/../scratchpad.json`) | `parse_state_file` | Usage error, exit code 2 |
| Missing `--dataset` | argparse | Usage error, exit code 2 |
| `--state-file` names a run that already exists | harness | `error: ... already exists`, exit code 4, nothing overwritten |
| Anything else during the run | harness | Status and `failure_class` in the summary, exit code from the table above |

## Configuration
| Flag | Default | Notes |
| -- | -- | -- |
| `--dataset` | required | Local CSV for now; Kaggle refs and URLs are not supported yet |
| `--state-file` | omitted (new run under `artifacts/`) | `<root>/<run_id>/scratchpad.json` |
| `--provider` | `none` | `none`, `ollama`, `gemini`, `anthropic`, `litellm`. Only `none` runs from the CLI so far. |
| `--max-iterations` | `3` | Self-critique loop cap (the linear runner doesn't loop yet) |
| `--target` | none | FR-022 override |
| `--task` | none | `regression` or `classification` |
| `--seed` | `42` | NFR-004 |

## Tests
`tests/unit/test_cli.py` proves:
- the mandatory flags parse and `--dataset` is required
- `--state-file` maps to the right store root and run id, and omitting it means a new run
- malformed `--state-file` values are usage errors (exit 2)
- `main` runs offline on the fixture, returns 3 when `--target` is missing, and refuses
  to reuse an existing run

`tests/unit/test_workflow_harness.py` proves:
- the fixture completes, visits every stage in `NODE_ORDER` order, and writes every
  artifact, with the checked final summary in `report.md`; the manifest hash matches
- events and the final snapshot go through `JsonlRunStore`, with all four gate reviews
- on imbalanced classes the final summary leads with F1, not accuracy
- classification with text and bool features, and a target stored as `$` text, work
- missing or ambiguous targets give `needs_input`; `--task` resolves the ambiguity
- a target that is pure noise is rejected by the outcome gate
- input, configuration and unexpected errors each give the right `failure_class`
- two runs on the same input give the same results

`tests/integration/test_smoke.py` runs the CLI end to end on the fixture (NFR-008).

`mise run demo-datasets` (`scripts/demo_datasets.py`) runs the car fixture and four
scikit-learn datasets offline and prints one line each.

## Known limitations
- Linear runner, not the graph. Switching to `run_workflow` waits on the graph's nodes
  calling the real tools (Area B).
- No resume: an existing run is refused rather than resumed.
- Kaggle refs and URLs in `--dataset` are not supported yet.
- Live providers aren't wired: `--provider` other than `none` fails as a configuration
  error.
- No revise loop: the offline planner can't change its plan, so a revise ends the run.
- `RunConfig.state_file` in `agents/models.py` still defaults to the old
  `artifacts/scratchpad.json` and is not used by the CLI. Raised with Area B.
- Resuming still requires `--dataset`. Checking that it matches the original run's
  input digest (FR-019) belongs in the harness.
- The final summary is Area A's fixed-rule one; no live, model-written summary yet.

## Changelog
- 2026-09-29: scaffold created
- 2026-10-28: `--state-file` now names a run in the store (`<root>/<run_id>/scratchpad.json`) instead of a bare `WorkflowState` file; default changed to "new run"; component doc filled in
- 2026-11-17: harness with a linear runner, input manifest, `summary.json` / `report.md`,
  exit codes and failure classes; `mise run demo` starts a new run each time;
  `mise run demo-datasets`; `persist` runs the final answer gate on Area A's offline summary
- 2026-11-18: skewed regression targets are fit on `log1p` (uses Area C's
  `target_transform`, PR #59)
- 2026-11-23: `report.md` says when the target was fit on `log1p`
