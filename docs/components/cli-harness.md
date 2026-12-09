# CLI, Kaggle Integration & Harness

- Owner: Area E (Shawdy)
- Status: Implemented for this term. The CLI runs the whole pipeline from a local CSV or a
  Kaggle dataset through the linear runner (default) or the graph runner, offline or with
  Gemini planning, and writes verifiable run evidence. A run that stopped to ask for
  `--target` or `--task` resumes when the same command is rerun with the answer.
  Resuming after a crash is not implemented.
- Requirements: proposal section 4 (mandatory flags), FR-002, FR-018, FR-019, FR-021, FR-022, FR-023,
  NFR-008, NFR-014

## Purpose
The CLI is the only way a user starts or resumes a run. It parses the sponsor-mandated
flags plus user overrides, works out where the run lives in the run store, and hands off
to the harness. The harness opens the run in the run store, records the input file,
runs the pipeline, and writes the artifact bundle.

Each stage in the graph's `NODE_ORDER` is a public function in `workflow_harness.py`
with the same name (`ingest`, `profile`, ..., `persist`). Each takes a `RunContext`,
reads what earlier stages left there, and writes its results back; the gate stages
return a `Decision`. The harness runs them two ways (`--runner`):

- **`linear`** (default): `STAGES` in order. Any gate that doesn't accept ends the run.
- **`graph`**: the pydantic-graph workflow, with the `RunContext` in `GraphDeps.run`.
  Each node calls its stage and routes on the `Decision` (#46); a revise replans,
  bounded by `--max-iterations` during plan review. A final outcome revise is terminal.
  When the graph pauses for `ask_user`, the question
  comes from the snapshot's pending node (`pending_question`), and the final snapshot
  keeps that pending node.

The CLI, the events and the artifacts are the same either way.

### Evaluation boundary

When `--target` is provided, the harness assigns row positions before profiling
features. Assignment uses target labels only for task-appropriate stratification,
the configured seed, and a fixed 80/20 split. Rows with missing targets are excluded;
positional membership remains unambiguous when DataFrame index labels repeat.
Feature profiling, numeric-text coercion rules, planner input, and target-transform
selection use development rows. Candidate selection uses development CV scores.
After that selection, the final evaluation is terminal evidence: an outcome other
than accept rejects the run and never invokes the planner again.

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
| `workflow_harness.run` | `(config, root, run_id=None, downloader=kaggle_download, runner="linear") -> RunResult` | One run, end to end, or the rest of a paused one (see Resuming a paused run). Raises `StageError` only if the run can't be started: it exists and isn't waiting for an answer, or a resume changes more than the answer. |
| `RunContext` | dataclass: `store`, `state`, `run_dir`, `cache`, `downloader`, `summary`, plus each stage's results (`df`, `profile`, `framing`, `plan`, `split`, `fitted`, `reports`, ...) | One run's working data. `enter(stage)`, `emit(kind, payload)`, `review(review)`. Holds things a JSON snapshot can't (DataFrames, fitted models). |
| Stage functions | `ingest`, `profile`, `frame_task`, `plan`, `prepare_and_search`, `evaluate`: `(ctx: RunContext) -> None`. `review_plan`, `review_result`, `persist`: `(ctx) -> Decision` | Names match `NODE_ORDER`. A stage never calls `enter`; the runner (or graph node) does. A stage run before its inputs exist raises `RuntimeError`. |
| `STAGES` | `tuple[tuple[str, Stage], ...]` | `NODE_ORDER` paired with each stage function. |
| `RunResult` | dataclass: `run_id`, `run_dir`, `status`, `summary`, `.exit_code` | `status` is `completed`, `rejected`, `needs_input` or `failed`. |
| `build_manifest` | `(path: Path, source: str) -> dict` | FR-002: file name, size, SHA-256. |
| `render_report` | `(summary: dict) -> str` | `report.md` text. |
| `datasets.resolve` | `(dataset: str, cache: Path, downloader=kaggle_download) -> ResolvedDataset` | `--dataset` to a local CSV, downloading from Kaggle if needed. |
| `datasets.parse_kaggle_ref` | `(dataset: str) -> KaggleRef \| None` | `owner/dataset`, `owner/dataset/file.csv`, or a kaggle.com dataset URL. |
| `datasets.kaggle_download` | `(ref: str, folder: Path) -> None` | Official Kaggle API, unzipped. |

## Inputs and outputs
- Builds `RunConfig` (from `agents/models.py`) from the flags and passes it to the harness.
- The harness builds Area A's `ProfileInput` from Area C's `DatasetProfile` /
  `TaskInference` with `profile_input_from` (ADR 0003), and Area C's `EvaluationReport`
  into Area A's `EvaluationInput` for the outcome gate.
- Every stage appends `Event`s through `RunStore` (kinds `transition`, `tool_call`,
  `review`, `metric`, `warning`, `artifact`), and the final `WorkflowState` is saved as
  the run's snapshot.
- `RunLocation.root` is what the harness passes to `JsonlRunStore(root)`;
  `RunLocation.run_id` is what it passes to `create_run`, or to `open_run` when the run
  is resumed.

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
| `<root>/<id>/scratchpad.json`, run exists and is paused at `ask_user` | `<root>` | `<id>` | `open_run(<id>)`, applies the answer, resumes (below) |
| `<root>/<id>/scratchpad.json`, run exists, anything else | `<root>` | `<id>` | Refuses (exit 4), nothing overwritten |

"Run exists" means the store has its event log, not that the snapshot exists. A run
that crashed after its first events but before its first snapshot is refused rather
than recreated under the same id.

### Resuming a paused run
When `frame_task` can't go on without `--target` or `--task`, the run ends with
`needs_input` (exit 3). The snapshot keeps an `ask_user` pending node with the question,
from either runner, and the console prints the `--state-file` to resume with. Rerun the
same command with that `--state-file` and the answer:

```
uv run agent_cli.py --dataset tests/fixtures/cars_small.csv --state-file artifacts/demo/scratchpad.json
uv run agent_cli.py --dataset tests/fixtures/cars_small.csv --state-file artifacts/demo/scratchpad.json --target price
```

`run` then:
1. checks that the run is paused at `ask_user` (`pending_question` finds a question and
   the snapshot has no outcome);
2. checks that `--dataset`, `--provider`, `--max-iterations` and `--seed` match the
   paused run and that `--target` or `--task` changes something;
3. copies `--target` and `--task` into the saved config, records the answer as a
   `decision` event and as `answer` in `summary.json`;
4. resumes on the `--runner` given: the graph through `resume_workflow`, the linear
   runner by entering `ask_user` and running `STAGES` again from `ingest`.

The log continues with the next sequence numbers. The snapshot, `summary.json`,
`report.md`, `manifest.json` and `evidence.json` are rewritten for the resumed run.
`stages` includes the first attempt:
`ingest, profile, frame_task, ask_user, ingest, profile, ...`. If the answer still
doesn't settle it, for example a target that also needs `--task`, the run pauses again
and can be resumed again. A pause in `ingest` (which CSV in a Kaggle dataset) saves no
pending node, because the answer is a different `--dataset`, so that is a new run.

The snapshot format (`{"run_id", "last_seq", "state", "pending"}`) is owned by
`JsonlRunStore`. The CLI never writes a bare `WorkflowState` anywhere.

### Stages
1. `ingest`: resolve `--dataset` to a local CSV (see below), load it trying UTF-8, then
   Windows-1252, then Latin-1, and write `manifest.json` (SHA-256, encoding, and the
   Kaggle ref when there is one). A non-UTF-8 file also gets a `warning` event.
2. `profile`: rows that are exact copies of an earlier row (every column equal) are
   dropped first and counted in the report, so a copy can't be in both training and the
   final test. Then `profile_dataset`. Numbers stored as text (`$161,000`, `963 hp`,
   `70-85 hp`) are converted with `coerce_numeric_columns`, then profiled again. The
   report lists each converted column with its unit, ranges, and anything that didn't
   parse, plus profiling's recommendations (for example a log target).
3. `frame_task`: `infer_task`. No `--target`, or an ambiguous target with no `--task`,
   stops the run with `needs_input` and says which flag to pass. A headless run can't
   ask, so the flag is the answer (FR-6.2), given by resuming the run (see above).
4. `plan`: Area A's deterministic planner (`--provider none`) or live Gemini planner
   (`--provider gemini`). A successful Gemini call records `planner_model` in
   `summary.json`.
5. `review_plan`: plan gate, then pre-execution gate. In the linear runner, a non-accept
   decision ends the run as `rejected`. The graph runner can send a revision back to
   the planner with the accumulated gate feedback.
6. `prepare_and_search`: `build_preprocessor` with the plan's options and exclusions,
   `split_data` with the validated seed and test size, then `search_and_fit` for the
   baseline and each candidate with the plan's folds, deterministic scoring and grid.
   Unsupported split/search methods, invalid or costly parameter options, and a run-wide
   grid over 10 combinations are rejected at the plan gate before fitting. A candidate
   Area C can't fit yet
   (for example LightGBM) is skipped with a warning and passed to the outcome gate as an
   error. The accepted feature exclusions appear in `split.feature_columns` and are
   applied to the fitted preprocessor. The report records the split, folds, search
   method, charged combinations, CV fits, refits, and started/succeeded searches. Failed
   search attempts are charged their full planned grid workload. A regression target
   with skew above `SKEW_WARNING` (1.0) and no value at or
   below -1 is fit on `log1p(target)` (`target_transform="log1p"`); metrics stay on the
   original scale. The choice is a `decision` event and `summary.json`'s
   `target_transform`.
7. `evaluate`: `evaluate` on the held-out test set after the selection is fixed.
8. `review_result`: outcome gate. Accept goes on, anything else ends `rejected`
   without another planner call.
9. `persist`: Area A's `offline_summary` writes the plain-language result, and the
   final answer gate checks every claim in it against the numbers. Accept gives
   `completed` and the summary goes at the top of `report.md`; anything else ends
   `rejected`.

### `--dataset`
| Value | What happens |
| -- | -- |
| An existing `.csv` path | Used as is. Checked first, so a local file never goes to Kaggle. |
| `owner/dataset` | Downloaded, checked, then unzipped to `<root>/datasets/owner/dataset/`. One CSV inside: used. Several: `needs_input`, listing them. |
| `owner/dataset/file.csv`, `owner/dataset/sub/file.csv` | Same download, then that CSV, by its path inside the dataset or by file name. The same name in two folders asks for the path (`needs_input`). |
| `https://www.kaggle.com/datasets/owner/dataset` | Same as `owner/dataset`. |
| A `.csv` path that doesn't exist | `input` failure; not sent to Kaggle. |
| `.` or `..` as owner or dataset | Not a Kaggle ref; `input` failure. |

A finished download gets a `.complete` marker and is reused, not downloaded again. A
folder without the marker (an interrupted download) is deleted and downloaded again.

The input envelope is 50 MB (50,000,000 bytes) per CSV, 50,000 data rows, and 500 columns. Local and
cached CSV byte sizes are checked before hashing or loading; a streaming CSV preflight
checks row and column counts before pandas materializes the frame. Kaggle archives are
downloaded as zip files, and the compressed and total expanded sizes are checked before
extraction. The Kaggle API has no download-byte limit, so the compressed transfer itself
cannot be stopped at the limit; an oversized archive is rejected before extraction.
`summary.json` and `report.md` include the accepted split and budget accounting.

Credentials: the Kaggle API finds them itself, from `kaggle auth login`,
`~/.kaggle/access_token`, `KAGGLE_API_TOKEN`, the older `~/.kaggle/kaggle.json`, or
`KAGGLE_USERNAME` / `KAGGLE_KEY`. The CLI loads a local `.env` first (without
overriding variables that are already set), so those can live there too. The token
never goes into events, the manifest, or the report. Kaggle is imported only when a ref
is used. Kaggle 2.x exits the process when there are no credentials; the harness turns
that into a `configuration` failure with a report, not a crash.

### Artifacts (FR-021)
```
<root>/<run_id>/
    execution_memory.jsonl   events (Area D)
    scratchpad.json          final snapshot (Area D)
    manifest.json            input file, size, SHA-256 (FR-002)
    summary.json             input, profile, task, plan, results, gate reviews, status
    report.md                the same, for people
    evidence.json            versions, effective plan, metrics, and artifact digests
```
`summary.json`, `report.md`, and `evidence.json` are written for every outcome,
including failures. `evidence.json` records the installed project version, Python
version, `uv.lock` digest when available, input digest, seed and effective split,
effective plan and execution, development CV metrics, final test metrics, requested
planner model, and hashes for `manifest.json`, `summary.json`, `report.md`, and
`scratchpad.json` that exist. The provider's resolved model version is recorded when
the provider exposes it; otherwise it is explicitly `unavailable`.

The evidence file does not hash itself or `execution_memory.jsonl`: the event log is
append-only and records the evidence file's digest in its final artifact event.
Verify a bound file by recomputing SHA-256 and comparing it with `evidence.json`'s
`artifacts` entry. A redacted excerpt is:

```json
{
  "schema_version": 1,
  "code_version": "1.0.1",
  "dependency_lock_sha256": "<sha256>",
  "input_sha256": "<sha256>",
  "planner": {
    "provider": "none",
    "requested_model": null,
    "resolved_model_version": "unavailable"
  },
  "artifacts": {
    "manifest.json": "<sha256>",
    "summary.json": "<sha256>",
    "report.md": "<sha256>",
    "scratchpad.json": "<sha256>"
  }
}
```

The manifest, summary, evidence file, and report are written through same-directory
temporary files and atomically replaced. The snapshot uses the run store's atomic
writer, and the event log remains append-only. Unexpected internal errors record the
exception class and stage without copying exception text into summaries, reports, or
events; this prevents provider or library errors from echoing credentials or private
values into run output.

### Exit codes and failure classes (FR-023)
| Status | Exit code | When |
| -- | -- | -- |
| `completed` | 0 | All gates accepted |
| `rejected` | 1 | A gate didn't accept; `report.md` has its evidence |
| `needs_input` | 3 | Missing `--target`, or `--task` needed to confirm |
| `failed` | 4 | `failure_class` in `summary.json` says who has to act |

| `failure_class` | Meaning |
| -- | -- |
| `input` | The data or `--dataset` (missing file, unreadable CSV, unknown Kaggle dataset, unusable target) |
| `configuration` | The setup or flags (missing credentials, unavailable Gemini model, unsupported provider, run already exists) |
| `model` | Gemini could not return a valid plan, or the baseline couldn't be fitted |
| `internal` | Anything unexpected; the report and event record the stage and exception class without exception text |

## Failure modes
| What goes wrong | How it is detected | What the caller sees |
| -- | -- | -- |
| `--state-file` not named `scratchpad.json` | `parse_state_file` | Usage error, exit code 2, with an example path |
| `--state-file` with no run folder (`scratchpad.json`, `./scratchpad.json`, `x/../scratchpad.json`) | `parse_state_file` | Usage error, exit code 2 |
| Missing `--dataset` | argparse | Usage error, exit code 2 |
| `--state-file` names a run that exists and isn't paused at `ask_user` | harness | `error: ... already exists ... can't be resumed`, exit code 4, nothing overwritten |
| Resume with no answer (no new `--target` or `--task`) | harness | `error: The run is waiting for an answer: <question>`, exit code 4, run stays paused |
| Resume with a different `--dataset`, `--provider`, `--max-iterations` or `--seed` | harness | `error: ... Different: <flags>`, exit code 4, run stays paused |
| Anything else during the run | harness | Status and `failure_class` in the summary, exit code from the table above |

## Configuration
| Flag | Default | Notes |
| -- | -- | -- |
| `--dataset` | required | Local CSV, Kaggle ref, or Kaggle dataset URL (see above) |
| `--state-file` | omitted (new run under `artifacts/`) | `<root>/<run_id>/scratchpad.json`; an existing run there is resumed if it is paused at `ask_user` |
| `--provider` | `none` | `none` runs offline; `gemini` uses the hosted Gemini API. |
| `--max-iterations` | `3` | Self-critique loop cap (the linear runner doesn't loop yet) |
| `--target` | none | FR-022 override |
| `--task` | none | `regression` or `classification` |
| `--seed` | `42` | NFR-004 |
| `--runner` | `linear` | `linear` or `graph` (see Purpose) |

Set `GEMINI_API_KEY` for `--provider gemini`. Leave `GEMINI_MODEL` blank to follow
Google's `gemini-flash-latest` alias or set a specific model ID to pin the version.
The CLI loads `.env` from the working directory or a parent, and existing
environment variables take precedence. The CLI flag selects the provider.
See the [Gemini quickstart](../../README.md#run-with-gemini) for an example.

## Tests
`tests/unit/test_cli.py` proves:
- the mandatory flags parse and `--dataset` is required
- `--state-file` maps to the right store root and run id, and omitting it means a new run
- malformed `--state-file` values are usage errors (exit 2)
- `main` runs offline on the fixture, returns 3 when `--target` is missing and prints
  the `--state-file` to resume with, resumes that run to exit 0 with `--target`, and
  refuses to reuse a finished run
- both runners complete with a mocked Gemini response, the graph sends gate feedback
  on a revision, and a missing Gemini key gives a configuration error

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
- resume: a pause on either runner saves the question as the `ask_user` pending node;
  `--target` resumes it to `completed` with the answer recorded, continuous sequence
  numbers, and no pending node left; both runners give the same resumed summary, and it
  matches a fresh run with `--target`; `--task` answers an ambiguous target; no answer,
  or a changed `--seed` / `--max-iterations`, is refused and the run stays paused; an
  answer that doesn't settle it pauses again; a Kaggle file question can't be resumed

`tests/unit/test_datasets.py` proves (with a fake downloader, no network): ref and URL
parsing, local files win and missing `.csv` paths never reach Kaggle, a download is
reused from the cache, several CSVs ask the user to pick, picking by name or subfolder,
and each download error keeps its failure class. `test_workflow_harness.py` runs a Kaggle
ref end to end with the fake downloader.

`tests/integration/test_smoke.py` runs the CLI end to end on the fixture (NFR-008), and
through the graph runner checks every node's transition event, the input manifest and
the `evidence.json` digests, plus the missing-target pause (exit code 3 with the
question saved). `mise run demo-graph` is the same graph run by hand.

`tests/integration/test_no_secrets.py` (NFR-006, #24) sets fake Gemini and Kaggle keys,
then checks that no file in the run folder contains them after an offline run, after a
planner error whose message carries the key, and after a Gemini HTTP error whose body
carries it.

`mise run demo-datasets` (`scripts/demo_datasets.py`) runs the car fixture and four
scikit-learn datasets offline and prints one line each.

## Known limitations
- Splits are random rows (stratified for classification). Exact duplicate rows are
  dropped, but rows that are related without being identical, such as several visits by
  one patient, can still land on both sides. There is no group column or time-based
  split yet (Future work in `docs/PLAN.md`).
- Secrets (NFR-006, owned by Area E): keys are read only from the environment when a
  provider client is built, never put in `RunConfig`, `WorkflowState`, events or
  prompts, and unexpected errors are logged by class and stage only (ADR 0008). There
  is no redacting store wrapper, so a future stage that copies an exception message
  or raw provider text into an event could leak it. `test_no_secrets.py` guards the
  current paths.
- `--runner graph` is not the default.
  The parity test in `test_workflow_harness.py` checks both runners agree on
  `cars_small.csv`.
- Only a pause at `ask_user` resumes. A crashed or finished run is refused.
- Kaggle competitions (`kaggle.com/competitions/...`) aren't supported, only datasets.
- The cache doesn't notice a newer version of a Kaggle dataset; delete
  `<root>/datasets/owner/dataset/` to download again.
- The Kaggle API transfer itself has no byte cap; the completed archive is rejected
  before extraction if it exceeds the cache or expanded-size limit.
- The real Kaggle download is not tested in CI, because CI has no token or network.
- The CLI returns a configuration error for `ollama`, `anthropic`, and `litellm`.
- `RunConfig.state_file` in `agents/models.py` still defaults to the old
  `artifacts/scratchpad.json` and is not used by the CLI. Raised with Area B.
- Resume checks that `--dataset` is the same string as the paused run's, not that the
  file's SHA-256 is unchanged. The file is read again, and `manifest.json` records the
  digest of what the resumed run used.
- The fingerprint cache (`memory/fingerprint.py`) isn't used on resume. A paused run
  never got as far as the search, so there's nothing to reuse.
- The final summary is Area A's fixed-rule one; no live, model-written summary yet.

## Changelog
- 2026-12-08: package version set to 1.0.1 to match the release tag
- 2026-12-08: exact duplicate rows are dropped before the split and reported, after the
  mentor review showed copies on both sides scoring R² 0.997 on noise
- 2026-12-08: resume a run paused for `--target` or `--task` by rerunning with the same
  `--state-file` and the answer, on either runner; the console prints the path to use
- 2026-12-08: graph-runner acceptance tests, `mise run demo-graph`, and `--state-file`,
  `--target` and `--max-iterations` help that matches behavior
- 2026-12-07: status updated for the docs freeze
- 2026-12-07: NFR-006 no-secrets test and ownership note (#24)
- 2026-11-26: assign rows before feature profiling; development CV locks the final
  winner, and final evaluation cannot trigger another plan (ADR 0006)
- 2026-11-27: apply validated feature exclusions and record effective split and
  run-wide search charges; enforce CSV and Kaggle archive limits (ADR 0007)
- 2026-09-29: scaffold created
- 2026-10-28: `--state-file` now names a run in the store (`<root>/<run_id>/scratchpad.json`) instead of a bare `WorkflowState` file; default changed to "new run"; component doc filled in
- 2026-11-17: harness with a linear runner, input manifest, `summary.json` / `report.md`,
  exit codes and failure classes; `mise run demo` starts a new run each time;
  `mise run demo-datasets`; `persist` runs the final answer gate on Area A's offline summary
- 2026-11-18: skewed regression targets are fit on `log1p` (uses Area C's
  `target_transform`, PR #59)
- 2026-11-17: `--dataset` takes Kaggle refs and URLs, downloaded once and cached; CSVs
  that aren't UTF-8 (Windows-1252, Latin-1) are read and the encoding is recorded; the
  report lists numbers read from text
- 2026-11-17: stages are public functions on a `RunContext`; `--runner linear|graph`;
  `GraphDeps.run` carries the context to the graph (#46 prep)
- 2026-11-21: the graph's nodes call the stages (#46); a graph pause reports the real
  question and the final snapshot keeps the pending `ask_user` node
- 2026-11-18: review on #45: missing Kaggle credentials are a `configuration` failure
  instead of exiting; `.env` is loaded; downloads are complete-or-redone; CSVs can be
  picked by path; `.`/`..` refs rejected
- 2026-11-23: review on #45: Kaggle URLs with `.` or `..` segments aren't refs, and
  `resolve` never deletes a folder outside the dataset cache
- 2026-11-23: `report.md` says when the target was fit on `log1p`
- 2026-11-30: add `evidence.json` with run provenance and finalized artifact digests (ADR 0008)
- 2026-11-30: atomically replace text artifacts and redact unexpected exception text
  from run output
