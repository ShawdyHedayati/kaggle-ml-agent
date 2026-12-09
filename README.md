# kaggle-ml-agent

Headless, supervised agentic workflow that takes a tabular Kaggle dataset through
an explainable, reproducible scikit-learn pipeline. Deterministic Python owns the
data, training, and metrics. The LLM plans, explains, and critiques, but can never
fit a model, change data, or publish a result on its own.

CSUSM capstone, Fall 2026. Sponsor docs live in `docs/sponsor/`.

## Quickstart

Prereqs: [mise](https://mise.jdx.dev) and git. mise installs the right Python and uv for you.

```bash
git clone <repo-url> && cd kaggle-ml-agent
mise trust && mise install      # pinned Python + uv
mise run setup                  # deps + git hooks
cp .env.example .env            # add keys only if you use a hosted LLM
mise run check                  # lint + tests, should be green
mise run demo                   # offline run on the bundled fixture
```

On Windows PowerShell, `mise run` works right away but a bare `uv` isn't on your PATH.
Either prefix commands with `mise exec --` (for example
`mise exec -- uv run python agent_cli.py --help`), or run
`mise activate pwsh | Out-String | Invoke-Expression` once per terminal.

## Worked example

The bundled fixture is 60 synthetic cars with a `price` target. Offline, no keys needed:

```console
$ uv run python agent_cli.py --dataset tests/fixtures/cars_small.csv --target price
run <run_id>: completed
  task: regression on 'price'
  DummyRegressor (baseline): mae=6276.069, rmse=8076.235, r2=-1.118
  Ridge: mae=1261.310, rmse=1630.292, r2=0.914
  ...
  artifacts: artifacts/<run_id>
```

What happened, in order (every step is in `report.md` and the event log):

1. **Ingest:** the CSV is hashed (SHA-256) into `manifest.json`.
2. **Split first:** 48 development rows and 12 final test rows are fixed before any
   profiling, so the test rows never shape a decision (ADR 0006).
3. **Profile and frame:** `price` is numeric with 48 distinct values, so it's regression.
4. **Plan:** the offline planner proposes a `DummyRegressor` baseline and Ridge and
   RandomForest candidates, 3-fold `KFold`, scored on MAE first. The plan gate checks it
   against the real executor and the 10-combination budget (ADR 0007): 8 are used.
5. **Search:** each model is grid-searched on the development rows. Cross-validation
   picks Ridge.
6. **Final test, once:** only the baseline and Ridge are scored on the 12 held-out rows.
   Ridge reaches R² 0.91, against -1.12 for always guessing the average. The outcome gate
   accepts, and a final test result can never send the run back to the planner.
7. **Evidence:** `summary.json`, `report.md` and `evidence.json`, with digests you can
   check (ADR 0008).

If a run stops to ask for something (exit code 3, for example no `--target`), rerun the
same command with the answer and the `--state-file` it prints, and it resumes.

`mise run demo-datasets` runs the same pipeline on four more datasets, and
`mise run compare-planners` compares the rule-based and Gemini planners.

## Commands

| Command | What it does |
| -- | -- |
| `mise run setup` | Install dependencies and pre-commit hooks |
| `mise run lint` | Ruff lint, format check, mypy |
| `mise run fmt` | Auto-fix lint and formatting |
| `mise run test` | Offline unit + integration tests with coverage |
| `mise run demo` | Offline end-to-end demo |
| `mise run demo-graph` | Same demo through the graph runner (the acceptance run) |
| `mise run demo-datasets` | Same pipeline on five datasets, one line each |
| `mise run compare-planners` | Rule-based vs. Gemini planner on the same data and budget. Add `-- --live` to run Gemini. See [docs/planner-comparison.md](docs/planner-comparison.md). |
| `mise run check` | Everything CI runs. Run before every PR. |

CLI directly: `uv run agent_cli.py --dataset <path|owner/dataset> --target price`

## Run with Gemini

Put your [Gemini API key](https://ai.google.dev/gemini-api/docs/api-key) in the
repo's gitignored `.env` as `GEMINI_API_KEY`, then run this from the repo root.

```console
uv run python agent_cli.py --dataset tests/fixtures/cars_small.csv --target price --provider gemini
```

Gemini runs through Google's hosted API. It receives the dataset profile facts
used for planning, including column names. Training, evaluation, and the four
supervisor gates run locally.

The default, `gemini-flash-latest`, follows new Flash releases as Google updates
the alias. To keep the model fixed across runs, set `GEMINI_MODEL` in `.env` to
a specific model ID that supports structured output and is available to your
project. See [Google's Gemini model versions](https://ai.google.dev/gemini-api/docs/models#model-versions).

Add `--runner graph` to enable bounded replanning when the pre-evaluation plan gate
asks for a revision. A final outcome review is terminal and cannot replan from test
metrics.
Use `mise run demo` for an offline run.

## Run evidence

Every run writes a manifest, event log, state snapshot, summary, report, and
`evidence.json`. The evidence file records the input and dependency lock digests,
runtime and planner versions, effective settings, development and final metrics,
and SHA-256 hashes for finalized run artifacts. See the
[artifact verification guide](docs/components/cli-harness.md#artifacts-fr-021)
for the digest scope and a sample excerpt.

## Layout

```
src/kaggle_ml_agent/
  cli.py                  CLI entry point                    (E: Shawdy)
  agents/
    models.py             shared typed contracts             (B: Isak)
    workflow_graph.py     pydantic-graph state machine       (B: Isak)
    plan_generator.py     LLM + offline planner              (A: Bellarose)
    supervisors.py        4 supervisor gates                 (A: Bellarose)
    llm_models.py         plan / critique schemas            (A: Bellarose)
    prompts/              versioned prompt files             (A: Bellarose)
    workflow_harness.py   pipeline stages, runner, artifacts (E: Shawdy)
  datasets.py             local CSV / Kaggle resolution      (E: Shawdy)
  planner_comparison.py   rule-based vs. Gemini comparison   (A: Bellarose)
  ml_tools/
    eda.py                load, coerce, profile (EDA)        (C: Kyle)
    framing.py            regression vs classification       (C: Kyle)
    preprocessing.py      preprocessor + train/test split    (C: Kyle)
    modeling.py           baselines, bounded CV search       (C: Kyle)
    metrics.py            test-set metrics                   (C: Kyle)
    diagnostics.py        importances, FR-015 diagnostics    (C: Kyle)
    schemas.py            typed tool results                 (C: Kyle)
    registry.py           tool registration / extension pt   (C: Kyle)
  memory/
    repository.py         RunStore protocol                  (D: Spencer)
    jsonl_memory.py       JSONL RunStore implementation      (D: Spencer)
    node_registry.py      node serialization for snapshots   (D: Spencer)
    compaction.py         context compaction                 (D: Spencer)
    fingerprint.py        search cache for resume            (D: Spencer)
scripts/                  commit-message check, multi-dataset demo, HPC job scripts
tests/                    unit/, integration/, fixtures/
docs/                     plan, scope, process, architecture, ADRs, spikes, component docs
experiments/              scratch space for spikes (never imported by src/)
```

## Where to start

0. [docs/onboarding.md](docs/onboarding.md): first-day setup and your first PR
1. [docs/PLAN.md](docs/PLAN.md): plan of attack, ownership, milestones, and Future work
   ([docs/acceptance.md](docs/acceptance.md): runbook, requirements matrix, demo script)
2. [docs/scope.md](docs/scope.md): what's Must / Should / Could, and how we pivot ([change process](docs/process/change-management.md))
3. [CONTRIBUTING.md](CONTRIBUTING.md): branching, commits, PRs, reviews
4. [docs/standards/documentation.md](docs/standards/documentation.md): what must be documented
5. [docs/architecture.md](docs/architecture.md): how the pieces fit
6. [docs/hpc.md](docs/hpc.md): running on the CSUSM HPC
7. [AGENTS.md](AGENTS.md): rules for Claude / Codex working in this repo
