# Spike 0001: Sprint 0 feasibility (shared)

One shared doc for Sprint 0 spikes. **Each owner adds their own section** using the
headings below. Real results only: commands run, versions, numbers, what broke.

- Started: 2026-10-13
- Status: In progress

---

## Area A: LLM access and structured output (Bellarose)

- Issue: #3
- Date: 2026-10-14
- Timebox: Sprint 0

### Questions
- Which LLMs can we actually reach? (Ollama locally, sponsor key, HPC)
- Can a small model return a valid typed plan reliably (how many out of 10)?
- Can a small local model return structured output we can rely on, and is what it
  returns any good?

### What we tried
- Models: `llama3.1:8b` and `qwen2.5:7b`, 4-bit, run locally through Ollama.
- 20 plans generated per model.
- Compared two pydantic-ai output modes: tool calling and `NativeOutput`.
- Gave the model a plan seeded with five deliberate errors and asked it to review it.

### Results
All figures below are for `llama3.1:8b`. `qwen2.5:7b` was also run; its numbers are
not reported here.

- Tool calling gave 3 of 20 parseable plans. `NativeOutput` gave 20 of 20 and was
  roughly twice as fast.
- The important result: of the 20 plans that parsed, 15 chose plain `KFold` on a
  classification target where only 11% of rows were positive. All 15 were
  schema-valid.
- The model approved the plan seeded with five deliberate errors.

### Recommendation
A schema checks the shape of an answer, not its quality, and the model cannot
reliably review its own output.

This is why every supervisor gate runs deterministic Python checks before the LLM
critique, and why a failed deterministic check cannot be overturned by the critique.

Gate rule from this spike: the stratification check in `review_plan`, which fires
when the task is classification and the minority class is under 20% of rows.

---

## Area B: pydantic-graph basics (Isak)

### Questions
- 3-node graph with a retry and pause/resume: does it work and how is state passed?

### What we tried
- Generating the simple graph workflow so that the agent can pause and resume, then the user can respond to the agent to answer questions like what data to analyze etc.
- This experiment is recorded in 1B-pydantic-graph-hello.py

### Results
- A 4-node graph with routing driven by return type hints.
- The retry is bounded by a counter on the state.
- Pause/resume works across processes using a manual JSON snapshot of the state plus the next node’s name and data.
- Tested with pydantic-graph 2.56.0 and Python 3.12.15
- Run uv run python experiments/1B-pydantic-graph-hello.py to pause (writes spike_snapshot.json), then uv run python experiments/1B-pydantic-graph-hello.py --answer price to resume in a new process
- Resuming needs a workaround: the run has to step once before override_next can redirect it to the saved node
- Risk: GraphTaskRequest and override_next are internal pydantic-graph APIs and could break on upgrade

### Recommendation
- Use WorkflowState as the graph state. Make every node a dataclass with JSON-friendly fields so Spencer’s node_registry can restore it from a name plus a dict. Use graph.iter() in the harness so you can snapshot after every step, and put separate retry counters in models.py

---

## Area C: Dataset and pipeline runtime (Kyle)

### Questions
- Which car dataset? Does a plain sklearn pipeline finish under 3 minutes on a laptop?

### Dataset
The approved dataset is `all_ultimate_cars.csv`, the "Ultimate Cars" file from the
course model-fitting homework. It is not committed; each person keeps a copy at
`data/all_ultimate_cars.csv`.

| Property | Value |
| -- | -- |
| Source | Course homework file (Kaggle source URL: not recorded yet) |
| SHA-256 | `bed0763aeebba6850e2c07e1ae6f2d8c7ccb87f1aaf4698d5aba48f29fd09de7` |
| Size | 118 KB, 1306 rows, 14 columns |
| Target | `Avg_Cost` (regression) |
| Numeric | `Torque_Nm, min_seats, max_seats, Max_KmH, kwh, HorsePower, cc, 0_100_KmH_in_S` |
| Categorical | `Make` (31), `Fuel` (7), `Engine` (368), `Country` (3) |
| Identifier | `Model` (1194 unique in 1306 rows), dropped |

Data quality findings that the ML tools must handle:
- The file starts with a UTF-8 BOM. Read it with `encoding="utf-8-sig"` or the first
  column is named `﻿Make`.
- `Avg_Cost` is a string like `$161000`. It parses to a number after stripping `$`,
  `,` and whitespace. One row has no target and is dropped.
- The target is heavily skewed: median 42,500, max 18,000,000, skew 17.25
  (1.60 after `log1p`).
- Missing values: `kwh` 1193 (not applicable for non-electric cars), `cc` 122,
  `HorsePower` 33, `0_100_KmH_in_S` 7, `Torque_Nm` 1. No duplicate rows.
- `Engine` is free text with 368 levels. One-hot encoding it works but is wide.

### What we tried
- Script: [`experiments/8-area-c-pipeline-timing.py`](../../experiments/8-area-c-pipeline-timing.py).
  Rerun with:
  ```bash
  uv run python experiments/8-area-c-pipeline-timing.py
  uv run python experiments/8-area-c-pipeline-timing.py --dataset data/all_ultimate_cars.csv \
      --target Avg_Cost --drop Model [--log-target]
  ```
- Pipeline: `ColumnTransformer` (numeric: median impute + `StandardScaler`;
  categorical: most-frequent impute + `OneHotEncoder(handle_unknown="ignore")`),
  80/20 `train_test_split(random_state=42)`, 3-fold shuffled `KFold(random_state=42)`
  on train, then fit and score on test.
- Models: `DummyRegressor`, `Ridge()`, `RandomForestRegressor(n_estimators=200, random_state=42)`.
  Then a worst-case search: `GridSearchCV` over 10 random forest combos x 3 folds on
  the full preprocessing + estimator pipeline.
- `--log-target` wraps the pipeline in `TransformedTargetRegressor(log1p, expm1)`, so
  it fits on `log1p(y)` but predicts and scores in dollars.
- Environment: Python 3.12.15 (mise pin), scikit-learn 1.9.1, pandas 3.0.6,
  macOS arm64 laptop.

### Results
Runtime, car dataset:

| Step | Wall time |
| -- | -- |
| Load + parse | 0.01 s |
| Dummy + Ridge + random forest (CV + fit + predict) | 1.04 s |
| `GridSearchCV`, 10 combos x 3 folds | 4.47 s |
| Whole script (`time -p`) | 6.62 s |

Car dataset, raw target (`Avg_Cost` in dollars):

| Model | CV MAE | CV R² (mean ± std) | Test MAE | Test RMSE | Test R² |
| -- | -- | -- | -- | -- | -- |
| Dummy (mean) | 174,479 | -0.000 ± 0.000 | 118,274 | 224,586 | -0.068 |
| Ridge | 118,343 | 0.569 ± 0.053 | 81,774 | 211,750 | 0.051 |
| Random forest | 63,703 | 0.519 ± 0.112 | 43,047 | 329,852 | -1.303 |

Car dataset, `--log-target` (scored in dollars):

| Model | CV MAE | CV R² (mean ± std) | Test MAE | Test RMSE | Test R² |
| -- | -- | -- | -- | -- | -- |
| Dummy (mean) | 117,551 | -0.019 ± 0.008 | 59,524 | 220,520 | -0.030 |
| Ridge | 66,184 | 0.125 ± 0.515 | 24,678 | 108,494 | 0.751 |
| Random forest | 61,940 | 0.539 ± 0.127 | 27,674 | 187,657 | 0.254 |

Fixture (`tests/fixtures/cars_small.csv`, 60 rows, target `price`): all three models
in 0.50 s, grid search in 2.54 s. Ridge test R² 0.895, random forest 0.607,
Dummy -1.118.

What the numbers show:
- Runtime is not a risk. The full search budget runs in under 5 s on the car dataset.
- A few extreme prices dominate RMSE and R². The test set's top prices are
  3,000,000, 1,100,000, 1,100,000 and 545,000. Without the top 5 test rows, the
  log-target random forest scores R² 0.924 (MAE 8,794).
- Fitting on `log1p(Avg_Cost)` moved Ridge test R² from 0.051 to 0.751 with no other
  change.
- CV R² varies a lot between folds (Ridge ±0.515 with the log target), because a
  fold's score depends on which expensive cars land in it. One 80/20 split is not
  enough to rank models on this dataset; report fold spread with every score.

### Recommendation
- Use `all_ultimate_cars.csv` as the car dataset, target `Avg_Cost`, drop `Model`.
- Keep the planned search budget (<= 10 combos, 3-fold CV). Runtime has a lot of headroom.
- `profile_dataset` should detect currency strings and the BOM, flag identifier-like
  columns (`Model`), and flag target skew. These are Sprint 1 Area C work (issue #9).
- Log-transforming the target is the clearest path to the sponsor's R² improvement
  milestone. It is listed under Could in `docs/scope.md` (Sprint 3 in `PLAN.md`), so
  it is not part of Sprint 1. Raise at sprint review whether to move it up.
- Open: record the Kaggle source URL and license for the manifest (FR-002, with Area E).

---

## Area D: Snapshots and JSONL (Spencer)

### Questions
- What does a JSONL log for one run look like, and how many tokens is it?
- What was needed to make snapshot save/restore work (node serialization)?

### What we tried
- `experiments/1D-fake-jsonl-run.py`: a standard-library script that writes a fake run
  of 8 events to `execution_memory.jsonl`, one JSON object per line. Each event has the
  same fields as `Event` in `agents/models.py`: `schema_version`, `run_id`, `ts`,
  `stage`, `kind`, `payload`.
- Every stage from `ingest` to `persist` once, one model, plan and result accepted first try, no retries. Payload values are made up.
- Tokens estimated as characters ÷ 4, the rule of thumb from OpenAI's token docs
  (https://help.openai.com/en/articles/4936856-understanding-and-counting-tokens).
  No tokenizer library was used.

### Results
 - Example event:

```json
{"schema_version":"0.1","run_id":"test-run-001","ts":"2026-10-15T05:42:56.965408Z","stage":"ingest","kind":"transition","payload":{"to":"profile","rows":500,"cols":9}}
```

| Measure | Value |
| -- | -- |
| Events | 8 |
| Characters | 1,371 |
| Estimated tokens | 342 |
| Tokens per event | 42 |

- About three-quarters of each line is fixed overhead (field names, `run_id`,
  timestamp, punctuation) that repeats on every event, so log size grows mainly with
  the number of events.

**Realistic run estimate (assumptions, not measured):**

| Per iteration | Events | Assumption |
| -- | -- | -- |
| Stage transitions | ~6 | plan → review_plan → prepare_and_search → evaluate → review_result |
| Supervisor reviews | ~3 | plan, pre-execution, outcome gates; ~100 tokens each (evidence lists) |
| Tool calls | ~3 | 3 candidate models in `search_and_fit` |
| CV fold metrics | ~15 | 3 models × 5 folds, if each fold is logged |
| Retries / warnings | ~2 | |
| **Total** | **~29** | ~1,400 tokens per iteration |

- Setup (ingest, profile, frame_task) + persist: ~8 events, ~340 tokens.
- 3 iterations (default `max_iterations`): ~95 events, ~4,600 tokens.
- 10 iterations (the max): ~300 events, ~14,500 tokens. Crosses 8k around iteration 6.

### Recommendation
- The log is fed to the LLM supervisors, so size matters. A minimal run is ~350
  tokens, a realistic 3-iteration run ~4,600, and a 10-iteration run would pass 8k,
  so compaction is needed for longer runs.

- Pydantic models (like `WorkflowState`) already serialize with `model_dump_json` / `model_validate_json`. The gap is pydantic-graph nodes, which are dataclasses and
  can't be JSON-encoded directly. I was recommended to observe Isak's `experiments/1B-pydantic-graph-hello.py` which solves this by saving the node id + `asdict(node)` and rebuilding from a `NODES` dict, and to read that before building `node_registry.py`.

- Next: extend `experiments/1D-fake-jsonl-run.py` to generate a multi-iteration run
  (revise loop, CV fold events, supervisor reviews with evidence lists) and replace
  the estimate above with measured numbers.
---

## Area E: Kaggle download and FastMCP (Shawdy)

### Questions
- Does the Kaggle API download work on Windows and Mac?
- FastMCP hello-world: worth it for MVP or stretch?

### What we tried

### Results

### Recommendation

---

## Decisions from this spike
Filled in at sprint review. Link any change requests or ADRs.
