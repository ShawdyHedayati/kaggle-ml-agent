# Spike 0001: Sprint 0 feasibility (shared)

One shared doc for Sprint 0 spikes. **Each owner adds their own section** using the
headings below. Real results only: commands run, versions, numbers, what broke.

- Started: 2026-10-13
- Status: In progress

---

## Area A: LLM access and structured output (Bellarose)

### Questions
- Which LLMs can we actually reach? (Ollama locally, sponsor key, HPC)
- Can a small model return a valid typed plan reliably (how many out of 10)?

### What we tried

### Results

### Recommendation

---

## Area B: pydantic-graph basics (Isak)

### Questions
- 3-node graph with a retry and pause/resume: does it work and how is state passed?

### What we tried

### Results

### Recommendation

---

## Area C: Dataset and pipeline runtime (Kyle)

### Questions
- Which car dataset? Does a plain sklearn pipeline finish under 3 minutes on a laptop?

### What we tried
- Throwaway script (not committed) run with the project venv on
  `tests/fixtures/cars_small.csv` (60 rows; columns `make, year, mileage, fuel,
  engine_size, price`; target `price`).
- Pipeline: `ColumnTransformer` (numeric: median impute + `StandardScaler`;
  categorical: most-frequent impute + `OneHotEncoder(handle_unknown="ignore")`),
  80/20 `train_test_split(random_state=42)`, 3-fold CV on train, then fit and score
  on test. Models: `DummyRegressor` and `RandomForestRegressor(n_estimators=200, random_state=42)`.
- Environment: Python 3.12.4, scikit-learn 1.9.1, pandas 3.0.6, macOS arm64 laptop.

### Results
| Model | CV MAE (train, 3-fold) | Test MAE |
| -- | -- | -- |
| Dummy (mean) | 6791 | 6276 |
| Random forest | 3588 | 2570 |

- Total wall time for both models (CV + fit + predict): **0.39 s**.
- No issues with missing values in `mileage`; preprocessing fit inside the pipeline only.
- Not yet done: the real Kaggle car dataset has not been picked or timed, so the
  3-minute question is only answered for the fixture.

### Recommendation
- A plain pipeline is nowhere near the 3-minute budget at fixture size; keep the
  planned search budget (<= 10 combos, 3-fold CV).
- Next: pick the Kaggle car dataset (coordinate with Area E on download) and rerun the
  same script on it before Sprint 1 work depends on the runtime.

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
