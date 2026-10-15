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
- Wrote a standalone script with a standard library that writes a fake run containing 8 events that allots one JSON object per line.
- Each event uses the same schema:('run_id', 'ts', 'stage', 'kind', 'payload'.)


### Results
 - Example of single output:
{"run_id":"spike-run-001","ts":"2026-10-14T23:23:17.032380Z","stage":"ingest","kind":"transition","payload":{"to":"profile","rows":500,"cols":9}}

- 8 Events
- 1195 Characters
- ~300 Estimated tokens
- ~35-40 Tokens per event
### Recommendation
- JSONL is fine for size: each run being aronud 300 tokens is far below the line of 8k in terms of compaction. By not having LLM prompts we shouldn't need to worry about token budget issues.

- Pydantic doesn't have built in data persistance, next step will be to create a node registry in order to allow for snapshots to be made of python objects to be translated into JSON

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
