# Open Questions for the Sponsor

Things the three sponsor docs disagree on or leave open. Record the answer and date
here once resolved, then update the code/docs.

| # | Question | Why it matters | Answer (date) |
| -- | -- | -- | -- |
| 1 | **Model set:** proposal says LinearRegression / KNN / RandomForest; scope calibration says Ridge / Lasso / RF / LightGBM / LogisticRegression. Which is required? Both? | Drives S3 scope and plan schema | |
| 2 | **FastMCP:** proposal requires a FastMCP tool server; scope calibration and requirements don't mention it. Required for MVP, or stretch? | Adds a process boundary and a dependency | |
| 3 | **State file:** proposal uses `scratchpad.json`; requirements use JSONL events + snapshot; calibration adds SQLite. Our plan: JSONL = event log, `scratchpad.json` = snapshot, SQLite = run index. OK? | Defines S4's storage design | |
| 4 | **Timeline:** proposal is 16 weeks starting from week 1. We're starting implementation now. Are milestone dates flexible? | Sprint plan in PLAN.md | |
| 5 | **LLM access:** is a budget-capped API key available now, or Ollama/HPC only for the moment? | S1 testing strategy | |
| 6 | **HPC:** how do we request CSUSM HPC access and who approves it? | Sprint 4 deployment | Access granted through IITS; first run on `cpu001`, setup in `docs/hpc.md` (2026-11-17) |
| 7 | **Repo admin:** can we get admin on the sponsor repo to enable branch protection, or will the sponsor apply it? Is the org on a plan that supports protection for private repos? | Guardrails on main | |
| 8 | **Metric:** is min(precision, recall) @ 15% the primary optimization target for regression, or reported alongside MAE/RMSE/R²? | Model selection logic | |
| 9 | **Dataset:** a specific "Car Dataset" Kaggle ref for the Phase 2 milestone? | Fixtures + demo | |
| 10 | **Resume (FR-019):** snapshots, the node registry and the search cache are built, but resuming a run isn't. Can FR-019 be recorded as deferred for this term? | Acceptance matrix in `docs/acceptance.md` | Resume of a run paused at `ask_user` shipped in #85; resume after a crash deferred, approved by Tommy (mentor) (2026-12-08) |
