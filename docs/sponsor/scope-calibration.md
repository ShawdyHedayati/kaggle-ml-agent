# Sponsor scope calibration (verbatim)

```text
────────────────────────────────────────────────────────────────────────────────

 🎯 Scope Calibrations (What Changes)

 1. Dataset Size Constraint: Bound datasets to small-to-medium tabular CSVs (≤ 50MB or ≤ 50,000 rows). No image/audio/multimodal or multi-gigabyte datasets.
 2. Compute & Training Bounds:
     - No exhaustive 10-hour grid searches or deep neural networks.
     - Use fast, CPU-friendly algorithms (RandomForest, LightGBM, Ridge, LogisticRegression).
     - Limit GridSearchCV / RandomizedSearchCV to small parameter grids (≤ 10 parameter combinations) with K = 3 or 5 folds so a full pipeline run completes in under 3–5 minutes.
 3. LLM Tiering & Token Efficiency:
     - Design LLM prompts to work well with fast, lightweight models (e.g., gemini-2.5-flash, claude-3-5-haiku, or local llama3.1:8b via Ollama).
     - Context compaction becomes a key feature to ensure small context windows aren't overwhelmed.

 ────────────────────────────────────────────────────────────────────────────────

 📋 Adjusted Functional Requirements (FRs)

 ### FR-1: Tabular Dataset EDA (≤ 50MB)

 - FR-1.1: The system shall ingest tabular CSV datasets up to 50MB / 50,000 rows.
 - FR-1.2: The system shall compute shape, data types, missing value percentages, and numeric stats within 5 seconds.
 - FR-1.3: The system shall infer target column and task type (Regression vs Classification).

 ### FR-2: LLM Planning & Algorithm Choice (API Key or Ollama)

 - FR-2.1: The system shall use an LLM provider (Gemini, Claude, or Ollama) via a unified interface (pydantic-ai) to generate a 4-step execution plan.
 - FR-2.2: The LLM shall choose CPU-friendly baseline models (Ridge, Lasso, RandomForest, LightGBM, LogisticRegression) and output a short paragraph documenting its reasoning.

 ### FR-3: Preprocessing & Scaling Pipeline

 - FR-3.1: Automate median/mode missing value imputation.
 - FR-3.2: Apply One-Hot Encoding for categoricals (≤ 20 unique categories) and Standard Scaling for numeric features.
 - FR-3.3: Perform 80/20 train/test split with deterministic random seed (random_state=42).

 ### FR-4: Lightweight Tuning & Fitting

 - FR-4.1: Execute fitting with a fast hyperparameter search (≤ 10 combinations total) using 3-fold cross-validation.
 - FR-4.2: Extract best parameters and feature importances.

 ### FR-5: Prediction, Metric Evaluation & User Feedback

 - FR-5.1: Compute MAE, RMSE, R² (regression) or Accuracy, F1 (classification) on Xₜₑₛₜ.
 - FR-5.2: Generate a concise diagnostic feedback report summarizing model performance and top features.

 ### FR-6: Pydantic-Graph & 4 Supervisor Gateways

 - FR-6.1: Maintain the 4 supervisor critiquers:
     1. Plan Supervisor: Validates initial plan structure.
     2. Pre-Execution Supervisor: Verifies file path and target column existence.
     3. Outcome Supervisor: Evaluates step output metrics; triggers retries if errors occur or R² < 0.
     4. Final Answer Supervisor: Validates final summary report before displaying.
 - FR-6.2: Support human clarification (ask_user) when target variable or task type is ambiguous.

 ### FR-7: JSONL Memory & Context Compaction

 - FR-7.1: Log step events, tool calls, metrics, and supervisor reviews line-by-line to execution_memory.jsonl.
 - FR-7.2: Automatically compact execution logs when context exceeds ~8,000 tokens.

 ────────────────────────────────────────────────────────────────────────────────

 ⚡ Adjusted Non-Functional Requirements (NFRs)

 - NFR-1 (Runtime Limit): Total workflow execution time (from EDA to final report) shall complete within 3 minutes on a standard laptop CPU.
 - NFR-2 (API Rate Limit Safety): LLM calls shall incorporate exponential backoff retry handling to accommodate free/low-tier API rate limits.
 - NFR-3 (Compute Footprint): Peak RAM usage during model fitting shall not exceed 4 GB.
 - NFR-4 (Reproducibility): All data splits and model fits shall produce identical results given the same random_state seed.

 ────────────────────────────────────────────────────────────────────────────────

 👥 5-Student Division of Work (Parallel Ownership)

 With 5 students, you can divide kaggle_ml_agent/ into 5 clean, non-overlapping component ownerships:

 ```
                     ┌─────────────────────────────────────────┐
                     │          Student 5: CLI & Harness       │
                     │       (CLI, Kaggle Tools, Overall E2E)   │
                     └────────────────────┬────────────────────┘
                                          │
            ┌─────────────────────────────┼─────────────────────────────┐
            ▼                             ▼                             ▼
   ┌───────────────────┐        ┌───────────────────┐        ┌───────────────────┐
   │     Student 1     │        │     Student 2     │        │     Student 3     │
   │   LLM Prompts &   │        │   Pydantic-Graph  │        │   Scikit-Learn    │
   │  4 Supervisors    │        │   State Machine   │        │     ML Tools      │
   └───────────────────┘        └───────────────────┘        └───────────────────┘
                                          │
                                          ▼
                                ┌───────────────────┐
                                │     Student 4     │
                                │ Memory, JSONL &   │
                                │Context Compaction │
                                └───────────────────┘
 ```

 ┌───────────┬────────────────────────────────────┬────────────────────────────────────────────────────────────────────┬───────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────┐
 │ Student   │ Area of Ownership                  │ Primary Files in kaggle_ml_agent/                                  │ Key Responsibilities                                                                                                                      │
 ├───────────┼────────────────────────────────────┼────────────────────────────────────────────────────────────────────┼───────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────┤
 │ Student 1 │ LLM Prompts & Supervisors          │ agents/supervisors.py, agents/plan_generator.py                    │ Connect Gemini/Claude API via pydantic-ai; prompt LLM to draft plans, explain choice reasoning, and perform supervisor critiques.         │
 ├───────────┼────────────────────────────────────┼────────────────────────────────────────────────────────────────────┼───────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────┤
 │ Student 2 │ Pydantic-Graph State Machine       │ agents/workflow_graph.py, agents/models.py                         │ Own state transitions, graph nodes, retry/replan counters, and the ask_user pause/resume mechanics.                                       │
 ├───────────┼────────────────────────────────────┼────────────────────────────────────────────────────────────────────┼───────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────┤
 │ Student 3 │ Scikit-Learn ML Tools              │ agents/ml_tools.py, agents/tool_registry.py                        │ Build EDA stats, preprocessing pipelines, model fitting routines (RandomForest, LightGBM), small CV grid tuning, and feature importances. │
 ├───────────┼────────────────────────────────────┼────────────────────────────────────────────────────────────────────┼───────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────┤
 │ Student 4 │ Memory & Context Compaction        │ memory/jsonl_memory.py, memory/compaction.py, memory/repository.py │ Implement line-delimited JSONL logging, token budget tracking, context compaction, and SQLite run persistence.                            │
 ├───────────┼────────────────────────────────────┼────────────────────────────────────────────────────────────────────┼───────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────┤
 │ Student 5 │ CLI, Kaggle Integration & E2E Test │ cli.py, agents/workflow_harness.py, tests/                         │ Build CLI interface, integrate Kaggle API dataset download & submission.csv creation, maintain E2E tests, and lead overall integration.   │
 └───────────┴────────────────────────────────────┴────────────────────────────────────────────────────────────────────┴───────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────┘

 ────────────────────────────────────────────────────────────────────────────────
```
