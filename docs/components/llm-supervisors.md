# LLM Prompts & Supervisors

- Owner: Area A (Bellarose)
- Status: Partial. Offline planner, plan gate, pre-execution gate, and outcome gate are
  implemented. The live LLM planner and final-answer gate are not implemented.
- Requirements: FR-2.1, FR-2.2, FR-005, FR-006, FR-007, FR-008, FR-010, FR-011, FR-012,
  FR-4.1, FR-6.1, NFR-003, NFR-4, NFR-008

## Purpose
Produce a typed `ExecutionPlan` for a run and check it with deterministic supervisor
gates before anything is fitted. This component never fits models, reads the full
dataset, or mutates data. It returns plans and `SupervisorReview` verdicts only.

## Public interface
| Function / class | Signature | Notes |
| -- | -- | -- |
| `ExecutionPlan` | pydantic model (`agents/llm_models.py`) | Framing, baseline, 1 to 4 candidates, preprocessing, split, CV. Stays in `llm_models.py` until it stops moving, then gets proposed for `models.py`. |
| `ProfileInput` | pydantic model (`agents/plan_generator.py`) | Stand-in for Area C's dataset profile. Field names are provisional. |
| `offline_plan` | `(profile: ProfileInput, config: RunConfig) -> ExecutionPlan` | Fixed rules, deterministic. |
| `generate_plan` | `(profile: ProfileInput, config: RunConfig) -> ExecutionPlan` | `provider="none"` calls `offline_plan`. Any other provider raises `NotImplementedError`. |
| `review_plan` | `(plan, profile, config, iteration=0) -> SupervisorReview` | Plan gate (FR-008). |
| `review_pre_execution` | `(dataset_path, plan) -> SupervisorReview` | Pre-execution gate. Reads the CSV header only. |
| `EvaluationInput` | pydantic model (`agents/supervisors.py`) | Stand-in for Area C's `EvaluationReport`, same field names. Holds `MetricInput` and `CVScoreInput`. |
| `review_outcome` | `(candidates, baseline, plan, config, iteration=0, errors=()) -> SupervisorReview` | Outcome gate (FR-6.1 gate 3). |
| `GATES` | `tuple[str, ...]` | `plan`, `pre_execution`, `outcome`, `final_answer`. |

## Inputs and outputs
- Consumes `RunConfig`, `TaskType` from `agents/models.py`, `ProfileInput`, and
  `EvaluationInput`. Area C's `EvaluationReport` converts with
  `EvaluationInput.model_validate(report.model_dump())`.
- Produces `ExecutionPlan` (local to this area) and `SupervisorReview` with a `Decision`.

## Behavior

### Plan schema (`llm_models.py`)
The schema bounds what a plan can contain, so out-of-range values fail validation:
- Estimators: `Ridge`, `Lasso`, `RandomForest`, `LightGBM`, `LogisticRegression`.
- Baseline: `DummyRegressor` or `DummyClassifier`.
- CV: `KFold`, `StratifiedKFold`, or `GroupKFold`; `n_splits` is 3 or 5;
  `max_param_combinations` is at most 10.
- Each candidate records interpretability, cost, assumptions, and scaling/outlier
  sensitivity (FR-006). The scaling decision carries a reason (FR-010).

### Offline planner (`offline_plan`)
- Candidates: Ridge + RandomForest for regression, LogisticRegression + RandomForest
  for classification.
- Classification: `StratifiedKFold`, stratified split, `DummyClassifier`,
  scoring `accuracy` + `f1_macro`.
- Regression: `KFold`, unstratified split, `DummyRegressor`, scoring MAE, RMSE, `r2`.
- Scaling is on when any candidate is coefficient based.
- `n_splits` is 5 when the profile has at least 1000 rows, otherwise 3. The 1000-row
  cutoff is a team choice, not from the requirements.
- `split.random_state` is copied from `RunConfig.seed`; `test_size` is 0.2.

### Plan gate (`review_plan`)
Deterministic checks, all collected before a verdict:
1. Baseline matches the task type.
2. Each candidate fits the task type: LogisticRegression only on classification,
   Ridge and Lasso only on regression. RandomForest and LightGBM are fine on both.
3. If classification and the minority class is under `IMBALANCE_THRESHOLD` (0.20):
   CV must be stratified and the split must be stratified.
4. Each candidate's grid size (product of value-list lengths) is within
   `cv.max_param_combinations`.
5. Scaling is on if any candidate is Ridge, Lasso, or LogisticRegression.
6. `split.random_state` equals `config.seed`.
7. Scoring fits the task: regression needs an MAE/MSE/RMSE metric and `r2`;
   classification needs `accuracy` and an F1 variant.

No findings: `ACCEPT`. Findings with `iteration < config.max_iterations`: `REVISE`.
Findings with the budget spent: `REJECT`, with a "Revision budget spent" evidence line.

### Pre-execution gate (`review_pre_execution`)
- Reads only the header row, as `utf-8-sig` so a BOM from Excel doesn't end up in
  the first column name.
- Path missing, not a file, or header unreadable (empty, non-UTF-8): `REJECT`.
- Target column missing: `REVISE`, suggesting a case-only match if one exists,
  otherwise asking the user (FR-6.2).
- Excluded columns not in the file, or the target listed as excluded: `REVISE`.
- Otherwise `ACCEPT`.

### Outcome gate (`review_outcome`)
Runs after `evaluate`, before anything is reported. Deterministic checks, all
collected before a verdict:
1. Any step error passed in `errors` asks for a retry (FR-6.1).
2. Every report (baseline and candidates) is for the plan's task type.
3. The baseline is the one the plan named.
4. Every planned candidate has an evaluation, and nothing was evaluated that the plan
   didn't ask for.
5. Each report has the required test metrics: `mae`, `rmse`, `r2` for regression;
   `accuracy`, `balanced_accuracy`, `f1_macro` for classification. A metric with no
   value needs an `unavailable_reason` (FR-014).
6. The best candidate beats the baseline on the compare metric: `r2` for regression,
   `balanced_accuracy` for classification. A tie counts as not beating it.
7. Regression only: the best candidate's test `r2` is not below 0 (FR-6.1).

The compare metrics are a team choice. Balanced accuracy is used because plain
accuracy lets a majority-class dummy look good on an imbalanced target.

No findings: `ACCEPT`. Otherwise `REVISE`, or `REJECT` once `config.max_iterations` is
spent, the same as the plan gate.

## Failure modes
| Situation | What the caller sees |
| -- | -- |
| Plan violates the schema | `pydantic.ValidationError` from `ExecutionPlan` |
| Plan fails a gate check | `SupervisorReview` with `REVISE` or `REJECT` and evidence |
| Results fail the outcome gate | `SupervisorReview` with `REVISE` or `REJECT` and evidence |
| Live provider requested | `NotImplementedError` from `generate_plan` |

## Configuration
- `RunConfig.provider`: only `"none"` works.
- `RunConfig.seed`: copied into the plan and checked by the plan gate.
- `RunConfig.max_iterations`: revision budget for the plan gate and the outcome gate.
- `IMBALANCE_THRESHOLD` in `supervisors.py`: 0.20. Team choice, not from the requirements.
- `REQUIRED_METRICS` and `COMPARE_METRIC` in `supervisors.py`: what the outcome gate
  requires and compares on, per task type.

## Tests
All offline. Shared fixtures are in `tests/unit/conftest.py`.
- `tests/unit/test_plan_generator.py`: offline planner determinism and rules, and schema
  rejection of an unknown estimator, a fold count of 7, and a search budget of 50.
- `tests/unit/test_supervisors.py`: each plan-gate check (including estimator vs. task in
  both directions) and the pre-execution gate cases, including a CSV with a BOM.
- `tests/unit/test_outcome_gate.py`: each outcome-gate check, the revision budget, and a
  report shaped like Area C's `EvaluationReport`.

## Known limitations
- Live LLM planning (pydantic-ai) and retry backoff are not implemented.
- The `final_answer` gate is not implemented.
- The outcome gate does not flag overfitting yet. The gap that counts is an open
  question for the sponsor, the same as `IMBALANCE_THRESHOLD`.
- The outcome gate isn't wired into the graph yet. That's Area B's `review_result` node.
- `ProfileInput` is provisional until Area C's dataset profile lands.

## Changelog
- 2026-09-29: scaffold created
- 2026-10-14: offline planner, plan schema, plan gate, and pre-execution gate
- 2026-10-14: plan gate checks estimator vs. task; pre-execution gate handles a BOM
- 2026-10-25: outcome gate and `EvaluationInput`
