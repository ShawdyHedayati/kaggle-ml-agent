# LLM Prompts & Supervisors

- Owner: Area A (Bellarose)
- Status: Offline and Gemini planning are available through the CLI, with four
  deterministic gates.
- Requirements: FR-2.1, FR-2.2, FR-005, FR-006, FR-007, FR-008, FR-010, FR-011, FR-012,
  FR-4.1, FR-6.1, NFR-003, NFR-4, NFR-008, NFR-2

## Purpose
Produce a typed `ExecutionPlan` for a run and check it with deterministic supervisor
gates before anything is fitted. This component never fits models, reads the full
dataset, or mutates data. It returns plans and `SupervisorReview` verdicts only.

## Public interface
| Function / class | Signature | Notes |
| -- | -- | -- |
| `ExecutionPlan` | pydantic model (`agents/llm_models.py`) | Framing, baseline, 1 to 4 candidates, preprocessing, split, CV. Stays in `llm_models.py` until it stops moving, then gets proposed for `models.py`. |
| `ProfileInput` | pydantic model (`agents/plan_generator.py`) | The planner's view of the dataset profile. Same field names as Area C's `DatasetProfile`, plus `n_classes`. |
| `is_imbalanced` | `(profile: ProfileInput) -> bool` | Whether the minority class is under the imbalance line, scaled for multi-class. |
| `offline_plan` | `(profile: ProfileInput, config: RunConfig) -> ExecutionPlan` | Fixed rules, deterministic. |
| `scoring_for` | `(profile: ProfileInput) -> list[str]` | CV scoring from the task and class balance, in priority order. |
| `profile_input_from` | `(profile: DatasetProfile, framing: TaskInference) -> ProfileInput` | Planner input from Area C's results. Raises if the framing still needs confirming. |
| `generate_plan` | `(profile: ProfileInput, config: RunConfig) -> ExecutionPlan` | `provider="none"` calls `offline_plan`. Any other provider raises `NotImplementedError` pointing at `agenerate_plan`. |
| `agenerate_plan` | `async (profile, config, feedback=(), model=None) -> ExecutionPlan` | Offline for `provider="none"`, otherwise `live_plan` with the given model. |
| `live_plan` | `async (profile, config, model, feedback=()) -> ExecutionPlan` | Asks a pydantic-ai model for a plan. |
| `build_plan_prompt` | `(profile, config, feedback=()) -> str` | The user prompt: profile facts and every earlier review, oldest first. |
| `with_backoff` | `async (call, *, max_attempts=4, base_delay=1.0) -> T` | NFR-2 retry with exponential backoff. |
| `review_plan` | `(plan, profile, config, iteration=0) -> SupervisorReview` | Plan gate (FR-008). |
| `review_pre_execution` | `(dataset_path, plan) -> SupervisorReview` | Pre-execution gate. Reads the CSV header only. |
| `EvaluationInput` | pydantic model (`agents/supervisors.py`) | Stand-in for Area C's `EvaluationReport`, same field names. Holds `MetricInput` and `CVScoreInput`. |
| `DevelopmentReviewInput` | pydantic model (`agents/supervisors.py`) | CV-only selection boundary; contains no final metrics, labels, or predictions. |
| `review_outcome` | `(candidates, baseline, plan, config, iteration=0, errors=()) -> SupervisorReview` | Outcome gate (FR-6.1 gate 3). |
| `FinalSummary` | pydantic model (`agents/supervisors.py`) | The claims the run makes at the end (best model, headline metric, scores, baseline) plus a plain-language `text`. |
| `offline_summary` | `(candidates, baseline, plan, warnings=()) -> FinalSummary` | Fixed-rule summary for all providers. Call it after the outcome gate accepts. |
| `review_final_answer` | `(summary, candidates, baseline, plan, outcome, config, iteration=0) -> SupervisorReview` | Final answer gate (FR-6.1 gate 4). |
| `GATES` | `tuple[str, ...]` | `plan`, `pre_execution`, `outcome`, `final_answer`. |
| `planner_comparison.compare` | `(datasets, modes, runs_root, *, live, repeats=1, seed=42, run_fn=run) -> list[CaseResult]` | Runs each dataset in each planner mode through the graph runner and returns one row per case. See [planner comparison](../planner-comparison.md). |
| `planner_comparison.main` | `(argv=None, run_fn=run) -> int` | `mise run compare-planners`. Writes `results.csv` and `results.md`. |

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
- CV: `KFold` or `StratifiedKFold`; `GroupKFold` is rejected because no group column
  is part of the plan. `n_splits` is 3 or 5;
  `max_param_combinations` is at most 10.
- Each candidate records interpretability, cost, assumptions, and scaling/outlier
  sensitivity (FR-006). The scaling decision carries a reason (FR-010).

### Offline planner (`offline_plan`)
- Candidates: Ridge + RandomForest for regression, LogisticRegression + RandomForest
  for classification.
- Classification: `StratifiedKFold`, stratified split, `DummyClassifier`,
  scoring `accuracy` + `f1_macro`. On imbalanced data `f1_macro` goes first, since
  the first metric picks the winner and accuracy rewards always guessing the big class.
- Regression: `KFold`, unstratified split, `DummyRegressor`, scoring MAE, RMSE, `r2`.
- Scaling is on when any candidate is coefficient based.
- `n_splits` is 5 when the profile has at least 1000 rows, otherwise 3. The 1000-row
  cutoff is a team choice, not from the requirements.
- `split.random_state` is copied from `RunConfig.seed`; `test_size` is 0.2.

### Live planner (`live_plan`)
- A pydantic-ai `Agent` with `NativeOutput(ExecutionPlan)` and the instructions in
  `prompts/plan.md`. `NativeOutput` because the Sprint 0 spike got 20/20 parseable plans
  with it and 3/20 with tool calling on `llama3.1:8b`.
- The prompt has the profile facts only: task, target, row count, column names, missing
  values, seed, and for classification the class count and smallest class share. No
  dataset rows go to the model. Wide datasets show the first 40 columns of each kind.
- If the plan gate sent the last plan back, its evidence and recommendations go in the
  prompt, so the model fixes what the gate found instead of starting over.
- A reply that doesn't match the schema is retried by pydantic-ai, up to 2 times.
- Provider errors go through `with_backoff`: 408, 429 and 5xx responses and connection
  errors are retried after 1s, 2s, then 4s. Any other HTTP error fails straight away.
- The plan is a proposal. It still goes through `review_plan` like an offline plan.
  Accepted scoring is passed to sklearn unchanged; unsupported or unsuitable metrics
  are rejected by deterministic checks before fitting.
- Winner selection converts each fit result to `DevelopmentReviewInput` and ranks only
  CV means. A missing development selection metric cannot fall back to test scores.

### Plan gate (`review_plan`)
Deterministic checks, all collected before a verdict:
1. Baseline matches the task type.
2. Each candidate fits the task type: LogisticRegression only on classification,
   Ridge and Lasso only on regression. RandomForest and LightGBM are fine on both.
3. If `is_imbalanced(profile)`: CV must be stratified and the split must be stratified.
   The line is `IMBALANCE_THRESHOLD` (0.20) for two classes, scaled to
   `0.20 * 2 / n_classes` for more, so 10 classes trips at 4%.
4. Search is `GridSearchCV`; `RandomizedSearchCV` and `GroupKFold` are rejected as not
   implemented. Scoring must fit the task, class balance, and outcome-gate comparisons;
   the accepted primary scorer is passed to sklearn unchanged.
5. Candidate grids must use allowlisted parameter names and bounded values. Duplicate,
   empty, overlarge, or resource-heavy options are rejected with evidence.
6. Each candidate's grid size (product of value-list lengths) is within its cap, and the
   baseline plus all candidate grids total no more than 10 combinations.
7. `split.random_state` equals `config.seed`; the fixed 80/20 policy and task
   stratification must also match.
8. Plan target and task match deterministic task framing; feature exclusions must name
   profiled features and are applied by the executor.
9. Scaling is on if any candidate is Ridge, Lasso, or LogisticRegression.
10. Each candidate is one Area C can fit, from `supported_candidates(task)`, which reads
   Kyle's `ESTIMATORS`. LightGBM isn't on it yet (#41). The planner prompt lists the
   same models.

No findings: `ACCEPT`. Findings with `iteration + 1 < config.max_iterations`: `REVISE`.
`max_iterations` counts plan attempts, the same as the graph.
Findings with the budget spent: `REJECT`, with a "Revision budget spent" evidence line.
The executor records the actual split, CV settings, search counts, and fit-budget
charges. A failed search consumes the full grid-by-fold reservation and its refits,
even if sklearn stopped partway through the search.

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
1. Any step error passed in `errors` is recorded with remediation evidence.
2. Every report (baseline and candidates) is for the plan's task type.
3. The baseline is the one the plan named.
4. Every planned candidate has an evaluation, and nothing was evaluated that the plan
   didn't ask for.
5. Each report has the required test metrics: `mae`, `rmse`, `r2` for regression;
   `accuracy`, `f1_macro` for classification. A metric with no value needs an
   `unavailable_reason` (FR-014).
6. The winner is selected by development CV means: `r2` for regression, and for
   classification the plan's first `cv.scoring` metric (`f1_macro` on imbalanced
   data). The locked winner must beat the baseline on the final test metric. If CV
   lacks the selection metric, no candidate is selected and the run is rejected;
   test metrics never act as a selection fallback.
7. The final test metrics remain diagnostics and a terminal outcome check. Regression
   only: a final test `r2` below 0 rejects the run; it cannot trigger replanning.
8. The best candidate's CV std on the compare metric is at most `FOLD_STD_LIMIT`
   (0.10). This is development evidence; any resulting non-accept decision at the
   outcome gate is terminal.

There's no train/test gap check. The sponsor advised against it (2026-10-27): a tree
model with a bigger gap can still have the better test score, and a gap check would
throw it out. Fold variation is the overfitting signal instead.

No findings: `ACCEPT`. Any finding returns terminal `REJECT`. Final test evidence
never returns to the planner, and `max_iterations` applies only before fitting.

### Final answer gate (`review_final_answer`)
Runs inside `persist`, before the summary is shown. Checks each claim in the
`FinalSummary` against the evaluation results, so the report can't say something the
numbers don't (FR-016):
1. If the outcome gate didn't accept the run, `REJECT` straight away. There's no
   result to present, and rewriting the summary won't change that.
2. The summary's task type matches the plan.
3. It leads with the compare metric. Leading with accuracy on a run graded on F1 gets
   its own finding: that's the sponsor's accuracy trap, in the report.
4. The model it calls best has the highest compare metric.
5. The best and baseline scores match the results within `SCORE_TOLERANCE` (0.005), so
   rounding is fine.
6. The baseline is the one the plan named.
7. The text names the best model.

No findings: `ACCEPT`. Otherwise `REVISE`, or `REJECT` once `config.max_iterations` is
spent.

## Failure modes
| Situation | What the caller sees |
| -- | -- |
| Plan violates the schema | `pydantic.ValidationError` from `ExecutionPlan` |
| Plan fails a gate check | `SupervisorReview` with `REVISE` or `REJECT` and evidence |
| Results fail the outcome gate | `SupervisorReview` with `REVISE` or `REJECT` and evidence |
| Live provider requested from `generate_plan` | `NotImplementedError`; use `agenerate_plan` |
| Live provider with no model passed | `NotImplementedError` from `agenerate_plan` |
| Provider keeps failing | The last `ModelAPIError`, after 4 tries |
| Model can't produce a valid plan | `UnexpectedModelBehavior` from pydantic-ai |

## Configuration
- `RunConfig.provider`: `"none"` runs offline. Anything else needs a model passed to
  `agenerate_plan`. For `--provider gemini`, the harness passes a Google model
  configured with `GEMINI_API_KEY` and optional `GEMINI_MODEL`. See the
  [Gemini quickstart](../../README.md#run-with-gemini).
- `MAX_ATTEMPTS` (4), `BASE_DELAY_SECONDS` (1.0), `RETRY_STATUS` in `plan_generator.py`:
  backoff settings.
- `RunConfig.seed`: copied into the plan and checked by the plan gate.
- `RunConfig.max_iterations`: revision budget for pre-evaluation plan review. The
  outcome gate's revise/reject is terminal after final scoring.
- `IMBALANCE_THRESHOLD` in `plan_generator.py` (re-exported from `supervisors.py`): 0.20
  for two classes. Our choice, confirmed by the sponsor on 2026-10-27.
- `REQUIRED_METRICS` in `supervisors.py`: test metrics the outcome gate requires.
- `FOLD_STD_LIMIT` in `supervisors.py`: 0.10. Team choice, based on the sponsor's
  example of an unstable model (0.90 and 0.60 on two folds).

## Tests
All offline. Shared fixtures are in `tests/unit/conftest.py`.
- `tests/unit/test_plan_generator.py`: offline planner determinism and rules, and schema
  rejection of an unknown estimator, a fold count of 7, and a search budget of 50.
- `tests/unit/test_supervisors.py`: each plan-gate check (including estimator vs. task in
  both directions) and the pre-execution gate cases, including a CSV with a BOM.
- `tests/unit/test_outcome_gate.py`: each outcome-gate check, terminal rejection, and a
  report shaped like Area C's `EvaluationReport`.
- `tests/unit/test_planner_comparison.py`: the comparison driver with a fake runner: same
  data, seed and runner for every mode, skipped/rejected/failed/crashed cases all kept,
  metric direction, undefined metrics, ordering, bad limits, and an offline run of the real
  harness that never reaches Gemini even with a key set.
- `tests/unit/test_live_planner.py`: the live planner against pydantic-ai's
  `FunctionModel`: parsing, feedback in the prompt, schema retries, backoff timing, no
  retry on a 400, and `provider="none"` never calling the model.

## Known limitations
- The automated suite mocks provider responses and runs without network access.
- The final summary is fixed-rule only. A live, model-written summary would go through
  the same gate.
- No train-vs-test check yet. The sponsor suggested using one only to make the
  agent try heavier regularization, not to fail a run. Area C's results don't include
  train scores yet.
- Final test evidence may produce a terminal rejection. It cannot be sent back to an
  LLM planner or used for another fit (ADR 0006).
- The planner comparison holds the data, seed, holdout and fit budget fixed, but the CV
  fold count is part of each plan, so it's recorded per run instead of forced.
- `ProfileInput` stays the planner's own input. `profile_input_from` builds it from Area C's
  `DatasetProfile` and `TaskInference` (ADR 0003).

## Changelog
- 2026-11-26: select the reported winner from development CV; final test metrics may
  reject the run but cannot return to the planner (ADR 0006)
- 2026-09-29: scaffold created
- 2026-10-14: offline planner, plan schema, plan gate, and pre-execution gate
- 2026-10-14: plan gate checks estimator vs. task; pre-execution gate handles a BOM
- 2026-10-25: outcome gate and `EvaluationInput`
- 2026-10-27: sponsor feedback: F1 first on imbalanced data, multi-class imbalance line,
  fold-stability check in the outcome gate
- 2026-10-30: compare metric has to be one Area C reports (#22)
- 2026-11-10: live planner with reviewer feedback in the prompt, and backoff (NFR-2)
- 2026-11-17: `profile_input_from` builds the planner input from Area C's profile and framing
- 2026-11-17: planner prompt gets every earlier review, not just the last
- 2026-11-17: final answer gate and the offline summary
- 2026-11-21: plan gate and prompt only allow models Area C can fit (#41); the revision
  budget counts plan attempts, like the graph
- 2026-11-27: reject unsupported executor settings and enforce the combined fit budget
  before execution (ADR 0007)
- 2026-12-05: controlled planner comparison, rule-based vs. Gemini (sponsor plan step 4)
- 2026-12-07: the offline summary names the CV-picked model instead of counting candidates,
  since only the winner is scored on test (ADR 0006)
