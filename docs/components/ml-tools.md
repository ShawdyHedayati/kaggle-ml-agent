# Scikit-Learn ML Tools

- Owner: Area C (Kyle)
- Status: Implemented for this term (Sprint 1 tools, log-transform target, quantile
  scaling, validated parameter grids, feature importances and FR-015 diagnostics). The
  min(precision, recall) metric is deferred until the sponsor defines it (#57).
- Requirements: FR-003, FR-004, FR-005, FR-007, FR-009 to FR-015, NFR-002, NFR-004

## Purpose
The deterministic ML executor. It profiles the dataset (schema checks and EDA),
frames the task as regression or classification, builds leakage-safe preprocessing
inside sklearn `Pipeline` / `ColumnTransformer`, splits the data with a recorded seed
(`random_state=42`), fits a Dummy baseline plus a bounded search (at most 10 parameter
combinations across the complete run, including the baseline, with 3 or 5 folds), and
computes metrics and diagnostics. Every tool is a pure, typed function
registered with `@register_tool` so the graph can call it by name.

It is not responsible for deciding *which* plan to run (Area A proposes, gates
validate), sequencing steps (Area B graph), logging or persistence (Area D), or
downloading data (Area E). It never executes LLM-generated code.

## Files
- `ml_tools/registry.py`: `register_tool`, `get_tool`, `list_tools`
- `ml_tools/schemas.py`: Pydantic result models (`DatasetProfile`, `ColumnProfile`,
  `TargetProfile`, `CoercionReport`, `TaskInference`, `PreprocessingConfig`,
  `SplitSummary`, `DataSplit`, `CVScore`, `FitResult`, `FittedModel`, `Metric`,
  `EvaluationReport`, `FeatureImportance`, `FeatureImportanceReport`,
  `ModelDiagnostics`, `DiagnosticsReport`)
- `ml_tools/eda.py`: `load_csv`, `coerce_numeric_columns`, `profile_dataset`
- `ml_tools/framing.py`: `infer_task`
- `ml_tools/preprocessing.py`: `build_preprocessor`, `split_data`
- `ml_tools/modeling.py`: `ESTIMATORS` allow-list, `make_estimator`, `build_baseline`,
  `search_and_fit`
- `ml_tools/metrics.py`: `evaluate`
- `ml_tools/diagnostics.py`: `feature_importances`, `diagnose`
- `ml_tools/__init__.py`: imports every tool module so all tools are registered
- Not implemented yet: `balanced_min_precision_recall` (blocked on open question 8, #57).

## Public interface
| Function / class | Signature | Notes |
| -- | -- | -- |
| `register_tool` | `(name: str) -> Callable[[F], F]` | Decorator; raises `ValueError` on duplicate name |
| `get_tool` | `(name: str) -> Callable[..., Any]` | Raises `KeyError` if unknown |
| `list_tools` | `() -> list[str]` | Sorted registered names |
| `load_csv` | `(path: str \| Path, encoding: str = "utf-8-sig") -> pd.DataFrame` | Strips a UTF-8 BOM and spaces after delimiters. Raises `ValueError` on duplicate header names, `UnicodeDecodeError` if the file isn't in `encoding`. |
| `coerce_numeric_columns` | `(df, columns: list[str], units=None) -> tuple[pd.DataFrame, list[CoercionReport]]` | Reads currency, thousands separators, units (`963 hp`) and ranges (`70-85 hp` as the midpoint) into floats. The harness fits the unit choice on development rows and applies it to all rows. Returns a copy. |
| `profile_dataset` | `(df, target: str \| None = None, max_categories: int = 20) -> DatasetProfile` | FR-003 schema checks + FR-004 EDA. |
| `infer_task` | `(profile, task: TaskType \| None = None, max_classes: int = 20) -> TaskInference` | FR-005 framing with evidence. |
| `build_preprocessor` | `(numeric_columns, categorical_columns, config: PreprocessingConfig \| None = None) -> ColumnTransformer` | Unfitted. FR-010. |
| `assign_split_positions` | `(df, target_column, task=None, test_size=0.2, seed=42) -> (train_positions, test_positions)` | Assign rows before feature profiling; missing-target rows are excluded. |
| `split_data` | `(df, framing: TaskInference, test_size=0.2, seed=42, stratify: bool \| None = None, assigned_positions=None) -> DataSplit` | FR-011; reuses harness-assigned membership when supplied. |
| `build_baseline` | `(task: TaskType) -> str` | `DummyRegressor` or `DummyClassifier` (FR-007). |
| `make_estimator` | `(name: str, task: TaskType, seed: int = 42) -> BaseEstimator` | Allow-list lookup. Not a registered tool. |
| `search_and_fit` | `(split, preprocessor, estimator: str, param_grid=None, cv_folds=3, scoring=None, max_combinations=10, target_transform="none", cv_strategy=None) -> FittedModel` | `GridSearchCV` on the whole pipeline (FR-012, FR-013). `cv_strategy` accepts `KFold` or `StratifiedKFold`; unknown scorers, invalid fold counts, unsupported parameters, and expensive values fail before fitting. |
| `evaluate` | `(fitted: FittedModel, split: DataSplit) -> EvaluationReport` | FR-014 test metrics. |
| `EvaluationReport.value` | `(name: str) -> float \| None` | Metric lookup helper. |
| `feature_importances` | `(fitted: FittedModel) -> FeatureImportanceReport` | FR-4.2. The model's own importances, per input column and per encoded feature. |
| `diagnose` | `(baseline: EvaluationReport, candidates: Sequence[EvaluationReport], metric: str \| None = None) -> DiagnosticsReport` | FR-015 comparison, fold variation, over/underfitting, trust verdict. Raises `ValueError` with no candidates or mixed task types. |

Registered tool names: `load_csv`, `coerce_numeric_columns`, `profile_dataset`,
`infer_task`, `build_preprocessor`, `split_data`, `build_baseline`, `search_and_fit`,
`evaluate`, `feature_importances`, `diagnose`.

## Inputs and outputs
- Consumes `TaskType` from `agents/models.py` and pandas DataFrames.
- Produces the models in `ml_tools/schemas.py`. They are local to this area for now
  ([ADR 0003](../adr/0003-ml-tool-result-models.md)). `DatasetProfile` has the same
  field names as Area A's placeholder `ProfileInput` (`target_column`,
  `numeric_columns`, `categorical_columns`, `n_rows`, `minority_class_fraction`,
  `n_classes`, `has_missing_values`). The task type comes from
  `TaskInference.task_type`. `EvaluationReport` validates directly into Area A's
  `EvaluationInput`.

| Model | Key fields |
| -- | -- |
| `DatasetProfile` | `n_rows`, `n_columns`, `columns`, `duplicate_column_names`, `n_duplicate_rows`, `constant_columns`, `identifier_columns`, `numeric_like_text_columns`, `target`, `numeric_columns`, `categorical_columns`, `excluded_columns` (name to reason), `has_missing_values`, `minority_class_fraction`, `n_classes`, `observations`, `recommendations` |
| `ColumnProfile` | `kind` (numeric / categorical / datetime), missingness, `n_unique`, `is_constant`, `is_identifier_like`, `is_numeric_like_text`, `parse_failures`, numeric stats (mean, std, min, max, skew, IQR outlier count), `top_values` |
| `TargetProfile` | `kind`, `n_missing`, `n_unique`, `is_integer_valued`, `is_numeric_like_text`, `skew`, `class_fractions`, `minority_class_fraction` |
| `CoercionReport` | `column`, `n_converted`, `n_failed`, `failed_examples`, `unit` (the unit stripped, if any), `n_ranges` (values read as a range midpoint) |
| `TaskInference` | `task_type`, `target_column`, `needs_confirmation`, `reason`, `evidence`, `numeric_columns`, `categorical_columns`, `excluded_columns` |
| `PreprocessingConfig` | `numeric_imputation`, `categorical_imputation`, `categorical_encoding`, `unknown_category_handling`, `apply_scaling`, `scaling_method` (`standard` / `quantile`), `target_transform` (`none` / `log1p`). Same option names as Area A's `PreprocessingPlan` (minus `scaling_reason`); `scaling_method` and `target_transform` are new and not in the plan schema yet. |
| `SplitSummary` | `target_column`, `task_type`, `feature_columns`, `n_train`, `n_test`, `n_dropped_missing_target`, `test_size`, `random_state`, `stratified`, `note` |
| `DataSplit` (dataclass) | `X_train`, `X_test`, `y_train`, `y_test`, `summary` |
| `FitResult` | `estimator`, `task_type`, `best_params`, `n_combinations`, `cv_strategy`, `cv_folds`, `primary_metric`, `cv_scores` (name to `CVScore`: mean, std, folds), `train_scores` (name to mean train-fold score), `target_transform`, `fit_seconds` |
| `FittedModel` (dataclass) | `pipeline` (refit `Pipeline`), `result` |
| `EvaluationReport` | `estimator`, `task_type`, `n_test`, `metrics` (list of `Metric`: name, value, unavailable_reason), `cv_scores`, `primary_metric`, `train_scores` |
| `FeatureImportanceReport` | `estimator`, `method` (`impurity` / `coefficient` / None), `columns` and `encoded_features` (lists of `FeatureImportance`: feature, importance), `note`, `unavailable_reason` |
| `ModelDiagnostics` | `estimator`, `test_score`, `cv_mean`, `cv_std`, `cv_folds`, `train_score`, `improvement_over_baseline`, `beats_baseline`, `unstable_folds`, `overfitting`, `underfitting`, `test_matches_cv`, `notes` |
| `DiagnosticsReport` | `metric`, `higher_is_better`, `baseline`, `candidates` (ranked best first), `best`, `trade_offs`, `trustworthy`, `reasons` |

`DataSplit` and `FittedModel` hold DataFrames and a fitted pipeline, so they are
dataclasses, not JSON. Store their `summary` / `result` in state and logs.

## Behavior

### Development and final evaluation boundary

The harness fixes train/test row positions from the target before profiling feature
statistics. Missing-target rows are omitted, duplicate index labels remain safe, and
classification labels are used only to stratify the assignment when feasible. The
harness profiles development rows and learns numeric-text unit choices there; fitted
preprocessing remains inside each CV training fold. Final test rows are evaluated
after candidate settings are fixed and are not used to choose the reported winner.
The harness order:

```mermaid
flowchart LR
    load[load_csv] --> assign[assign_split_positions]
    assign -->|development rows| profile[profile_dataset]
    profile -->|development-fitted unit rules| coerce[coerce_numeric_columns]
    coerce --> profile
    profile --> infer[infer_task]
    infer -->|needs_confirmation| ask[ask_user, Area B]
    infer --> split[split_data]
    infer --> pre[build_preprocessor]
    split --> fit[search_and_fit]
    pre --> fit
    fit --> eval[evaluate]
    fit --> imp[feature_importances]
    eval --> diag[diagnose]
```

`search_and_fit` runs once for the baseline (`build_baseline`, no grid) and once per
candidate from the plan.

### `profile_dataset`
1. Rejects an empty frame, an unknown target, or a target name that appears twice.
2. Profiles each column by position, so duplicate names are still profiled.
   - Kind: numeric (non-bool numeric dtype), datetime, otherwise categorical.
   - Numeric: mean, std, min, max, skew (needs > 2 values), count outside 1.5 IQR.
   - Categorical: top 5 values. Flagged as numeric-like text when at least 95% of
     non-missing values parse as numbers after removing `$`, `,` and spaces.
   - Identifier-like: a text column with at least 90% unique values (in data with
     at least 20 rows), or an integer column counting 1, 2, 3, ... with no gaps.
3. Picks usable features, excluding the target and any column that is a duplicate
   name, constant, identifier-like, datetime, or numeric-like text. Each exclusion
   is recorded with its reason.
4. Profiles the target. Class fractions are reported when it has at most
   `max_categories` distinct values.
5. Writes observations (facts: size, duplicate rows, missingness, high cardinality,
   skew above 1, outliers, class balance) separately from recommendations (coerce
   numeric text, drop identifiers, rename duplicates, stratify when a class target's
   minority class is under 20% x 2 / `n_classes` (20% for two classes, 4% for ten),
   log-transform a numeric target with skew above 1).

### `infer_task`
| Evidence | Framing | `needs_confirmation` |
| -- | -- | -- |
| Text target, at most 20 classes | classification | no |
| Numeric target with exactly 2 values | classification | no |
| Integer target with 3 to 10 values | classification | yes (could be a count) |
| Any other numeric target | regression | no |
| User passes `task` | that task, after checking the target fits it | no |

The output lists the feature roles and excluded columns from the profile.

### `build_preprocessor`
- Numeric: `SimpleImputer` (median, mean, or constant 0), then, when `apply_scaling`
  is set, `StandardScaler` (`scaling_method="standard"`, the default) or
  `QuantileScaler` (`"quantile"`). `QuantileScaler` is a `QuantileTransformer` with
  `output_distribution="normal"` and `random_state=42` that silences sklearn's
  warning about lowering `n_quantiles` below 1000 on small data (sklearn lowers it
  either way). Quantile scaling tames heavy tails and outliers, but it is fit per CV
  fold like every other step, and on clean, near-normal data it can do worse than
  standard scaling.
- `target_transform` isn't used here; the ColumnTransformer only sees X. Pass it to
  `search_and_fit`.
- Categorical: cast to object dtype (profiling treats bool columns as categorical,
  and `SimpleImputer` rejects bool), then `SimpleImputer` (most frequent, or constant
  `__missing__`), then `OneHotEncoder(handle_unknown=...)` or `OrdinalEncoder`.
  Ordinal with "ignore" gives unseen categories the code -1.
- Columns not listed are dropped. The result is unfitted.

### `split_data`
1. Drops rows with a missing target and counts them.
2. Stratifies classification by default. If a class has a single row, or the test
   set would have fewer rows than there are classes, it splits without stratifying
   and says why in `note`. Forcing `stratify=True` in that case raises.
3. `train_test_split(test_size, random_state=seed)`; the policy is recorded in
   `SplitSummary`.

### `search_and_fit`
1. Looks up the estimator in the `ESTIMATORS` allow-list by name and task (Dummy,
   Ridge, Lasso, LogisticRegression, RandomForest). Anything else raises.
2. Checks every grid key against the estimator's real parameters, and checks the
   grid has at most `max_combinations` (10) combinations before fitting anything.
3. Builds `Pipeline([("prep", clone(preprocessor)), ("model", estimator)])`, so
   preprocessing is re-fit inside each CV training fold.
4. `GridSearchCV` with shuffled `KFold`, or `StratifiedKFold` when the split was
   stratified, seeded with the split's `random_state`. The first scorer picks the
   winner, which is refit on all of `X_train`.
5. Reports the best parameters and every metric's mean, std and per-fold values for
   the winner. Error metrics are flipped to positive and renamed (`mae`, `rmse`).
6. Also records the winner's mean score on the CV training folds
   (`return_train_score=True`) in `train_scores`, for the overfitting check in
   `diagnose`.

With `target_transform="log1p"` (regression only), the estimator is wrapped in
`TransformedTargetRegressor(func=np.log1p, inverse_func=np.expm1)`. It learns
`log1p(y)` and predicts back with `expm1`, so CV scores, test metrics and
predictions stay on the target's original scale and compare directly with an
untransformed run. Grid keys and `best_params` keep their plain names (`alpha`, not
`regressor__alpha`). It raises when the task is classification or any training
target is -1 or lower. `profile_dataset` already recommends it when the target's
skew is above 1; the plan decides whether to use it.

Default scoring: MAE, RMSE, R² for regression (MAE picks the winner); balanced
accuracy, accuracy, macro F1 for classification (balanced accuracy picks).

### `evaluate`
- Regression: `mae`, `rmse`, `r2` on `X_test`.
- Classification: `accuracy`, `balanced_accuracy`, `precision_macro`,
  `recall_macro`, `f1_macro`, `roc_auc`.
- Precision, recall and F1 are scored per class and then averaged. If any class's
  score is undefined (never predicted, or not in the test set), the metric is
  unavailable and names those classes. sklearn's own `average="macro"` with
  `zero_division=nan` silently leaves such a class out of the mean, which is why it
  isn't used.
- ROC-AUC uses `predict_proba`: binary scores the probability of `classes_[1]`,
  multiclass uses one-vs-rest. Unavailable with a reason when the test set has one
  class or the model has no `predict_proba`.
- Copies `primary_metric` and `train_scores` from the fit, so `diagnose` needs only
  evaluation reports.

### `feature_importances`
- RandomForest: `feature_importances_` (impurity). Ridge, Lasso, LogisticRegression:
  absolute `coef_`, averaged over classes for multiclass. Dummy models have none and
  come back with `unavailable_reason`.
- Encoded features are named by the preprocessor (`numeric__x`,
  `categorical__color_red`). `columns` adds each input column's one-hot outputs
  together, so every input column appears once. Both lists sum to 1 and are sorted
  most important first.
- Coefficient importances carry a `note`: they rank fairly only on standardized
  numeric features, and the note says so when `apply_scaling` is off.
- Reads the fitted model only. Nothing is refit and test rows aren't used.

### `diagnose`
Works on one metric: R² for regression and the search's primary metric for
classification by default, the same choice as the outcome gate. `mae` and `rmse` are
lower-is-better; every other metric is higher-is-better.

| Flag | Set when (0-to-1 scores) | Set when (error metrics) |
| -- | -- | -- |
| `unstable_folds` | CV std > 0.10 (the outcome gate's `FOLD_STD_LIMIT`) | CV std > 10% of the CV mean |
| `overfitting` | train score > CV mean + 0.15 | CV error > 1.5 x train error |
| `underfitting` | train score < baseline CV mean + 0.05 | train error >= 95% of baseline CV error |
| `test_matches_cv` (False) | test differs from CV mean by more than 2 std + 0.05 | ... by more than 2 std + 15% of the CV mean |

A flag is None when the scores it needs are missing. Candidates are ranked on the
test score; ones without a test score go last. The best candidate is `trustworthy`
only if it beats the baseline on the test score, none of its flags are set, and the
test set has at least 30 rows. Every failed condition is listed in `reasons`. Other
test metrics where a different candidate beats the best one are listed in
`trade_offs`, so the winner is never shown on one metric alone (FR-015).

## Failure modes
All raise `ValueError` with a message the user can act on (FR-003, FR-005).

| Situation | Raised by |
| -- | -- |
| Duplicate column names in the CSV header | `load_csv` |
| Empty frame, unknown target, duplicated target name | `profile_dataset` |
| Coercing a column that doesn't exist | `coerce_numeric_columns` |
| No target, empty or single-valued target | `infer_task` |
| Target is numbers stored as text (run `coerce_numeric_columns` first) | `infer_task` |
| Text target with more than 20 distinct values (free text or IDs) | `infer_task` |
| `task` override that the target can't support | `infer_task` |
| No usable feature columns left | `infer_task` |
| No feature columns, or a column in both lists | `build_preprocessor` |
| `test_size` outside (0, 1), framing columns missing, fewer than 4 rows with a target, forced stratification impossible | `split_data` |
| Estimator not on the allow-list or wrong for the task | `make_estimator`, `search_and_fit` |
| Unknown grid parameter, grid over budget, `cv_folds` < 2 | `search_and_fit` |
| `target_transform="log1p"` on classification, or a training target <= -1 | `search_and_fit` |
| Model and split disagree on task type | `evaluate` |
| No candidates, or candidates with a different task type from the baseline | `diagnose` |

Values that fail to parse in `coerce_numeric_columns` do not raise. They become
missing and are counted in `CoercionReport.n_failed`. That includes values with a
different unit from the rest of the column (`100 kWh` in a column of `cc`): the
column's unit is its most common one, and a bare number goes with any unit.

Numbers written as text are matched after lowercasing and removing commas and spaces:
an optional minus, an optional currency sign (`$`, `€`, `£`), a number, optionally a
range (`-`, an en dash, or `to`) and a second number, then an optional unit made of
letters, `/`, `%` or `°`. A column counts as numeric-like text when at least
`NUMERIC_LIKE_FRACTION` of its values match this way. On top of that:
- A range only counts when it goes up and has a unit or currency sign (`70-85 hp`,
  `$20,000 - $25,000`). So `2020-01` and `123-456` are not ranges and stay text.
- `k`, `m` and `b` after a currency amount are multipliers: `$900k` is 900000 and
  `$1.2M` is 1200000. Without a currency sign they're units (`1.2 m` stays metres).
- Two numbers separated only by a space (`12 34`) don't parse.

`search_and_fit` uses `error_score="raise"`, so a fit that fails inside CV raises
instead of being scored as NaN. Undefined metrics in `evaluate` never raise; they
come back with `value=None` and `unavailable_reason`.

## Configuration
Module constants, not CLI flags yet:

| Constant | Value | Where |
| -- | -- | -- |
| `NUMERIC_LIKE_FRACTION` | 0.95 | `eda.py` |
| `IDENTIFIER_UNIQUE_FRACTION` | 0.9 | `eda.py` |
| `MIN_ROWS_FOR_IDENTIFIER` | 20 | `eda.py` |
| `SKEW_WARNING` | 1.0 | `eda.py` |
| `IMBALANCE_THRESHOLD` | 0.2 for two classes, scaled by 2 / `n_classes` | `eda.py` (same rule as Area A's `is_imbalanced`) |
| `MAX_CLASSES` | 20 | `framing.py` |
| `AMBIGUOUS_MAX_CLASSES` | 10 | `framing.py` |
| `DEFAULT_SEED` | 42 | `preprocessing.py` |
| `DEFAULT_TEST_SIZE` | 0.2 | `preprocessing.py` |
| `MAX_PARAM_COMBINATIONS` | 10 | `modeling.py` |
| `DEFAULT_CV_FOLDS` | 3 | `modeling.py` |
| `DEFAULT_SCORING` | see `search_and_fit` above | `modeling.py` |
| `FOLD_STD_LIMIT`, `FOLD_RELATIVE_STD_LIMIT` | 0.10, 0.10 | `diagnostics.py` |
| `OVERFIT_GAP`, `OVERFIT_ERROR_RATIO` | 0.15, 1.5 | `diagnostics.py` |
| `UNDERFIT_MARGIN`, `UNDERFIT_ERROR_RATIO` | 0.05, 0.95 | `diagnostics.py` |
| `TEST_CV_TOLERANCE`, `TEST_CV_RELATIVE_TOLERANCE` | 0.05, 0.15 | `diagnostics.py` |
| `MIN_TRUSTED_TEST_ROWS` | 30 | `diagnostics.py` |

`max_categories`, `max_classes`, `test_size`, `seed`, `cv_folds`, `scoring` and
`max_combinations` are also function arguments. The seed for CV and estimators comes
from the split, so one `--seed` controls the whole run.

## Tests
- `tests/unit/test_tool_registry.py`: register, look up, reject duplicates.
- `tests/unit/test_eda.py`: BOM and leading-space handling, duplicate header
  rejection, currency coercion with failure counts, identifier / constant /
  numeric-text detection, duplicate rows and names, class balance and the stratify
  recommendation (including the multi-class line), the log-target recommendation,
  determinism, invalid inputs.
- `tests/unit/test_framing.py`: every framing rule in the table above, overrides,
  and every refusal.
- `tests/unit/test_preprocessing.py`: default and configured steps, unknown
  categories, quantile scaling (normal output, outlier tamed, no warning, ignored
  without scaling, fits and pickles), a bool feature through profile to `search_and_fit` (one-hot and
  ordinal) with a pickle round trip, split sizes and dropped targets, seeding,
  stratification and its fallback, invalid input.
- `tests/unit/test_modeling.py`: baselines, the allow-list, best params and fold
  scores, model beats baseline, reproducibility, budget and parameter checks, and a
  leakage check (NFR-002): the fitted imputer's median equals the training median,
  not the full-data median, and the caller's preprocessor is never fitted. Log
  target: better CV R² on a skewed target, predictions on the original scale, plain
  `best_params` names, works for the baseline and with `model__` keys, refused for
  classification and targets <= -1.
- `tests/unit/test_metrics.py`: regression and binary metrics, an undefined macro
  precision reported as unavailable (not 0, not dropped), ROC-AUC with one test
  class, task mismatch.
- `tests/unit/test_diagnostics.py`: importances rank the real signal first for
  RandomForest, Ridge and LogisticRegression, one-hot outputs add up per column,
  ordinal encoding, the unscaled-coefficient note, Dummy has none; every `diagnose`
  flag on both 0-to-1 and error metrics, ranking, trade-offs, missing scores, the
  small-test-set reason, bad input, and train scores recorded by a real fit.
- `tests/unit/test_leakage_and_reproducibility.py` (NFR-001, NFR-002):
  - Leakage: train and test rows are disjoint and aligned; the scaler's mean and
    std, the categorical imputer's mode and the one-hot categories all come from
    training rows only (a category seen only in test rows never becomes a column);
    a row-recording spy shows every CV fold fits preprocessing on that fold's
    training rows only, each training row is held out exactly once, the refit uses
    all of `X_train`, and no fit ever sees a test row.
  - Reproducibility: the same data and seed give the same split rows, `FitResult`
    (except `fit_seconds`), test metrics and predictions, for Ridge, RandomForest
    and LogisticRegression, regression and stratified classification; a different
    seed changes the split and the CV folds; shuffling the input rows changes the
    split, so reproducing a run needs the same file in the same order (the
    manifest's SHA-256 covers that).
- `tests/integration/test_ml_tools_pipeline.py` (`integration`): load to evaluate
  on the fixture with a baseline and two candidates, two runs give identical
  reports, all tools are registered, and `diagnose` on the fixture (too few test
  rows to trust).

All offline, using `tests/fixtures/cars_small.csv` or small in-memory frames.

## Known limitations
- Number parsing assumes `,` is a thousands separator, so a European decimal comma
  (`1,5 l`) reads as 15. Scientific notation in text (`1e5`) doesn't parse.
- A range is read as its midpoint, which hides how wide it was.
- These don't parse and count as failures: accounting negatives (`(500)`), ranges with
  no unit or currency sign (`-10 - -5`, `10-20`), space as a thousands separator
  (`1 200`), values with notes (`300 km/h (est.)`, `86 hp / 89 hp`), and money ranges
  with size suffixes (`$1M - $2M`).
- Datetime columns are profiled but always excluded from features.
- Group-aware or time-aware leakage (FR-011) is not detected.
- Identifier detection is a heuristic. A genuinely high-cardinality feature with
  90%+ unique values would be excluded.
- The thresholds are fixed constants, not yet exposed as budgets (NFR-009).
- No EDA artifact is written to disk; the graph and memory layer persist the profile.
- The fitted pipeline is returned in memory, not saved to disk (FR-013 persistence is
  open; it belongs with the artifact bundle, Areas D and E).
- Only `log1p` is offered as a target transform. Box-Cox / Yeo-Johnson targets aren't.
- On `tests/fixtures/cars_small.csv` (target skew 0.03) a log target makes Ridge
  worse (test R² 0.91 to 0.85), as expected for an unskewed target; its benefit is
  on skewed targets like the full car dataset in spike 0001.
- Group-aware and time-aware CV are not supported (`GroupKFold` in Area A's plan
  schema is rejected by the plan gate because no group column is configured).
- Search is `GridSearchCV` only. Each estimator grid is capped at 10 combinations,
  and the plan gate also caps the baseline plus all candidate grids at 10 combinations
  for the entire run. This corresponds to at most 50 CV fits and one refit per search
  (at most five searches). Supported parameter values have estimator-specific bounds; unsupported
  parameter names are rejected before fitting. Random forest searches bound trees to
  500 estimators and depth 40; defaults use 100 estimators and depth 20. Linear model
  iteration and regularization values are also bounded, and incompatible solver options
  are refused.
- LightGBM is in Area A's estimator list and the live planner prompt, but not on
  this allow-list yet. A plan that picks it fails in `search_and_fit` with a
  `ValueError` listing the allowed estimators.
- Importances are the model's own (impurity or coefficients), not permutation
  importance. Impurity importance favors high-cardinality features.
- The `diagnose` thresholds are fixed rules of thumb, not tuned per dataset.
- Default RandomForest nearly always gets `overfitting`: its train-fold score is close
  to 1 by design (on the synthetic test data, train R² ~0.97 against CV ~0.75), so an
  RF winner rarely comes back `trustworthy`. A wider gap for tree ensembles or the
  out-of-bag score instead of the train score would fix it; not done yet.
- With `target_transform="log1p"`, `feature_importances` reads the estimator inside
  the `TransformedTargetRegressor`, so the importances describe the model of
  `log1p(y)`.
- Neither the harness report nor the outcome gate reads `diagnose` or
  `feature_importances` yet; wiring them in belongs to Areas A, B and E.

## Changelog
- 2026-11-26: add pre-profile positional split assignment; fit feature profiles and
  numeric-text unit rules on development rows; score only the CV-selected winner and
  baseline on the final set (ADR 0006)
- 2026-11-27: validate supported CV/scoring and parameter options before fitting; bound
  the combined run grid and estimator costs; use the accepted CV primary metric for
  development selection (ADR 0007)
- 2026-09-29: scaffold created
- 2026-10-14: fixed docstring line length in tools.py
- 2026-10-14: filled in owner details, purpose, files, and registry interface
- 2026-10-14: status set to in progress; car dataset picked in spike 0001 (issue #8)
- 2026-10-14: added `load_csv`, `coerce_numeric_columns`, `profile_dataset`,
  `infer_task` and their result models; replaced the empty `tools.py` with
  `eda.py`, `framing.py` and `schemas.py` (issue #9)
- 2026-10-14: added `build_preprocessor`, `split_data`, `build_baseline`,
  `search_and_fit`, `evaluate` and their result models (issue #9)
- 2026-10-28: stratify recommendation scales its imbalance line with the class count,
  matching Area A; added `DatasetProfile.n_classes`
- 2026-11-17: categorical pipeline casts to object before imputing, so bool feature
  columns no longer crash `SimpleImputer` (PR #27 review)
- 2026-11-17: `feature_importances` and `diagnose` (FR-015); `search_and_fit` records
  train-fold scores and `evaluate` carries them with the primary metric (#53)
- 2026-11-17: `load_csv` takes an `encoding` (default unchanged), so the harness can read
  Windows-1252 files from Kaggle (Area E, #44)
- 2026-11-17: numbers stored as text can carry units and ranges (`963 hp`, `70-85 hp`,
  `$20,000 - $25,000`); one unit per column, recorded in `CoercionReport` (Area E, #44)
- 2026-11-18: review on #45: ranges need to go up and carry a unit or currency, so
  dates and codes stay text; `$900k` / `$1.2M` are multipliers; spaced numbers and the
  forms that don't parse are documented
- 2026-11-17: `PreprocessingConfig.scaling_method` (`quantile` uses `QuantileScaler`)
  and `target_transform`; `search_and_fit(target_transform="log1p")` fits on
  `log1p(y)` with metrics on the original scale (#54)
- 2026-11-17: leakage and reproducibility tests for every fitted preprocessing step
  and each CV fold (#56)
- 2026-11-23: `feature_importances` reads through the log1p `TransformedTargetRegressor`
  wrapper; RandomForest overfitting note in Known limitations (PR #58 review)
- 2026-12-07: status updated for the docs freeze
- 2026-12-08: with a fixed split, rows whose target turns missing after numeric coercion
  (unparseable `$` text) are dropped from both sides instead of reaching the fit as NaN
