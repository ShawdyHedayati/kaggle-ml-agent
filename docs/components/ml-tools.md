# Scikit-Learn ML Tools

- Owner: Area C (Kyle)
- Status: In progress (loading, profiling and task framing implemented; preprocessing,
  splitting, fitting and metrics not implemented yet)
- Requirements: FR-003, FR-004, FR-005, FR-007, FR-009 to FR-015, NFR-002, NFR-004

## Purpose
The deterministic ML executor. It profiles the dataset (schema checks and EDA),
frames the task as regression or classification, builds leakage-safe preprocessing
inside sklearn `Pipeline` / `ColumnTransformer`, splits the data with a recorded seed
(`random_state=42`), fits a Dummy baseline plus a bounded search (<= 10 param combos,
3-fold CV), and computes metrics and diagnostics. Every tool is a pure, typed function
registered with `@register_tool` so the graph can call it by name.

It is not responsible for deciding *which* plan to run (Area A proposes, gates
validate), sequencing steps (Area B graph), logging or persistence (Area D), or
downloading data (Area E). It never executes LLM-generated code.

## Files
- `ml_tools/registry.py`: `register_tool`, `get_tool`, `list_tools`
- `ml_tools/schemas.py`: Pydantic result models (`DatasetProfile`, `ColumnProfile`,
  `TargetProfile`, `CoercionReport`, `TaskInference`)
- `ml_tools/eda.py`: `load_csv`, `coerce_numeric_columns`, `profile_dataset`
- `ml_tools/framing.py`: `infer_task`
- `ml_tools/__init__.py`: imports every tool module so all tools are registered
- Not implemented yet (issue #9, next PR): `build_preprocessor`, `split_data`,
  `build_baseline`, `search_and_fit`, `evaluate`. `balanced_min_precision_recall` is
  Sprint 2.

## Public interface
| Function / class | Signature | Notes |
| -- | -- | -- |
| `register_tool` | `(name: str) -> Callable[[F], F]` | Decorator; raises `ValueError` on duplicate name |
| `get_tool` | `(name: str) -> Callable[..., Any]` | Raises `KeyError` if unknown |
| `list_tools` | `() -> list[str]` | Sorted registered names |
| `load_csv` | `(path: str \| Path) -> pd.DataFrame` | Strips a UTF-8 BOM and spaces after delimiters. Raises `ValueError` on duplicate header names. |
| `coerce_numeric_columns` | `(df, columns: list[str]) -> tuple[pd.DataFrame, list[CoercionReport]]` | Strips `$`, `,` and spaces, converts to float. Returns a copy. |
| `profile_dataset` | `(df, target: str \| None = None, max_categories: int = 20) -> DatasetProfile` | FR-003 schema checks + FR-004 EDA. |
| `infer_task` | `(profile, task: TaskType \| None = None, max_classes: int = 20) -> TaskInference` | FR-005 framing with evidence. |

Registered tool names: `load_csv`, `coerce_numeric_columns`, `profile_dataset`,
`infer_task`.

## Inputs and outputs
- Consumes `TaskType` from `agents/models.py` and pandas DataFrames.
- Produces the models in `ml_tools/schemas.py`. They are local to this area for now
  ([ADR 0003](../adr/0003-ml-tool-result-models.md)). `DatasetProfile` has the same
  field names as Area A's placeholder `ProfileInput` (`target_column`,
  `numeric_columns`, `categorical_columns`, `n_rows`, `minority_class_fraction`,
  `n_classes`, `has_missing_values`). The task type comes from
  `TaskInference.task_type`.

| Model | Key fields |
| -- | -- |
| `DatasetProfile` | `n_rows`, `n_columns`, `columns`, `duplicate_column_names`, `n_duplicate_rows`, `constant_columns`, `identifier_columns`, `numeric_like_text_columns`, `target`, `numeric_columns`, `categorical_columns`, `excluded_columns` (name to reason), `has_missing_values`, `minority_class_fraction`, `n_classes`, `observations`, `recommendations` |
| `ColumnProfile` | `kind` (numeric / categorical / datetime), missingness, `n_unique`, `is_constant`, `is_identifier_like`, `is_numeric_like_text`, `parse_failures`, numeric stats (mean, std, min, max, skew, IQR outlier count), `top_values` |
| `TargetProfile` | `kind`, `n_missing`, `n_unique`, `is_integer_valued`, `is_numeric_like_text`, `skew`, `class_fractions`, `minority_class_fraction` |
| `TaskInference` | `task_type`, `target_column`, `needs_confirmation`, `reason`, `evidence`, `numeric_columns`, `categorical_columns`, `excluded_columns` |

## Behavior
The intended order, which the graph (Area B) will run:

```mermaid
flowchart LR
    load[load_csv] --> profile[profile_dataset]
    profile -->|numeric_like_text_columns| coerce[coerce_numeric_columns]
    coerce --> profile
    profile --> infer[infer_task]
    infer -->|needs_confirmation| ask[ask_user, Area B]
```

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

Values that fail to parse in `coerce_numeric_columns` do not raise. They become
missing and are counted in `CoercionReport.n_failed`.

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

`max_categories` and `max_classes` are also function arguments.

## Tests
- `tests/unit/test_tool_registry.py`: register, look up, reject duplicates.
- `tests/unit/test_eda.py`: BOM and leading-space handling, duplicate header
  rejection, currency coercion with failure counts, identifier / constant /
  numeric-text detection, duplicate rows and names, class balance and the stratify
  recommendation (including the multi-class line), the log-target recommendation,
  determinism, invalid inputs.
- `tests/unit/test_framing.py`: every framing rule in the table above, overrides,
  and every refusal.

All offline, using `tests/fixtures/cars_small.csv` or small in-memory frames.

## Known limitations
- Datetime columns are profiled but always excluded from features.
- Group-aware or time-aware leakage (FR-011) is not detected.
- Identifier detection is a heuristic. A genuinely high-cardinality feature with
  90%+ unique values would be excluded.
- The thresholds are fixed constants, not yet exposed as budgets (NFR-009).
- No EDA artifact is written to disk; the graph and memory layer persist the profile.

## Changelog
- 2026-09-29: scaffold created
- 2026-10-14: fixed docstring line length in tools.py
- 2026-10-14: filled in owner details, purpose, files, and registry interface
- 2026-10-14: status set to in progress; car dataset picked in spike 0001 (issue #8)
- 2026-10-14: added `load_csv`, `coerce_numeric_columns`, `profile_dataset`,
  `infer_task` and their result models; replaced the empty `tools.py` with
  `eda.py`, `framing.py` and `schemas.py` (issue #9)
- 2026-10-28: stratify recommendation scales its imbalance line with the class count,
  matching Area A; added `DatasetProfile.n_classes`
