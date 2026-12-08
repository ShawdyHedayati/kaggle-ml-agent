# 0007: Validate and account for the execution plan

- Status: Accepted
- Date: 2026-11-27
- Deciders: capstone workflow maintainers
- Requirements: FR-008, FR-011, FR-012, FR-022, NFR-007, NFR-009

## Context

The planner contract described options the executor ignored or did not support.
`GroupKFold` and `RandomizedSearchCV` could pass the schema, feature exclusions were
checked but not applied, grids were capped per candidate rather than per run, and the
summary did not show the effective split or search workload. Parameter names were
checked only when an individual search started, so a costly later candidate could be
discovered after earlier models had already fitted.

## Decision

Keep the current sklearn executor and make the plan gate validate its actual contract
before any fit. Support `GridSearchCV` with `KFold` or `StratifiedKFold`, validate
scorers against task, class balance, and metrics the outcome gate compares, verify the
target and task, and
apply validated feature exclusions to the effective framing. Validate every candidate
parameter name, value type, and estimator-specific cost bound before execution.

The total budget is 10 parameter combinations per run, including one combination for
the dummy baseline and every candidate combination. Each combination reserves one fit
per CV fold. Each model search, including the baseline, reserves one refit. A failed
search is charged its full planned reservation, including the refit; this conservative
rule is stable even when sklearn stops on the first failed fold.

Inputs are limited to 50 MB (50,000,000 bytes) per CSV, 50,000 data rows, and 500 columns. Local and
cached files are size-checked before hashing and loading, then streamed once to validate
row and column counts before pandas loads them. Kaggle downloads are retained as zip
archives until the compressed size and total uncompressed size are checked. The Kaggle
API has no transfer-size parameter, so the transfer itself cannot be interrupted at the
limit; extraction is bounded before files are written.

The run summary and report record the effective split, CV method and folds, planned,
charged, and completed combinations, CV fits and refits, and started and successful
searches. The cap allows at most 50 CV fits plus one refit for each started model search
at five folds.

## Consequences

- Invalid settings are rejected with actionable gate evidence before model fitting.
- Candidate exclusions and parameter options now affect the actual sklearn objects.
- A run cannot spend more than 10 planned combinations, regardless of candidate count.
- Reported charges may exceed the number of estimator fits physically completed by a
  failed search, because each failed attempt is charged its full reservation.
- The Kaggle client may transfer an oversized compressed archive before the harness can
  inspect it, but it will not expand that archive beyond the configured bound.
