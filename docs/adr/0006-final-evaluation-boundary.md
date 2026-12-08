# 0006: Lock model decisions before final evaluation

- Status: Accepted
- Date: 2026-11-26
- Deciders: capstone workflow maintainers
- Requirements: FR-009, FR-011, FR-014, FR-016, NFR-002, NFR-003

## Context

The current workflow profiles all rows before splitting and lets an outcome review
route back to the planner after test metrics are known. This allows held-out feature
statistics to influence planning and allows final labels to affect revisions. The
sponsor matrix requires leakage-safe evaluation but does not say whether a weak final
score must be rejected.

## Options considered

1. Keep test metrics in the revision loop. This can improve a score, but repeatedly
   adapts decisions to the held-out labels and invalidates the final estimate.
2. Fix row membership before feature profiling, select with development CV, then make
   final evaluation terminal. This preserves an untouched test set and provides a
   clear accept/reject decision.

## Decision

Use option 2. Assign row positions with the configured seed and fixed 80/20 policy
before feature profiling. Target values may be inspected only for task resolution,
missing-target removal, and valid stratification. Feature profiles, numeric-text unit
choices, planner input, preprocessing fits, target-transform selection, and winner
selection are based on development rows or folds. The final evaluation records
diagnostics and may yield a terminal rejection; it never triggers a planner call or
another fit. The selected winner is ranked by development CV, with deterministic
plan-order tie-breaking.

## Consequences

- Final test performance may be poor. The run keeps its evidence and is rejected when
  the deterministic outcome gate finds a failure; no final score is optimized away.
- Development CV and final metrics answer different questions and must remain labeled
  separately in reports.
- The fixed split policy is not a planner choice. A proposal that disagrees with the
  seed, 80/20 size, or task stratification is rejected by the plan gate.
- Tiny or rare-class development partitions may be unusable; failure should be
  explicit rather than repaired using final test labels.
