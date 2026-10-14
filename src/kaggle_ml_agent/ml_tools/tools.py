"""Deterministic ML toolbox: EDA, preprocessing, splitting, fitting, metrics.

Owner: Area C (Kyle).
Requirements: FR-001..FR-015, NFR-002 (leakage), NFR-004 (seed 42).

Rules:
    * Pure functions with typed inputs/outputs. Callable without the graph.
    * All preprocessing lives inside sklearn Pipeline/ColumnTransformer (fit on train only).
    * Every model run includes a Dummy baseline.
    * Search budget: <= 10 param combos, 3-fold CV.
    * Register public tools with @register_tool (ml_tools/registry.py) so the graph
      (and later FastMCP) can find them.
"""

from __future__ import annotations

# TODO(student3): profile_dataset, infer_task, build_preprocessor, split_data,
#   search_and_fit, evaluate, balanced_min_precision_recall (proposal section 3).
