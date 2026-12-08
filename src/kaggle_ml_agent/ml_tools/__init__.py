"""Deterministic ML toolbox (Area C, Kyle).

Modules:
    eda: load_csv, coerce_numeric_columns, profile_dataset (FR-003, FR-004).
    framing: infer_task (FR-005).
    preprocessing: build_preprocessor, split_data (FR-009 to FR-011).
    modeling: build_baseline, search_and_fit (FR-007, FR-012, FR-013).
    metrics: evaluate (FR-014).
    diagnostics: feature_importances, diagnose (FR-015).
    schemas: typed results the tools return.
    registry: @register_tool extension point used by the graph (and later FastMCP).

Importing this package imports every tool module, so each tool is registered once
and `registry.list_tools()` shows all of them. Keep everything pure and callable
without the graph.
"""

from . import diagnostics, eda, framing, metrics, modeling, preprocessing

__all__ = ["diagnostics", "eda", "framing", "metrics", "modeling", "preprocessing"]
