"""Deterministic ML toolbox (Area C, Kyle).

Modules:
    eda: load_csv, coerce_numeric_columns, profile_dataset (FR-003, FR-004).
    framing: infer_task (FR-005).
    schemas: typed results the tools return.
    registry: @register_tool extension point used by the graph (and later FastMCP).

Importing this package imports every tool module, so each tool is registered once
and `registry.list_tools()` shows all of them. Keep everything pure and callable
without the graph.
"""

from . import eda, framing

__all__ = ["eda", "framing"]
