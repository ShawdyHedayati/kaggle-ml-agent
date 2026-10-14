"""Deterministic ML toolbox (Area C, Kyle).

Modules:
    tools: EDA, preprocessing, splitting, fitting, metrics.
    registry: @register_tool extension point used by the graph (and later FastMCP).

Split `tools.py` into more modules (eda.py, preprocessing.py, models.py, metrics.py)
as it grows. Keep everything pure and callable without the graph.
"""
