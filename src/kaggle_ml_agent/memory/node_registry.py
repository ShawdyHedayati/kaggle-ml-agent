"""Registry for serializing and restoring graph nodes in state snapshots.

Owner: Area D (Spencer).
Requirements: FR-019 (resume from checkpoint), NFR-005 (auditability).

Snapshots store which node a run is on plus that node's data. This registry maps a
stable node name to its class so a snapshot can be turned back into a live node on
resume. Node classes come from Area B's `agents/workflow_graph.py`.
"""

from __future__ import annotations

# TODO(area-d): register_node(name)(cls), serialize_node(node) -> dict, restore_node(data)
