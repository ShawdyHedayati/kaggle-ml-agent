"""Registry for serializing and restoring graph nodes in state snapshots.

Owner: Area D (Spencer).
Requirements: FR-019 (resume from checkpoint), NFR-005 (auditability).

A snapshot records which node runs next, so a paused or crashed run can restart
there. Graph nodes are dataclasses, which `json.dumps` cannot write, and flattening
one with its fields alone loses which class it was. The registry stores the node's
name next to its fields and keeps a table from name to class, so a snapshot can be
turned back into a live node on resume:

    {"node": "ask_user", "fields": {"question": "Which column is the target?"}}

The registry is built from the graph's own node list, which Area B passes in, so
the graph and resume cannot drift apart. This module never imports the graph.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping
from dataclasses import fields, is_dataclass
from typing import Any

NODE_KEY = "node"
FIELDS_KEY = "fields"


class NodeRegistryError(ValueError):
    """Base class for node registry errors."""


class UnregisteredNodeError(NodeRegistryError):
    """A node class, or a node name in a snapshot, is not in the registry."""


class DuplicateNodeError(NodeRegistryError):
    """Two different classes claim the same node name."""


class NodeEncodeError(NodeRegistryError):
    """A node's fields cannot be written to JSON."""


class NodeDecodeError(NodeRegistryError):
    """A saved node is malformed or its fields no longer fit the node's class."""


def node_name(cls: type) -> str:
    """Return the name a node class is saved under.

    Uses the class's `get_node_id()` when it has one (pydantic-graph nodes do, and
    Area B's nodes return their snake_case stage name, matching `NODE_ORDER`).
    Otherwise uses the class name.

    Args:
        cls: The node class.

    Returns:
        The stable name used in snapshots.
    """
    get_node_id = getattr(cls, "get_node_id", None)
    return str(get_node_id()) if callable(get_node_id) else cls.__name__


class NodeRegistry[N]:
    """Maps node names to node classes and converts nodes to and from JSON.

    Build it once from the graph's node list, for example
    `NodeRegistry[WorkflowNode](_NODES)`, and use it on both sides of a snapshot:
    `encode_pending` before `RunStore.save_snapshot`, `decode_pending` after
    `RunStore.load_pending`.

    A node must be a dataclass whose init fields hold JSON values (str, int, float,
    bool, None, and lists or dicts of those). It must be rebuildable from those fields
    alone, because anything else it holds is lost on resume.
    """

    def __init__(self: NodeRegistry[N], nodes: Iterable[type[N]] = ()) -> None:
        """Create a registry holding `nodes`.

        Args:
            nodes: The node classes to register, usually the graph's full node list.

        Raises:
            TypeError: If a class is not a dataclass.
            DuplicateNodeError: If two different classes share a node name.
        """
        self._by_name: dict[str, type[N]] = {}
        for cls in nodes:
            self.register(cls)

    def register(self: NodeRegistry[N], cls: type[N]) -> type[N]:
        """Add a node class. Registering the same class twice is a no-op.

        Args:
            cls: The node class.

        Returns:
            The class, unchanged.

        Raises:
            TypeError: If `cls` is not a dataclass.
            DuplicateNodeError: If a different class already uses the same name. A
                snapshot would otherwise decode into the wrong class.
        """
        # Check a separate reference: some mypy versions narrow `cls` itself to
        # type[DataclassInstance] after is_dataclass(), which no longer matches type[N].
        checked: object = cls
        if not is_dataclass(checked):
            raise TypeError(
                f"{cls.__qualname__} is not a dataclass, so it cannot be saved in a "
                "snapshot. Add @dataclass to it."
            )
        name = node_name(cls)
        existing = self._by_name.get(name)
        if existing is not None and existing is not cls:
            raise DuplicateNodeError(
                f"Node name {name!r} already maps to {existing.__module__}."
                f"{existing.__qualname__}; cannot also map it to {cls.__module__}."
                f"{cls.__qualname__}."
            )
        self._by_name[name] = cls
        return cls

    def names(self: NodeRegistry[N]) -> set[str]:
        """Return the names of all registered nodes."""
        return set(self._by_name)

    def encode(self: NodeRegistry[N], node: N) -> dict[str, Any]:
        """Turn a node into a JSON-safe dict.

        Only init fields are saved, because those are what the class needs to be
        rebuilt. Class variables (like a node's stage `name`) are not fields.

        Args:
            node: A node instance whose class is registered.

        Returns:
            `{"node": <name>, "fields": {...}}`, a fresh copy independent of `node`.

        Raises:
            UnregisteredNodeError: If the node's class is not registered.
            NodeEncodeError: If a field is not a JSON value. Checked here so the
                problem shows up when saving, not when resuming after a crash.
        """
        cls = type(node)
        name = node_name(cls)
        if self._by_name.get(name) is not cls:
            raise UnregisteredNodeError(
                f"{cls.__module__}.{cls.__qualname__} is not registered, so a run that "
                "stops before this node could not resume. Add it to the node list."
            )
        if not is_dataclass(node):
            raise NodeEncodeError(f"{name!r} is not a dataclass instance.")
        values = {f.name: getattr(node, f.name) for f in fields(node) if f.init}
        try:
            # The round trip both checks every value and copies it.
            saved = json.loads(json.dumps(values, allow_nan=False))
        except (TypeError, ValueError) as exc:
            raise NodeEncodeError(f"Node {name!r} has a field that is not JSON: {exc}") from exc
        return {NODE_KEY: name, FIELDS_KEY: saved}

    def decode(self: NodeRegistry[N], blob: Mapping[str, Any]) -> N:
        """Rebuild a node from a dict made by `encode`.

        Args:
            blob: `{"node": <name>, "fields": {...}}`.

        Returns:
            A new node instance.

        Raises:
            UnregisteredNodeError: If no registered class has that name. The snapshot
                was probably written by a different version of the graph.
            NodeDecodeError: If `blob` is malformed or its fields do not fit the class.
        """
        name = blob.get(NODE_KEY)
        values = blob.get(FIELDS_KEY)
        if not isinstance(name, str) or not isinstance(values, dict):
            raise NodeDecodeError(f"Malformed saved node: {blob!r}")
        cls = self._by_name.get(name)
        if cls is None:
            raise UnregisteredNodeError(
                f"Snapshot references node {name!r}, which this build does not define. "
                "It was probably written by a different version of the graph."
            )
        try:
            return cls(**values)
        except TypeError as exc:
            raise NodeDecodeError(f"Saved fields do not fit node {name!r}: {exc}") from exc

    def encode_pending(self: NodeRegistry[N], nodes: Iterable[N]) -> list[dict[str, Any]]:
        """Encode the nodes that run next, for `RunStore.save_snapshot(state, pending)`.

        Args:
            nodes: The pending nodes, in order.

        Returns:
            One encoded dict per node.
        """
        return [self.encode(node) for node in nodes]

    def decode_pending(self: NodeRegistry[N], blobs: Iterable[Mapping[str, Any]]) -> list[N]:
        """Decode the result of `RunStore.load_pending` back into nodes.

        Args:
            blobs: Dicts made by `encode_pending`.

        Returns:
            The pending nodes, in the same order.
        """
        return [self.decode(blob) for blob in blobs]
