"""Registry of deterministic tools the workflow is allowed to call.

Owner: Area C (Kyle).

This is the extension point: new tools are added by decorating a function, not
by editing the graph. The same registry can later be exposed through FastMCP.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, TypeVar

F = TypeVar("F", bound=Callable[..., Any])

_REGISTRY: dict[str, Callable[..., Any]] = {}


def register_tool(name: str) -> Callable[[F], F]:
    """Register a function as a named workflow tool.

    Args:
        name: Unique tool name used by the graph and supervisors.

    Returns:
        Decorator that registers and returns the original function.

    Raises:
        ValueError: If the name is already registered.
    """

    def decorator(func: F) -> F:
        if name in _REGISTRY:
            raise ValueError(f"Tool '{name}' is already registered")
        _REGISTRY[name] = func
        return func

    return decorator


def get_tool(name: str) -> Callable[..., Any]:
    """Look up a registered tool.

    Args:
        name: Registered tool name.

    Returns:
        The registered callable.

    Raises:
        KeyError: If no tool has that name.
    """
    return _REGISTRY[name]


def list_tools() -> list[str]:
    """Return all registered tool names, sorted."""
    return sorted(_REGISTRY)
