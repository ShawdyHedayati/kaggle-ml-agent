from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import ClassVar

import pytest
from pydantic_graph import BaseNode, End, GraphRunContext

from kaggle_ml_agent.agents.models import RunConfig, WorkflowState
from kaggle_ml_agent.memory.jsonl_memory import JsonlRunStore
from kaggle_ml_agent.memory.node_registry import (
    DuplicateNodeError,
    NodeDecodeError,
    NodeEncodeError,
    NodeRegistry,
    UnregisteredNodeError,
    node_name,
)


@dataclass
class Plan:
    feedback: str | None = None


@dataclass
class AskUser:
    # Shaped like Area B's nodes: a ClassVar stage name returned by get_node_id().
    name: ClassVar[str] = "ask_user"
    question: str = ""

    @classmethod
    def get_node_id(cls):
        return cls.name


@dataclass
class Review(BaseNode[None, None, str]):
    plan_quality: int = 0

    async def run(self, ctx: GraphRunContext[None, None]) -> End[str]:
        return End("accepted")


@pytest.fixture
def registry():
    return NodeRegistry([Plan, AskUser, Review])


def test_round_trip_plain_dataclass(registry):
    node = Plan(feedback="add a baseline model")
    assert registry.decode(registry.encode(node)) == node


def test_name_comes_from_get_node_id_and_classvars_are_not_saved(registry):
    blob = registry.encode(AskUser(question="Which column is the target?"))
    assert blob == {"node": "ask_user", "fields": {"question": "Which column is the target?"}}


def test_round_trip_pydantic_graph_node(registry):
    blob = registry.encode(Review(plan_quality=2))
    assert blob["node"] == node_name(Review) == "Review"
    restored = registry.decode(blob)
    assert isinstance(restored, Review)
    assert restored.plan_quality == 2


def test_names_lists_registered_nodes(registry):
    assert registry.names() == {"Plan", "ask_user", "Review"}


def test_pending_round_trips_through_run_store(registry, tmp_path):
    nodes = [AskUser(question="Which column is the target?"), Plan()]
    with JsonlRunStore(tmp_path) as store:
        store.create_run("r1")
        state = WorkflowState(run_id="r1", config=RunConfig(dataset="x.csv"))
        store.save_snapshot(state, registry.encode_pending(nodes))
    with JsonlRunStore(tmp_path) as fresh:
        assert registry.decode_pending(fresh.load_pending("r1")) == nodes


def test_encode_returns_a_copy(registry):
    node = Plan(feedback="a")
    blob = registry.encode(node)
    node.feedback = "b"
    assert blob["fields"]["feedback"] == "a"


def test_only_init_fields_are_saved():
    @dataclass
    class WithDerived:
        x: int = 1
        cached: int = field(default=0, init=False)

    registry = NodeRegistry([WithDerived])
    blob = registry.encode(WithDerived(x=3))
    assert blob["fields"] == {"x": 3}
    assert registry.decode(blob).x == 3


def test_registering_same_class_twice_is_fine():
    registry = NodeRegistry([Plan, Plan])
    assert registry.names() == {"Plan"}


def test_duplicate_name_from_different_class_raises():
    @dataclass
    class AnotherAskUser:
        # Different class, same node name as AskUser.
        @classmethod
        def get_node_id(cls):
            return "ask_user"

    with pytest.raises(DuplicateNodeError, match="ask_user"):
        NodeRegistry([AskUser, AnotherAskUser])


def test_non_dataclass_is_rejected_on_register():
    class NotADataclass:
        pass

    with pytest.raises(TypeError, match="not a dataclass"):
        NodeRegistry([NotADataclass])


def test_encoding_unregistered_node_raises():
    with pytest.raises(UnregisteredNodeError):
        NodeRegistry([Plan]).encode(AskUser())


@pytest.mark.parametrize("bad", [object(), {1, 2}, math.nan])
def test_non_json_field_fails_at_encode(bad):
    @dataclass
    class Holder:
        value: object = None

    with pytest.raises(NodeEncodeError, match="Holder"):
        NodeRegistry([Holder]).encode(Holder(value=bad))


def test_unknown_node_name_raises_on_decode(registry):
    with pytest.raises(UnregisteredNodeError, match="Missing"):
        registry.decode({"node": "Missing", "fields": {}})


def test_fields_that_no_longer_fit_raise_on_decode(registry):
    with pytest.raises(NodeDecodeError, match="Plan"):
        registry.decode({"node": "Plan", "fields": {"removed_field": 1}})


@pytest.mark.parametrize(
    "blob", [{}, {"node": "Plan"}, {"node": 1, "fields": {}}, {"node": "Plan", "fields": []}]
)
def test_malformed_blob_raises_on_decode(registry, blob):
    with pytest.raises(NodeDecodeError):
        registry.decode(blob)
