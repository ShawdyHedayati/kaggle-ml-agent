from __future__ import annotations

import argparse
import asyncio
import json
from dataclasses import asdict, dataclass
from pathlib import Path

# PYDANTIC VERSION  (2.56.0)
from pydantic import BaseModel, Field
from pydantic_graph import BaseNode, End, GraphBuilder, GraphRunContext
from pydantic_graph.graph_builder import GraphTaskRequest

SNAPSHOT = Path("spike_snapshot.json")
MAX_REVISIONS = 3


class SpikeState(BaseModel):
    dataset: str
    target: str | None = None
    plan_revisions: int = 0
    history: list[str] = Field(default_factory=list)


@dataclass
class Ingest(BaseNode[SpikeState, None, str]):
    async def run(self, ctx: GraphRunContext[SpikeState, None]) -> AskUser | Plan:
        ctx.state.history.append("ingest")
        if ctx.state.target is None:
            return AskUser(question="Which column is the target?")
        return Plan()


@dataclass
class AskUser(BaseNode[SpikeState, None, str]):
    question: str = ""

    async def run(self, ctx: GraphRunContext[SpikeState, None]) -> Plan:
        ctx.state.history.append(f"ask_user -> {ctx.state.target}")
        return Plan()


@dataclass
class Plan(BaseNode[SpikeState, None, str]):
    feedback: str | None = None

    async def run(self, ctx: GraphRunContext[SpikeState, None]) -> Review:
        ctx.state.history.append(f"plan (feedback={self.feedback})")
        return Review(plan_quality=ctx.state.plan_revisions)  # fake planner


@dataclass
class Review(BaseNode[SpikeState, None, str]):
    plan_quality: int = 0

    async def run(self, ctx: GraphRunContext[SpikeState, None]) -> Plan | End[str]:
        ctx.state.history.append(f"review (quality={self.plan_quality})")
        if self.plan_quality >= 2:
            return End("accepted")
        if ctx.state.plan_revisions + 1 >= MAX_REVISIONS:
            return End("rejected: retries exhausted")
        ctx.state.plan_revisions += 1
        return Plan(feedback="add a baseline model")


g = GraphBuilder(state_type=SpikeState, output_type=str)
g.add(
    g.edge_from(g.start_node).to(Ingest),
    g.node(Ingest),
    g.node(AskUser),
    g.node(Plan),
    g.node(Review),
)
graph = g.build()
NODES = {cls.get_node_id(): cls for cls in (Ingest, AskUser, Plan, Review)}


def save(state: SpikeState, node: BaseNode) -> None:
    SNAPSHOT.write_text(
        json.dumps(
            {
                "state": state.model_dump(),
                "next_node": {"id": node.get_node_id(), "data": asdict(node)},
            },
            indent=2,
        )
    )


def load() -> tuple[SpikeState, BaseNode]:
    raw = json.loads(SNAPSHOT.read_text())
    node_cls = NODES[raw["next_node"]["id"]]
    return SpikeState.model_validate(raw["state"]), node_cls(**raw["next_node"]["data"])


async def drive(state: SpikeState, resume_node: BaseNode | None) -> str | None:
    async with graph.iter(state=state, inputs=Ingest()) as run:
        if resume_node is not None:
            first = (await anext(run))[0]  # must step once before redirecting
            run.override_next(
                [GraphTaskRequest(resume_node.get_node_id(), resume_node, first.fork_stack)]
            )
        async for tasks in run:
            if isinstance(tasks, list):
                for t in tasks:
                    print(f"  next -> {t.node_id} {t.inputs}")
                    if isinstance(t.inputs, AskUser) and state.target is None:
                        save(state, t.inputs)
                        print(f"PAUSED: {t.inputs.question}")
                        return None
        return run.output


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--answer")
    args = p.parse_args()
    if args.answer and SNAPSHOT.exists():
        state, node = load()
        state.target = args.answer
        print(f"RESUMING at {node.get_node_id()}")
    else:
        state, node = SpikeState(dataset="cars_small.csv"), None
    result = asyncio.run(drive(state, node))
    if result is not None:
        print("RESULT:", result, *state.history, sep="\n  ")
        SNAPSHOT.unlink(missing_ok=True)


if __name__ == "__main__":
    print(graph.render())
    main()
