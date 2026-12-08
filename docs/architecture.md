# Architecture

> Status: final design for the Fall 2026 term (docs freeze, 2026-12-07). Update this file
> in the same PR as any change that makes it wrong.

## Layers

Dependencies only point **down**. Lower layers never import from higher ones.

```mermaid
flowchart TD
    CLI["cli.py / workflow_harness.py<br/>(interface)"] --> GRAPH
    GRAPH["workflow_graph.py<br/>(orchestration)"] --> SUP["supervisors.py / plan_generator.py<br/>(LLM, proposals only)"]
    GRAPH --> TOOLS["ml_tools/ package via registry.py<br/>(deterministic execution)"]
    GRAPH --> MEM["memory/<br/>(events, snapshots, compaction)"]
    SUP --> CONTRACTS
    TOOLS --> CONTRACTS
    MEM --> CONTRACTS
    GRAPH --> CONTRACTS["agents/models.py<br/>(typed contracts)"]
```

| Layer | Can do | Cannot do |
| -- | -- | -- |
| Interface | parse input, show output, choose provider | contain ML or graph logic |
| Orchestration | sequence nodes, count retries, route on decisions | compute stats or fit models itself |
| LLM | propose plans, explain, critique (typed output) | fit, mutate data, choose final metrics, publish |
| Deterministic tools (`ml_tools/`) | EDA, preprocessing, fit, predict, score | call the LLM |
| Memory | log, snapshot, compact, resume | change run results |
| Contracts | define shapes | import anything above them |

## Workflow states

```mermaid
stateDiagram-v2
    [*] --> ingest
    ingest --> profile
    profile --> frame_task
    frame_task --> ask_user: target/task ambiguous
    ask_user --> frame_task
    frame_task --> plan
    plan --> review_plan
    review_plan --> plan: revise (bounded)
    review_plan --> rejected: reject / retries exhausted
    review_plan --> prepare_and_search: accept
    prepare_and_search --> evaluate
    evaluate --> review_result
    review_result --> plan: revise (R² < 0, error)
    review_result --> rejected: reject / retries exhausted
    review_result --> persist: accept
    persist --> [*]
    rejected --> [*]
```

Supervisor gates map onto this: **plan** gate = `review_plan`, **pre-execution** gate runs
before `prepare_and_search`, **outcome** gate = `review_result`, **final answer** gate runs
inside `persist` before the summary is shown.

## Run artifacts

```
artifacts/<run_id>/
  manifest.json            input file identity, encoding, size, and SHA-256
  execution_memory.jsonl   append-only events
  scratchpad.json          latest WorkflowState snapshot
  summary.json             effective plan, execution, evaluations, reviews, outcome
  report.md                human-readable run result
  evidence.json            versions, lock/input digests, metrics, artifact hashes
```

`evidence.json` hashes finalized artifacts and excludes itself and the append-only
event log. See [ADR 0008](adr/0008-verifiable-run-evidence.md) and the
[CLI harness artifact guide](components/cli-harness.md) for the verification procedure.

## Designed for expansion

We're building within our means, but these seams let the system grow without rewrites:

| Seam | How to extend |
| -- | -- |
| New ML tool | write a function, decorate with `@register_tool` |
| New model family | add to the planner's allowed set + a tool; graph unchanged |
| New LLM provider | pydantic-ai model string; no code outside `plan_generator.py` / `supervisors.py` |
| New storage backend | implement the `RunStore` protocol |
| New interface (web UI, API, MCP) | call `workflow_harness.run(config, root)`; the core is headless |
| New data types | new profiling tools + task types; guarded by `TaskType` enum |
| HPC / batch | CLI is non-interactive with `--target` and `--task` supplied |

Big changes to any seam need an ADR.
