# Change Management: How We Pivot

Owner: PM.

We expect to hit limits (compute, model quality, LLM reliability, time) and change
approach or even goals. That's fine. What's not fine is changing direction silently.
This process keeps pivots fast **and** traceable.

## Sizes of change

| Size | Example | Process |
| -- | -- | -- |
| **Small** | swap an imputation strategy inside one area | Owner decides, notes it in the component doc changelog |
| **Medium** | change a contract in `models.py`, drop a model family, change a tool signature | Change-request issue, affected owners agree, ADR |
| **Large** | change the goal, drop a Must/Should item, replace a core library, change the LLM strategy | Spike first if unclear, discuss at sprint review, PM confirms with sponsor, ADR + update `scope.md` and `PLAN.md` |

## The loop

```mermaid
flowchart LR
    Hit["Hit a limit or learn something"] --> Q{"Is it clear what to do?"}
    Q -- no --> Spike["Timeboxed spike<br/>docs/spikes/"]
    Spike --> CR
    Q -- yes --> CR["Change-request issue"]
    CR --> Decide{"Size?"}
    Decide -- small --> Owner["Owner decides"]
    Decide -- medium --> Owners["Affected owners agree"]
    Decide -- large --> Review["Sprint review + sponsor"]
    Owners --> ADR["ADR + doc updates"]
    Review --> ADR
    Owner --> Log["Component changelog"]
```

## Spikes

A spike is a timeboxed experiment to answer one question (e.g. "can llama3.1:8b
return valid JSON plans 9 out of 10 times?").

- Open a Spike issue with the question and a timebox (usually 2 to 8 hours).
- Work on a `spike/<issue#>-<desc>` branch or in `experiments/`.
- Spike code does **not** merge to `src/`. What merges is a findings doc in
  `docs/spikes/NNNN-*.md` (from the template) with a recommendation.
- If the answer is "yes, do it," the real implementation is a normal task with tests.

## Sprint review checklist (every 2 weeks)

1. What did we finish? Demo it.
2. What did we learn that changes the plan? (spikes, blockers, surprises)
3. Walk `scope.md` top to bottom: are Must items on track? What do we cut, add, or move?
4. Any open change requests to decide?
5. Update `PLAN.md` for the next sprint, and roles if the work shifted.
6. PM sends the sponsor a short update including any Large changes.

## Why the architecture helps

Because deterministic tools, the graph, the LLM layer, and memory are separate
(ADR 0001), most pivots only touch one layer. Switching LLM providers, dropping a
model family, or swapping storage shouldn't force rewrites elsewhere. If a proposed
change breaks that separation, that itself needs an ADR.
