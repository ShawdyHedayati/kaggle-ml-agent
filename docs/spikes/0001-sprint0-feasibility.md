# Spike 0001: Sprint 0 feasibility (shared)

One shared doc for Sprint 0 spikes. **Each owner adds their own section** using the
headings below. Real results only: commands run, versions, numbers, what broke.

- Started: 2026-10-13
- Status: In progress

---

## Area A: LLM access and structured output (Bellarose)

### Questions
- Which LLMs can we actually reach? (Ollama locally, sponsor key, HPC)
- Can a small model return a valid typed plan reliably (how many out of 10)?

### What we tried

### Results

### Recommendation

---

## Area B: pydantic-graph basics (Isak)

### Questions
- 3-node graph with a retry and pause/resume: does it work and how is state passed?

### What we tried
- Generating the simple graph workflow so that the agent can pause and resume, then the user can respond to the agent to answer questions like what data to analyze etc.
- This experiment is recorded in 1B-pydantic-graph-hello.py

### Results
- A 4-node graph with routing driven by return type hints.
- The retry is bounded by a counter on the state.
- Pause/resume works across processes using a manual JSON snapshot of the state plus the next node’s name and data.
- Tested with pydantic-graph 2.56.0 and Python 3.12.15
- Run uv run python experiments/1B-pydantic-graph-hello.py to pause (writes spike_snapshot.json), then uv run python experiments/1B-pydantic-graph-hello.py --answer price to resume in a new process
- Resuming needs a workaround: the run has to step once before override_next can redirect it to the saved node
- Risk: GraphTaskRequest and override_next are internal pydantic-graph APIs and could break on upgrade

### Recommendation
- Use WorkflowState as the graph state. Make every node a dataclass with JSON-friendly fields so Spencer’s node_registry can restore it from a name plus a dict. Use graph.iter() in the harness so you can snapshot after every step, and put separate retry counters in models.py

---

## Area C: Dataset and pipeline runtime (Kyle)

### Questions
- Which car dataset? Does a plain sklearn pipeline finish under 3 minutes on a laptop?

### What we tried

### Results

### Recommendation

---

## Area D: Snapshots and JSONL (Spencer)

### Questions
- What does a JSONL log for one run look like, and how many tokens is it?
- What was needed to make snapshot save/restore work (node serialization)?

### What we tried

### Results

### Recommendation

---

## Area E: Kaggle download and FastMCP (Shawdy)

### Questions
- Does the Kaggle API download work on Windows and Mac?
- FastMCP hello-world: worth it for MVP or stretch?

### What we tried

### Results

### Recommendation

---

## Decisions from this spike
Filled in at sprint review. Link any change requests or ADRs.
