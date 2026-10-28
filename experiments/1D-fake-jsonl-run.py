import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

SCHEMA_VERSION = "0.1"
RUN_ID = "test-run-001"
OUT = Path("artifacts/spike/execution_memory.jsonl")


# helper function to create an event dictionary
def make_event(stage: str, kind: str, payload: dict[str, Any]) -> dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "run_id": RUN_ID,
        "ts": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
        "stage": stage,
        "kind": kind,
        "payload": payload,
    }


# create a list of events to simulate a run
events = [
    make_event("ingest", "transition", {"to": "profile", "rows": 500, "cols": 9}),
    make_event("profile", "tool_call", {"tool": "profile_dataset", "duration_ms": 120}),
    make_event("frame_task", "transition", {"task": "regression", "target": "price"}),
    make_event("review_plan", "review", {"gate": "plan", "decision": "accept"}),
    make_event(
        "prepare_and_search",
        "tool_call",
        {"tool": "search_and_fit", "model": "Ridge", "duration_ms": 8400},
    ),
    make_event("evaluate", "metric", {"r2": 0.71, "rmse": 2150.0}),
    make_event("review_result", "review", {"gate": "outcome", "decision": "accept"}),
    make_event("persist", "artifact", {"path": "model.joblib"}),
]

# write the events to a JSONL file
OUT.parent.mkdir(parents=True, exist_ok=True)
with OUT.open("w", encoding="utf-8", newline="\n") as f:
    for event in events:
        f.write(json.dumps(event, separators=(",", ":")) + "\n")

# read the file back and print some statistics
text = OUT.read_text(encoding="utf-8")
print(f"events: {len(events)}")
print(f"characters: {len(text)}")
print(f"estimated tokens (chars / 4): {len(text) // 4}")
print(f"tokens per event: {len(text) // 4 // len(events)}")
