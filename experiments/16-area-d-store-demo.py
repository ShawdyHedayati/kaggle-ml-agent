"""Demo: write a run with JsonlRunStore, "crash", reopen it, and resume from disk.

Run with `uv run python experiments/16-area-d-store-demo.py`. Output goes to
`artifacts/store-demo/<run_id>/` (gitignored).
"""

from pathlib import Path

from kaggle_ml_agent.agents.models import Event, RunConfig, WorkflowState
from kaggle_ml_agent.memory.jsonl_memory import JsonlRunStore

ROOT = Path("artifacts/store-demo")

# 1. Create a run and log three events
with JsonlRunStore(ROOT) as store:
    run_id = store.create_run()
    print("created run:", run_id)
    for stage in ["ingest", "profile", "frame_task"]:
        store.append_event(Event(run_id=run_id, stage=stage, kind="transition"))
    store.save_snapshot(
        WorkflowState(run_id=run_id, config=RunConfig(dataset="cars.csv"), current_stage="plan")
    )

# 2. Pretend the program crashed: open a brand-new store on the same folder
with JsonlRunStore(ROOT) as store:
    store.open_run(run_id)
    print("next seq after restart:", store.next_seq(run_id))
    store.append_event(Event(run_id=run_id, stage="plan", kind="transition"))
    for seq, event in store.read(run_id):
        print(f"  seq={seq} stage={event.stage}")
    state = store.load_snapshot(run_id)
    print("snapshot says resume at stage:", state.current_stage if state else None)

print("files written to:", ROOT / run_id)
