import json

import pytest

from kaggle_ml_agent.agents.models import Event, RunConfig, WorkflowState
from kaggle_ml_agent.memory.jsonl_memory import (
    EVENTS_FILE,
    SNAPSHOT_FILE,
    CorruptLogError,
    JsonlRunStore,
)
from kaggle_ml_agent.memory.repository import RunStore, StoredEvent


@pytest.fixture
def store(tmp_path):
    with JsonlRunStore(tmp_path) as s:
        yield s


def _event(run_id, stage="ingest", kind="transition"):
    return Event(run_id=run_id, stage=stage, kind=kind, payload={"stage": stage})


def test_satisfies_run_store_protocol(store):
    run_store: RunStore = store
    assert run_store is store


def test_full_run_through_run_store_protocol(store):
    # Only uses RunStore methods, the way the graph and harness will.
    run_store: RunStore = store
    run_id = run_store.create_run("r1")
    run_store.append_event(_event(run_id))
    state = WorkflowState(run_id=run_id, config=RunConfig(dataset="x.csv"))
    pending = [{"node": "plan", "fields": {}}]
    run_store.save_snapshot(state, pending)
    assert run_store.open_run(run_id) == run_id
    assert isinstance(next(run_store.read(run_id)), StoredEvent)
    assert run_store.load_snapshot(run_id) == state
    assert run_store.load_pending(run_id) == pending


def test_create_run_makes_empty_log(store, tmp_path):
    run_id = store.create_run("r1")
    assert run_id == "r1"
    assert (tmp_path / "r1" / EVENTS_FILE).read_text() == ""
    assert store.next_seq("r1") == 0


def test_create_run_generates_id_when_omitted(store):
    run_id = store.create_run()
    assert len(run_id) == 32
    assert store.list_runs() == [run_id]


def test_create_run_rejects_existing_id(store):
    store.create_run("r1")
    with pytest.raises(FileExistsError):
        store.create_run("r1")


def test_append_assigns_sequential_seq(store):
    store.create_run("r1")
    for stage in ["ingest", "profile", "frame_task"]:
        store.append_event(_event("r1", stage))
    stored = list(store.read("r1"))
    assert [s.seq for s in stored] == [0, 1, 2]
    assert [s.event.stage for s in stored] == ["ingest", "profile", "frame_task"]


def test_log_line_carries_seq_and_event_fields(store, tmp_path):
    store.create_run("r1")
    store.append_event(_event("r1"))
    line = (tmp_path / "r1" / EVENTS_FILE).read_text().splitlines()[0]
    record = json.loads(line)
    assert record["seq"] == 0
    assert record["schema_version"] == "0.1"
    assert record["run_id"] == "r1"


def test_read_after_seq_filters(store):
    store.create_run("r1")
    for _ in range(5):
        store.append_event(_event("r1"))
    assert [s.seq for s in store.read("r1", after_seq=2)] == [3, 4]


def test_read_missing_run_yields_nothing(store):
    assert list(store.read("nope")) == []


def test_append_to_unknown_run_raises(store):
    with pytest.raises(FileNotFoundError):
        store.append_event(_event("nope"))


def test_reopen_in_fresh_store_continues_seq(tmp_path):
    with JsonlRunStore(tmp_path) as first:
        first.create_run("r1")
        first.append_event(_event("r1"))
        first.append_event(_event("r1"))
    # A new store object simulates a process restart: seq must come from disk.
    with JsonlRunStore(tmp_path) as second:
        second.open_run("r1")
        second.append_event(_event("r1"))
        assert [s.seq for s in second.read("r1")] == [0, 1, 2]


def test_open_missing_run_raises(store):
    with pytest.raises(FileNotFoundError):
        store.open_run("nope")


def test_torn_final_line_is_skipped(store, tmp_path):
    store.create_run("r1")
    store.append_event(_event("r1"))
    store.close()
    with (tmp_path / "r1" / EVENTS_FILE).open("a", encoding="utf-8") as f:
        f.write('{"seq":1,"run_id":"r1","sta')
    assert [s.seq for s in store.read("r1")] == [0]


def test_append_after_torn_line_drops_fragment(tmp_path):
    with JsonlRunStore(tmp_path) as first:
        first.create_run("r1")
        first.append_event(_event("r1"))
    with (tmp_path / "r1" / EVENTS_FILE).open("a", encoding="utf-8") as f:
        f.write('{"seq":1,"run_id":"r1","sta')
    with JsonlRunStore(tmp_path) as second:
        second.open_run("r1")
        second.append_event(_event("r1", "profile"))
        stored = list(second.read("r1"))
    assert [s.seq for s in stored] == [0, 1]
    assert stored[1].event.stage == "profile"


def test_append_after_complete_line_missing_newline_keeps_it(tmp_path):
    with JsonlRunStore(tmp_path) as first:
        first.create_run("r1")
        first.append_event(_event("r1"))
    path = tmp_path / "r1" / EVENTS_FILE
    path.write_bytes(path.read_bytes().rstrip(b"\n"))
    with JsonlRunStore(tmp_path) as second:
        second.open_run("r1")
        second.append_event(_event("r1", "profile"))
        assert [s.seq for s in second.read("r1")] == [0, 1]


def test_mid_file_corruption_raises(store, tmp_path):
    store.create_run("r1")
    store.append_event(_event("r1"))
    store.close()
    path = tmp_path / "r1" / EVENTS_FILE
    path.write_text("not json\n" + path.read_text(), encoding="utf-8")
    with pytest.raises(CorruptLogError, match="line 1"):
        list(store.read("r1"))


def test_line_without_seq_is_corrupt(store, tmp_path):
    store.create_run("r1")
    (tmp_path / "r1" / EVENTS_FILE).write_text(_event("r1").model_dump_json() + "\n")
    with pytest.raises(CorruptLogError):
        list(store.read("r1"))


@pytest.mark.parametrize("bad_seq", ['"abc"', "1.5", "-1", "true", "null"])
def test_non_integer_seq_is_corrupt(store, tmp_path, bad_seq):
    store.create_run("r1")
    event_fields = _event("r1").model_dump_json()[1:]
    (tmp_path / "r1" / EVENTS_FILE).write_text(f'{{"seq":{bad_seq},{event_fields}\n')
    with pytest.raises(CorruptLogError):
        list(store.read("r1"))


def test_snapshot_roundtrip(store):
    store.create_run("r1")
    store.append_event(_event("r1"))
    state = WorkflowState(run_id="r1", config=RunConfig(dataset="cars.csv", target="price"))
    pending = [{"node": "ask_user", "fields": {"question": "Which column is the target?"}}]
    store.save_snapshot(state, pending)
    assert store.load_snapshot("r1") == state
    assert store.load_pending("r1") == pending


def test_snapshot_records_last_seq(store, tmp_path):
    store.create_run("r1")
    store.append_event(_event("r1"))
    store.append_event(_event("r1"))
    store.save_snapshot(WorkflowState(run_id="r1", config=RunConfig(dataset="x.csv")))
    payload = json.loads((tmp_path / "r1" / SNAPSHOT_FILE).read_text())
    assert payload["last_seq"] == 1


def test_snapshot_replaces_previous_and_leaves_no_temp_file(store, tmp_path):
    store.create_run("r1")
    config = RunConfig(dataset="x.csv")
    store.save_snapshot(WorkflowState(run_id="r1", config=config, current_stage="ingest"))
    store.save_snapshot(WorkflowState(run_id="r1", config=config, current_stage="profile"))
    loaded = store.load_snapshot("r1")
    assert loaded is not None
    assert loaded.current_stage == "profile"
    assert sorted(p.name for p in (tmp_path / "r1").iterdir()) == [EVENTS_FILE, SNAPSHOT_FILE]


def test_missing_snapshot_returns_none_and_no_pending(store):
    store.create_run("r1")
    assert store.load_snapshot("r1") is None
    assert store.load_pending("r1") == []


def test_snapshot_for_unknown_run_raises(store):
    with pytest.raises(FileNotFoundError):
        store.save_snapshot(WorkflowState(run_id="nope", config=RunConfig(dataset="x.csv")))


def test_list_runs_ignores_non_run_folders(store, tmp_path):
    store.create_run("b")
    store.create_run("a")
    (tmp_path / "spike").mkdir()
    (tmp_path / ".gitkeep").touch()
    assert store.list_runs() == ["a", "b"]
