# Memory, JSONL & Context Compaction

- Owner: Area D (Spencer)
- Status: Partially implemented (`JsonlRunStore`, `NodeRegistry`); compaction not implemented
- Requirements: FR-018, FR-019, FR-020, FR-7.1, FR-7.2, NFR-005, NFR-006, NFR-013

## Purpose
Memory records every event in a run and lets a crashed or paused run pick up where it left off. It keeps an append-only JSONL event log
(`execution_memory.jsonl`) as the permanent audit record, and saves the latest `WorkflowState` snapshot after each node so a run can resume without replaying the whole log.

When the history fed to the LLM supervisors grows past ~8,000 tokens, compaction writes a new summary linked to the events it replaces where the original events are never edited or deleted.

It does not:
- contain ML logic
- decide graph routing or which node runs next
- call the LLM or make decisions about the run
- redact secrets (callers keep keys out of event payloads, NFR-006)

## Files
- `memory/repository.py`: `RunStore` protocol
- `memory/jsonl_memory.py`: `JsonlRunStore`, the JSONL-backed `RunStore`. Implemented.
- `memory/node_registry.py`: `NodeRegistry`, turns graph nodes into JSON for the
  snapshot's `pending` and back. Implemented.
- `memory/compaction.py`: token budget + compaction. Not implemented.

## Public interface
`RunStore` (`memory/repository.py`) is the contract the graph and harness code against.
It has `create_run`, `open_run`, `append_event`, `read`, `save_snapshot`,
`load_snapshot`, and `load_pending`. `JsonlRunStore` (`memory/jsonl_memory.py`) inherits
it, so mypy checks every signature, and adds `next_seq`, `list_runs`, and `close`.

| Function / class | Signature | Notes |
| -- | -- | -- |
| `JsonlRunStore` | `(root: Path \| str = "artifacts")` | One folder per run under `root`. Context manager; `close()` releases log handles |
| `create_run` | `(run_id: str \| None = None) -> str` | Creates `<root>/<run_id>/` and an empty log. Generates a UUID hex id if omitted |
| `open_run` | `(run_id: str) -> str` | Reopens a run; recovers the next `seq` from disk |
| `list_runs` | `() -> list[str]` | Sorted ids of folders that contain an event log |
| `append_event` | `(event: Event) -> None` | Assigns the next `seq`, appends one line, fsyncs |
| `read` | `(run_id: str, after_seq: int = -1) -> Iterator[StoredEvent]` | Events in append order, as `(seq, event)` pairs |
| `next_seq` | `(run_id: str) -> int` | Sequence number the next event will get; does not reserve it |
| `save_snapshot` | `(state: WorkflowState, pending: list[dict] \| None = None) -> None` | Atomic replace of `scratchpad.json` |
| `load_snapshot` | `(run_id: str) -> WorkflowState \| None` | Latest state, or `None` if never saved |
| `load_pending` | `(run_id: str) -> list[dict]` | Pending tasks saved with the snapshot, or `[]` |
| `StoredEvent` | `NamedTuple(seq: int, event: Event)` | What `read` yields |
| `CorruptLogError` | `RuntimeError` | Malformed record that is not a torn final line |

`NodeRegistry` (`memory/node_registry.py`) is built from the graph's node list and
used on both sides of a snapshot.

| Function / class | Signature | Notes |
| -- | -- | -- |
| `NodeRegistry` | `NodeRegistry[N](nodes: Iterable[type[N]] = ())` | Registers each class. Rejects non-dataclasses (`TypeError`) and name clashes |
| `register` | `(cls: type[N]) -> type[N]` | Adds one class; registering the same class again is a no-op |
| `names` | `() -> set[str]` | Registered node names |
| `encode` | `(node: N) -> dict[str, Any]` | `{"node": <name>, "fields": {...}}`, init fields only, checked to be JSON |
| `decode` | `(blob: Mapping[str, Any]) -> N` | Rebuilds the node from `encode`'s output |
| `encode_pending` | `(nodes: Iterable[N]) -> list[dict[str, Any]]` | Pass the result to `save_snapshot(state, pending)` |
| `decode_pending` | `(blobs: Iterable[Mapping[str, Any]]) -> list[N]` | Pass it the result of `load_pending(run_id)` |
| `node_name` | `(cls: type) -> str` | `cls.get_node_id()` if the class has it, else the class name |
| `UnregisteredNodeError`, `DuplicateNodeError`, `NodeEncodeError`, `NodeDecodeError` | subclasses of `NodeRegistryError` (`ValueError`) | See Failure modes |

Not implemented (Sprint 3): `compaction.estimate_tokens(events) -> int` (chars ÷ 4) and
`compaction.compact(events) -> CompactionSummary`.

## Inputs and outputs
- Consumes `Event` and `WorkflowState` from `agents/models.py`.
- Produces `StoredEvent` (defined in `memory/repository.py`) from `read`, and
  `WorkflowState` from `load_snapshot`.
- `Event` has no sequence number. The store owns `seq`: it writes it into each JSONL
  line next to the event fields and returns it beside the event on read, so
  `agents/models.py` is unchanged. See
  [ADR 0004](../adr/0004-store-assigned-event-seq.md).

## Behavior
On disk, each run is one folder:

```
<root>/<run_id>/
  execution_memory.jsonl   append-only log, one {"seq": n, ...event fields} per line
  scratchpad.json          {"run_id", "last_seq", "state", "pending"}, replaced on save
```

1. `create_run` is the only place a run is born. It makes the folder and an empty log,
   and starts `seq` at 0.
2. `append_event` gives the event the next `seq`, writes one line, then flushes and
   fsyncs, so an event the caller saw succeed is on disk before `append_event` returns
   (see Known limitations for the one gap on Linux).
3. `read` streams lines in order and skips a torn final line (see Failure modes).
4. `save_snapshot` writes `scratchpad.json` to a temp file, fsyncs it, then swaps it in
   with `os.replace`, so there is always one complete snapshot. It records `last_seq`,
   the last event the snapshot reflects.
5. `open_run` (or the first `append_event` / `next_seq` on a new store object) recovers
   the next `seq` from the highest one on disk. An in-memory counter would restart at
   0 after a crash and reuse numbers already in the log.

Saving and restoring what runs next (node registry):

1. The graph builds one `NodeRegistry` from its node list, so a node added to the graph
   is registered automatically. Names come from `get_node_id()`, which matches
   `NODE_ORDER` for Area B's nodes.
2. Before saving, the graph takes the nodes that run next and calls
   `encode_pending(nodes)`. Each becomes `{"node": "ask_user", "fields": {"question": ...}}`.
   Fields are checked to be JSON here, so a bad field fails when saving, not when
   resuming after a crash.
3. `save_snapshot(state, pending)` writes that list into `scratchpad.json`.
4. On resume, `decode_pending(load_pending(run_id))` rebuilds the same nodes, and the
   graph continues from them. Driving the graph (`resume_workflow`) is Area B's.

## Failure modes

| What goes wrong | How it is detected | What the caller sees |
| -- | -- | -- |
| Crash mid-append leaves a partial last line | Last line has no trailing newline | `read` skips it. On the next append to that run, a fragment that is not valid JSON is truncated (the write was never acknowledged); valid JSON just gets its newline back |
| A malformed line anywhere else | JSON or `Event` validation fails, or `seq` is missing or not a non-negative integer | `CorruptLogError` naming the file and line number |
| Crash mid-snapshot | Write goes to `scratchpad.json.tmp` first | Previous snapshot is still intact |
| Appending or snapshotting a run that was never created | No event log for that `run_id` | `FileNotFoundError` |
| `create_run` with an existing id | Run folder exists | `FileExistsError` |
| Run never snapshotted | No `scratchpad.json` | `load_snapshot` returns `None`, `load_pending` returns `[]` |
| A node class is not a dataclass | `register` checks | `TypeError` when the registry is built |
| Two classes share a node name | `register` checks | `DuplicateNodeError` when the registry is built |
| Saving a node whose class is not registered | `encode` looks it up | `UnregisteredNodeError` |
| A node field is not a JSON value (object, set, NaN) | `encode` round-trips the fields through JSON | `NodeEncodeError` naming the node |
| Snapshot names a node this build does not define | `decode` looks it up | `UnregisteredNodeError`: the snapshot was written by a different graph version |
| Saved fields no longer fit the class, or the saved node is malformed | `decode` calls the class with the saved fields | `NodeDecodeError` |

## Configuration
- `root` (constructor argument): default `"artifacts"`, matching the run layout in
  `docs/architecture.md`.
- File names: `EVENTS_FILE = "execution_memory.jsonl"`, `SNAPSHOT_FILE = "scratchpad.json"`.
- No flags or environment variables. Standard library only; no new dependencies.

## Tests
`tests/unit/test_jsonl_memory.py` (28 tests) proves:
- a full run works using only `RunStore` methods; `create_run`, `open_run`, and `list_runs`
  behave as documented
- `seq` is sequential, written into each line, and continues from disk in a fresh store
- `after_seq` filtering works
- a torn final line is skipped and repaired on the next append; mid-file corruption and
  a non-integer `seq` raise `CorruptLogError`
- snapshots round-trip `WorkflowState` and pending tasks, replace the previous one, and
  leave no temp file

`tests/unit/test_node_registry.py` (20 tests) proves:
- plain dataclasses and real pydantic-graph nodes round-trip; names come from
  `get_node_id()` and class variables are not saved
- pending nodes survive `save_snapshot` / `load_pending` in a fresh `JsonlRunStore`
- only init fields are saved, and `encode` returns a copy
- non-dataclasses, name clashes, unregistered nodes, non-JSON fields, unknown names,
  fields that no longer fit, and malformed saved nodes each raise the documented error

## Known limitations
- No redaction: the store writes whatever payload it is given. Keeping secrets out of
  events (NFR-006) is the caller's job.
- Only the restart point of FR-019 is covered. Skipping expensive work that already ran
  (the fingerprint cache) is not implemented.
- Resume is not wired up yet: the registry can save and rebuild pending nodes, but the
  graph does not call it until Area B's `resume_workflow` exists.
- Node fields must be JSON values. A tuple comes back as a list, and nested dataclasses
  or other objects are rejected by `encode`.
- A saved node is rebuilt from its fields alone. Anything a node holds outside its init
  fields is lost on resume.
- One process per run: concurrent writers to the same run are not supported.
- File contents are fsynced, but the run folder is not. On Linux, a power cut right
  after `create_run` or the first `save_snapshot` can lose the new file's directory
  entry, so a brand-new run's first writes are not strictly guaranteed durable.

## Changelog
- 2026-09-29: scaffold created
- 2026-10-14: Purpose Summary and Requirements Added
- 2026-10-14: Updated Purpose, Requirements, and added planned Public interface
- 2026-10-25: implemented `JsonlRunStore`; documented interface, behavior, failure modes, and tests
- 2026-10-26: added ADR 0004 (store-assigned `seq`) and a store demo script in `experiments/`
- 2026-10-29: `_parse` rejects a `seq` that is not a non-negative integer (review on #17)
- 2026-11-04: added `create_run`, `open_run`, `read`, `load_pending`, and `pending` to `RunStore`; moved `StoredEvent` to `memory/repository.py` (#23)
- 2026-11-10: implemented `NodeRegistry` for saving and restoring pending graph nodes (#34)
- 2026-11-18: dropped the `--state-file` limitation (fixed by #21) and documented the
  directory-fsync gap; demo writes to `artifacts/store-demo/` (#61)
