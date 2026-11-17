# Memory, JSONL & Context Compaction

- Owner: Area D (Spencer)
- Status: Partially implemented (`JsonlRunStore`); node registry and compaction not implemented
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
- `memory/node_registry.py`: node serialization for snapshot/resume. Not implemented.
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
   fsyncs, so an event the caller saw succeed survives a power cut.
3. `read` streams lines in order and skips a torn final line (see Failure modes).
4. `save_snapshot` writes `scratchpad.json` to a temp file, fsyncs it, then swaps it in
   with `os.replace`, so there is always one complete snapshot. It records `last_seq`,
   the last event the snapshot reflects.
5. `open_run` (or the first `append_event` / `next_seq` on a new store object) recovers
   the next `seq` from the highest one on disk. An in-memory counter would restart at
   0 after a crash and reuse numbers already in the log.

## Failure modes

| What goes wrong | How it is detected | What the caller sees |
| -- | -- | -- |
| Crash mid-append leaves a partial last line | Last line has no trailing newline | `read` skips it. On the next append to that run, a fragment that is not valid JSON is truncated (the write was never acknowledged); valid JSON just gets its newline back |
| A malformed line anywhere else | JSON or `Event` validation fails, or `seq` is missing or not a non-negative integer | `CorruptLogError` naming the file and line number |
| Crash mid-snapshot | Write goes to `scratchpad.json.tmp` first | Previous snapshot is still intact |
| Appending or snapshotting a run that was never created | No event log for that `run_id` | `FileNotFoundError` |
| `create_run` with an existing id | Run folder exists | `FileExistsError` |
| Run never snapshotted | No `scratchpad.json` | `load_snapshot` returns `None`, `load_pending` returns `[]` |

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

## Known limitations
- No redaction: the store writes whatever payload it is given. Keeping secrets out of
  events (NFR-006) is the caller's job.
- Only the restart point of FR-019 is covered. Skipping expensive work that already ran
  (the fingerprint cache) is not implemented.
- `pending` is stored as given. Encoding graph nodes into it needs the node registry,
  which is not implemented.
- One process per run: concurrent writers to the same run are not supported.
- `scratchpad.json` wraps the state in `{"run_id", "last_seq", "state", "pending"}`. If
  the CLI's `--state-file` also writes a bare `WorkflowState`, the two need aligning.

## Changelog
- 2026-09-29: scaffold created
- 2026-10-14: Purpose Summary and Requirements Added
- 2026-10-14: Updated Purpose, Requirements, and added planned Public interface
- 2026-10-25: implemented `JsonlRunStore`; documented interface, behavior, failure modes, and tests
- 2026-10-26: added ADR 0004 (store-assigned `seq`) and a store demo script in `experiments/`
- 2026-10-29: `_parse` rejects a `seq` that is not a non-negative integer (review on #17)
- 2026-11-04: added `create_run`, `open_run`, `read`, `load_pending`, and `pending` to `RunStore`; moved `StoredEvent` to `memory/repository.py` (#23)
