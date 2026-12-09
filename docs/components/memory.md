# Memory, JSONL & Context Compaction

- Owner: Area D (Spencer)
- Status: Implemented (`JsonlRunStore`, `NodeRegistry`, compaction, fingerprint cache);
  compaction and the fingerprint cache are not called by the harness yet
- Requirements: FR-018, FR-019, FR-020, FR-7.1, FR-7.2, NFR-005, NFR-006, NFR-013

## Purpose
Memory records every event in a run and lets a crashed or paused run pick up where it left off. It keeps an append-only JSONL event log
(`execution_memory.jsonl`) as the permanent audit record, and saves the latest `WorkflowState` snapshot after each node so a run can resume without replaying the whole log.

When a run's log grows past ~8,000 tokens, compaction condenses it into a typed summary
linked to the events it covers. The original events are never edited or deleted.

The fingerprint cache saves a run's model search results with a digest of what they
depended on (input file, code version, `uv.lock`, and the plan), so a resumed run can
reuse them instead of searching again unless one of those changed (FR-019).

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
- `memory/compaction.py`: token estimate, `past_reviews`, and `CompactionSummary`.
  Implemented.
- `memory/fingerprint.py`: `SearchFingerprint`, `CachedSearch`, and `lookup` for the
  model search cache. Implemented.

## Public interface
`RunStore` (`memory/repository.py`) is the contract the graph and harness code against.
It has `create_run`, `open_run`, `append_event`, `read`, `save_snapshot`,
`load_snapshot`, and `load_pending`. `JsonlRunStore` (`memory/jsonl_memory.py`) inherits
it, so mypy checks every signature, and adds `next_seq`, `list_runs`, `save_compaction`,
`load_compaction`, `save_search_cache`, `load_search_cache`, and `close`.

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
| `save_compaction` | `(summary: CompactionSummary) -> None` | Atomic replace of `compaction.json`. Not part of `RunStore` |
| `load_compaction` | `(run_id: str) -> CompactionSummary \| None` | Latest summary, or `None` if never compacted |
| `save_search_cache` | `(cache: CachedSearch) -> None` | Atomic replace of `search_cache.json`. Not part of `RunStore` |
| `load_search_cache` | `(run_id: str) -> CachedSearch \| None` | Saved search results, or `None` if never saved |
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

Compaction (`memory/compaction.py`) works on the `StoredEvent`s that `read` returns.

| Function / class | Signature | Notes |
| -- | -- | -- |
| `TOKEN_BUDGET` | `8_000` | FR-7.2 threshold |
| `estimate_tokens` | `(text: str) -> int` | Characters ÷ 4, rounded up. No tokenizer, works offline |
| `log_tokens` | `(events: Iterable[StoredEvent]) -> int` | Estimated tokens of the events as JSON |
| `over_budget` | `(events, budget: int = TOKEN_BUDGET) -> bool` | `log_tokens(events) > budget` |
| `past_reviews` | `(events: Iterable[StoredEvent]) -> list[SupervisorReview]` | Every review, oldest first, accepts included. What Area A passes to the planner as `feedback` |
| `CompactionSummary` | pydantic model | `run_id`, `first_seq`, `last_seq`, `event_count`, `stages`, `reviews`, `artifact_digests`, `warnings`, `unresolved_questions` |
| `compact` | `(events, previous: CompactionSummary \| None = None) -> CompactionSummary` | Builds a summary, continuing `previous`. Pure: no I/O |
| `compact_run` | `(store: JsonlRunStore, run_id: str) -> CompactionSummary` | Compacts the events after the saved summary and saves the result |
| `CompactionError` | `ValueError` | See Failure modes |

The fingerprint cache (`memory/fingerprint.py`) is pure apart from `lock_digest`, which
reads one file.

| Function / class | Signature | Notes |
| -- | -- | -- |
| `SearchFingerprint` | pydantic model | `input_sha256`, `code_version`, `lock_sha256`, `plan_sha256`; `key` is one SHA-256 over all four |
| `fingerprint` | `(*, input_sha256, code_version, lock_sha256, search_inputs: Mapping[str, Any]) -> SearchFingerprint` | `plan_sha256` is the SHA-256 of `search_inputs` as canonical JSON |
| `lock_digest` | `(path: Path \| str) -> str` | SHA-256 of a lockfile with CRLF normalized to LF |
| `canonical_json` | `(value: Mapping[str, Any]) -> str` | Sorted keys, fixed separators, no NaN |
| `CachedSearch` | pydantic model | `run_id`, `fingerprint`, `results: list[FitResult]` (at least one) |
| `lookup` | `(cache: CachedSearch \| None, current: SearchFingerprint) -> CacheLookup` | Hit only if all four parts match |
| `CacheLookup` | `NamedTuple(results: list[FitResult] \| None, changed: tuple[str, ...])` | `hit` property; `changed` names the parts that differ on a miss |
| `changed_parts` | `(saved, current) -> tuple[str, ...]` | In `FINGERPRINT_PARTS` order |
| `FingerprintError` | `ValueError` | See Failure modes |

## Inputs and outputs
- Consumes `Event` and `WorkflowState` from `agents/models.py`.
- Produces `StoredEvent` (defined in `memory/repository.py`) from `read`, and
  `WorkflowState` from `load_snapshot`.
- Produces `list[SupervisorReview]` from `past_reviews` for Area A. `SupervisorReview`
  already lives in `agents/models.py`; `CompactionSummary` stays in this package, so
  compaction adds no shared contract.
- Consumes `FitResult` from `ml_tools/schemas.py` (Area C) for the search cache.
  `SearchFingerprint` and `CachedSearch` stay in this package, so the cache adds no
  shared contract either.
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
  compaction.json          the latest CompactionSummary, replaced on save (if compacted)
  search_cache.json        the latest CachedSearch, replaced on save (if saved)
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

Compaction:

1. `compact` walks the events in order and keeps what FR-020 requires. It is plain
   Python over the event `kind`s, never the LLM, so the same log always gives the same
   summary.
   - `transition`: the stage entered goes into `stages`.
   - `review`: the payload is rebuilt as a `SupervisorReview` into `reviews`. Reviews
     the graph logs with only `gate` and `decision` come back with empty evidence.
   - `artifact` with `file` and `sha256`: goes into `artifact_digests`. The run
     manifest is kept this way (`manifest.json` and its digest).
   - `warning`: kept whole in `warnings` with its `seq` and stage. A `needs_input`
     warning also goes into `unresolved_questions`, which is cleared when the run next
     enters a stage.
   - `tool_call`, `metric`, and `retry` are not copied. They stay in the log.
2. `first_seq` and `last_seq` name the log lines the summary covers, so any of them can
   be looked up in `execution_memory.jsonl`, which compaction never changes.
3. `compact(new_events, previous)` continues an earlier summary instead of starting
   over, and rejects a `seq` that does not come after `previous.last_seq`.
4. `compact_run` does this for a stored run: it loads `compaction.json`, reads only the
   events after its `last_seq`, and saves the new summary atomically, like the snapshot.
   With no new events it returns the saved summary and writes nothing.
5. The summary is saved in its own file, not as a new event in the log, so the log's
   format and its set of event kinds are unchanged.

Fingerprint cache:

1. After a search, the caller builds a fingerprint with `fingerprint(...)`: the input
   file's digest from the manifest, the code version (for example the git commit),
   `lock_digest("uv.lock")`, and the search inputs. The search inputs should hold the
   plan, the target transform, and the feature columns, as JSON values.
2. The caller saves the fingerprint and each model's `FitResult` (baseline included) as
   a `CachedSearch` with `save_search_cache`. It is written atomically, like the
   snapshot, and the event log is not touched.
3. On resume, the caller builds a fresh fingerprint and calls
   `lookup(load_search_cache(run_id), current)`. If all four parts match, it gets the
   saved results back and can refit each model once with its `best_params` instead of
   searching the whole grid on every fold.
4. If any part differs, the lookup is a miss and `changed` names the parts, for example
   `("plan_sha256",)`, so the log can say why the search ran again. With no cache it is
   a miss with nothing in `changed`.
5. Fitted models are never saved. Loading a pickled model runs code from the file,
   which hard rule 2 forbids, so only the typed results are cached.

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
| Compacting with no events and no previous summary | `compact` checks | `CompactionError` |
| Events out of order, or already covered by `previous` | `seq` must increase past `previous.last_seq` | `CompactionError` naming the `seq` |
| Events from another run | `run_id` differs from the summary's | `CompactionError` naming the other run |
| A `review` event whose payload is not a valid review | `SupervisorReview` validation fails | `CompactionError` naming the `seq` (from `compact` and `past_reviews`) |
| Saving a summary for a run that was never created | No event log for that `run_id` | `FileNotFoundError` |
| Run never compacted | No `compaction.json` | `load_compaction` returns `None` |
| Search inputs contain an object, set, NaN, or infinity | `canonical_json` checks | `FingerprintError` |
| A digest isn't 64 lowercase hex characters, or `code_version` is empty | `SearchFingerprint` validation | pydantic `ValidationError` |
| Lockfile missing | `lock_digest` reads it | `FileNotFoundError` |
| A cache with no results | `CachedSearch` validation | pydantic `ValidationError` |
| Saving a cache for a run that was never created | No event log for that `run_id` | `FileNotFoundError` |
| Run never saved a cache | No `search_cache.json` | `load_search_cache` returns `None`; `lookup` is a miss |
| Input, code, lockfile, or plan changed since the cache was saved | `lookup` compares each part | A miss, with the changed parts in `changed` |

## Configuration
- `root` (constructor argument): default `"artifacts"`, matching the run layout in
  `docs/architecture.md`.
- File names: `EVENTS_FILE = "execution_memory.jsonl"`, `SNAPSHOT_FILE = "scratchpad.json"`,
  `COMPACTION_FILE = "compaction.json"`, `SEARCH_CACHE_FILE = "search_cache.json"`.
- `TOKEN_BUDGET = 8_000` and `CHARS_PER_TOKEN = 4` in `memory/compaction.py`.
- No flags or environment variables. No new dependencies.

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

`tests/unit/test_compaction.py` (18 tests) proves:
- token estimates round up, and `over_budget` compares against the budget
- `past_reviews` returns every review in order, accepts included, and reads the graph's
  short review payloads
- the summary keeps stages, reviews, artifact digests, warnings, and unresolved
  questions, covers the right `seq` range, and is the same every time
- compacting in two steps gives the same summary as compacting once, and the previous
  summary is not changed
- `compact_run` saves and reloads the summary, reads only new events, and leaves the
  event log byte-for-byte unchanged
- empty input, out-of-order or repeated `seq`, mixed runs, invalid reviews, and unknown
  runs each raise the documented error

`tests/unit/test_fingerprint.py` (21 tests) proves:
- the same inputs give the same fingerprint, and key order in the search inputs doesn't
  matter
- changing any one of the four parts changes the key, and `changed_parts` names it;
  several changes come back in a fixed order
- `lock_digest` gives the same digest for LF and CRLF copies of a lockfile
- `lookup` returns the saved results on a match and names what changed on a miss
- the cache saves and reloads, replaces an earlier one, and leaves the event log
  byte-for-byte unchanged
- non-JSON search inputs, bad digests, an empty code version, an empty cache, a missing
  lockfile, and unknown runs each raise the documented error

## Known limitations
- No redaction: the store writes whatever payload it is given. Keeping secrets out of
  events (NFR-006) is the caller's job.
- The fingerprint cache is not called yet. The harness only resumes runs paused at
  `ask_user`, before any search, so nothing saves or looks up a `CachedSearch`. Wiring
  it in belongs to the harness (Area E) once crash resume exists.
- The cache trusts what the caller puts in the fingerprint. If the search inputs leave
  out something the search depends on, a change to it won't cause a miss.
  `code_version` is a plain string: this package doesn't read git.
- Only the search results are cached, not fitted models, so a hit still refits each
  model once with its `best_params`.
- Resume uses the registry only for a run paused at `ask_user`: `resume_workflow`
  decodes the saved `AskUser` node and starts the graph there. Nothing saves a pending
  node mid-run, so a crashed run can't be resumed.
- Node fields must be JSON values. A tuple comes back as a list, and nested dataclasses
  or other objects are rejected by `encode`.
- A saved node is rebuilt from its fields alone. Anything a node holds outside its init
  fields is lost on resume.
- One process per run: concurrent writers to the same run are not supported.
- File contents are fsynced, but the run folder is not. On Linux, a power cut right
  after `create_run` or the first `save_snapshot` can lose the new file's directory
  entry, so a brand-new run's first writes are not strictly guaranteed durable.
- Compaction is not triggered automatically yet. `over_budget` and `compact_run` exist,
  but the harness does not call them, and the planner still gets its reviews straight
  from `WorkflowState`. Wiring them in belongs to the harness and Area A.
- Token counts are estimates (characters ÷ 4), not a real tokenizer's count.
- `artifact` events without both `file` and `sha256` (such as the final file list) are
  not copied into the summary; they stay in the log.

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
- 2026-11-20: implemented compaction: token estimate, `past_reviews`, `CompactionSummary`,
  and `compaction.json` (#63)
- 2026-12-04: implemented the fingerprint cache: `SearchFingerprint`, `CachedSearch`,
  `lookup`, and `search_cache.json` (#70)
- 2026-12-08: known limitations updated: the graph's `resume_workflow` now decodes the
  `ask_user` pending node; the fingerprint cache is still unused
