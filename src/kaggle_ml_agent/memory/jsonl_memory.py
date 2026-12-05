"""JSONL-backed RunStore: append-only event log plus snapshots.

Owner: Area D (Spencer).
Implements the RunStore protocol in memory/repository.py.
Requirements: FR-7.1, FR-018, FR-019 (restart point and search cache), NFR-005, NFR-013.

Each run is one folder, `<root>/<run_id>/`, holding:

- `execution_memory.jsonl`: the audit log. One event per line, append-only.
- `scratchpad.json`: the latest checkpoint, replaced atomically on every save.
- `compaction.json`: the latest compaction summary, if the run was compacted.
- `search_cache.json`: the model search results and their fingerprint, if saved.

The log is everything that happened; the snapshot is where the run is now, so
recovery does not have to replay the log from the beginning.
"""

from __future__ import annotations

import json
import os
import uuid
from collections.abc import Iterator
from pathlib import Path
from types import TracebackType
from typing import Any, TextIO

from kaggle_ml_agent.agents.models import Event, WorkflowState
from kaggle_ml_agent.memory.compaction import CompactionSummary
from kaggle_ml_agent.memory.fingerprint import CachedSearch
from kaggle_ml_agent.memory.repository import RunStore, StoredEvent

EVENTS_FILE = "execution_memory.jsonl"
SNAPSHOT_FILE = "scratchpad.json"
COMPACTION_FILE = "compaction.json"
SEARCH_CACHE_FILE = "search_cache.json"


class CorruptLogError(RuntimeError):
    """Raised when a run log has a malformed record that is not a torn final line."""


class JsonlRunStore(RunStore):
    """RunStore that writes each run's events and snapshot straight to disk.

    Sequence numbers are owned by the store, not by the caller: `append_event`
    assigns the next one and writes it into the JSONL line next to the event fields.
    `Event` itself has no `seq` field, so `read` returns `StoredEvent` pairs.

    Inherits `RunStore` explicitly so mypy checks every signature against the protocol.
    `next_seq`, `list_runs`, `save_compaction`, `load_compaction`, `save_search_cache`,
    and `load_search_cache` are extras of this class, not part of the protocol.

    Use it as a context manager, or call `close`, so open log handles are released.
    """

    def __init__(self: JsonlRunStore, root: Path | str = "artifacts") -> None:
        """Open a store rooted at `root`, creating the directory if needed.

        Args:
            root: Directory that holds one subfolder per run.
        """
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        # One open append handle per run, so appends don't reopen the file each time.
        self._handles: dict[str, TextIO] = {}
        # Next unused sequence number per run.
        self._seq: dict[str, int] = {}

    # ---------- runs ----------

    def create_run(self: JsonlRunStore, run_id: str | None = None) -> str:
        """Create a new, empty run.

        This is the only place a run is born, so callers should use the returned id
        rather than generating their own.

        Args:
            run_id: Id to use. A new UUID hex string is generated if omitted.

        Returns:
            The run id.

        Raises:
            FileExistsError: If a run with this id already exists.
        """
        run_id = run_id or uuid.uuid4().hex
        run_dir = self.root / run_id
        if run_dir.exists():
            raise FileExistsError(f"Run directory {run_dir} already exists.")
        run_dir.mkdir(parents=True)
        self._events_path(run_id).touch()
        self._seq[run_id] = 0
        return run_id

    def open_run(self: JsonlRunStore, run_id: str) -> str:
        """Reopen an existing run so it can be appended to or resumed.

        The next sequence number is recovered from the log on disk, not from memory.
        After a crash an in-memory counter would restart at 0 and reuse numbers that
        are already in the log, which breaks `after_seq` filtering and resume.

        Args:
            run_id: Id of the run to reopen.

        Returns:
            The run id.

        Raises:
            FileNotFoundError: If the run does not exist.
            CorruptLogError: If the log is damaged before its final line.
        """
        self._require_run(run_id)
        self._seq[run_id] = self._max_seq_on_disk(run_id) + 1
        return run_id

    def list_runs(self: JsonlRunStore) -> list[str]:
        """Return the ids of all runs in this store, sorted.

        Only folders that contain an event log count as runs, so other folders under
        the root (for example `artifacts/spike/`) are ignored.
        """
        return sorted(
            p.name for p in self.root.iterdir() if p.is_dir() and (p / EVENTS_FILE).exists()
        )

    # ---------- events ----------

    def append_event(self: JsonlRunStore, event: Event) -> None:
        """Append one event to its run's log and assign it the next sequence number.

        The line is flushed and fsync'd before returning. `flush` only reaches the OS
        buffer; without `fsync` a power cut can lose events the process thought it
        had written. One fsync is about a millisecond, which is noise next to a run.

        Args:
            event: The event to record. Its `run_id` picks the log.

        Raises:
            FileNotFoundError: If the event's run does not exist.
        """
        run_id = event.run_id
        seq = self.next_seq(run_id)
        record = {"seq": seq, **event.model_dump(mode="json")}
        handle = self._append_handle(run_id)
        handle.write(json.dumps(record, separators=(",", ":")) + "\n")
        handle.flush()
        os.fsync(handle.fileno())
        self._seq[run_id] = seq + 1

    def read(self: JsonlRunStore, run_id: str, after_seq: int = -1) -> Iterator[StoredEvent]:
        """Stream a run's events in the order they were appended.

        Used for compaction and for rebuilding a run after a crash.

        Args:
            run_id: Id of the run to read.
            after_seq: Only yield events with a sequence number greater than this.

        Yields:
            Each stored event and its sequence number.

        Raises:
            CorruptLogError: If any line other than a torn final line is malformed.
        """
        path = self._events_path(run_id)
        if not path.exists():
            return
        with path.open("r", encoding="utf-8", newline="\n") as f:
            for line_no, line in enumerate(f, start=1):
                stored = self._parse(line, path, line_no)
                if stored is not None and stored.seq > after_seq:
                    yield stored

    def next_seq(self: JsonlRunStore, run_id: str) -> int:
        """Return the sequence number the next appended event will get.

        Does not reserve the number; `append_event` assigns it.

        Args:
            run_id: Id of the run.

        Raises:
            FileNotFoundError: If the run does not exist.
        """
        if run_id not in self._seq:
            self._require_run(run_id)
            self._seq[run_id] = self._max_seq_on_disk(run_id) + 1
        return self._seq[run_id]

    # ---------- snapshots ----------

    def save_snapshot(
        self: JsonlRunStore, state: WorkflowState, pending: list[dict[str, Any]] | None = None
    ) -> None:
        """Write the run's current checkpoint, replacing the previous one.

        Args:
            state: The materialized workflow state. Its `run_id` picks the run.
            pending: JSON-safe description of what runs next (encoded graph tasks),
                so resume knows where to restart. Empty if omitted.

        Raises:
            FileNotFoundError: If the state's run does not exist.
        """
        run_id = state.run_id
        payload = {
            "run_id": run_id,
            "last_seq": self.next_seq(run_id) - 1,
            "state": state.model_dump(mode="json"),
            "pending": pending or [],
        }
        self._write_atomic(self._snapshot_path(run_id), json.dumps(payload, indent=2))

    def load_snapshot(self: JsonlRunStore, run_id: str) -> WorkflowState | None:
        """Return the workflow state from the latest checkpoint.

        Args:
            run_id: Id of the run.

        Returns:
            The saved state, or None if no snapshot has been written yet.
        """
        payload = self._read_snapshot(run_id)
        return None if payload is None else WorkflowState.model_validate(payload["state"])

    def load_pending(self: JsonlRunStore, run_id: str) -> list[dict[str, Any]]:
        """Return the pending tasks saved with the latest checkpoint.

        Args:
            run_id: Id of the run.

        Returns:
            The saved pending tasks, or an empty list if there is no snapshot.
        """
        payload = self._read_snapshot(run_id)
        return [] if payload is None else list(payload["pending"])

    def save_compaction(self: JsonlRunStore, summary: CompactionSummary) -> None:
        """Write a run's compaction summary, replacing the previous one.

        Written atomically, like the snapshot. The event log is not touched.

        Args:
            summary: The summary to save. Its `run_id` picks the run.

        Raises:
            FileNotFoundError: If the summary's run does not exist.
        """
        self._require_run(summary.run_id)
        path = self.root / summary.run_id / COMPACTION_FILE
        self._write_atomic(path, summary.model_dump_json(indent=2))

    def load_compaction(self: JsonlRunStore, run_id: str) -> CompactionSummary | None:
        """Return a run's latest compaction summary.

        Args:
            run_id: Id of the run.

        Returns:
            The saved summary, or None if the run was never compacted.
        """
        path = self.root / run_id / COMPACTION_FILE
        if not path.exists():
            return None
        return CompactionSummary.model_validate_json(path.read_text(encoding="utf-8"))

    def save_search_cache(self: JsonlRunStore, cache: CachedSearch) -> None:
        """Write a run's model search results and fingerprint, replacing any earlier ones.

        Written atomically, like the snapshot, so a crash never leaves a half-written
        cache that a resumed run might trust.

        Args:
            cache: The results to save. Its `run_id` picks the run.

        Raises:
            FileNotFoundError: If the cache's run does not exist.
        """
        self._require_run(cache.run_id)
        path = self.root / cache.run_id / SEARCH_CACHE_FILE
        self._write_atomic(path, cache.model_dump_json(indent=2))

    def load_search_cache(self: JsonlRunStore, run_id: str) -> CachedSearch | None:
        """Return a run's saved model search results, if any.

        Pass the result to `fingerprint.lookup`, which decides whether it can be reused.

        Args:
            run_id: Id of the run.

        Returns:
            The saved cache, or None if the run never saved one.
        """
        path = self.root / run_id / SEARCH_CACHE_FILE
        if not path.exists():
            return None
        return CachedSearch.model_validate_json(path.read_text(encoding="utf-8"))

    # ---------- lifecycle ----------

    def close(self: JsonlRunStore) -> None:
        """Close every open log handle."""
        for handle in self._handles.values():
            handle.close()
        self._handles.clear()

    def __enter__(self: JsonlRunStore) -> JsonlRunStore:
        """Return the store for use in a `with` block."""
        return self

    def __exit__(
        self: JsonlRunStore,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        """Close the store when the `with` block ends."""
        self.close()

    # ---------- helpers ----------

    def _events_path(self: JsonlRunStore, run_id: str) -> Path:
        return self.root / run_id / EVENTS_FILE

    def _snapshot_path(self: JsonlRunStore, run_id: str) -> Path:
        return self.root / run_id / SNAPSHOT_FILE

    def _require_run(self: JsonlRunStore, run_id: str) -> None:
        if not self._events_path(run_id).exists():
            raise FileNotFoundError(f"Run {run_id!r} does not exist in {self.root}.")

    def _append_handle(self: JsonlRunStore, run_id: str) -> TextIO:
        if run_id not in self._handles:
            self._repair_torn_tail(self._events_path(run_id))
            self._handles[run_id] = self._events_path(run_id).open(
                "a", encoding="utf-8", newline="\n"
            )
        return self._handles[run_id]

    def _repair_torn_tail(self: JsonlRunStore, path: Path) -> None:
        # Because every append is fsync'd, a crash can leave at most one partial
        # line, and only at the end. Appending straight after it would glue the next
        # event onto the fragment and turn a harmless torn tail into mid-file
        # corruption. A fragment that is valid JSON just lost its newline, so we add
        # it; otherwise the write was never acknowledged and we drop it.
        data = path.read_bytes()
        if not data or data.endswith(b"\n"):
            return
        cut = data.rfind(b"\n") + 1
        try:
            json.loads(data[cut:])
        except ValueError:
            with path.open("r+b") as f:
                f.truncate(cut)
                f.flush()
                os.fsync(f.fileno())
        else:
            with path.open("ab") as f:
                f.write(b"\n")
                f.flush()
                os.fsync(f.fileno())

    def _parse(self: JsonlRunStore, line: str, path: Path, line_no: int) -> StoredEvent | None:
        # A complete record always ends in "\n", so a line without one is the torn
        # tail of an interrupted write and is skipped. Anything else that fails to
        # parse means real damage and must not be silently ignored.
        torn = not line.endswith("\n")
        try:
            record = json.loads(line)
            seq = record.pop("seq")
            # bool is a subclass of int in Python, so reject it explicitly.
            if not isinstance(seq, int) or isinstance(seq, bool) or seq < 0:
                raise ValueError(f"seq must be a non-negative integer, got {seq!r}")
            return StoredEvent(seq=seq, event=Event.model_validate(record))
        except (ValueError, KeyError, TypeError, AttributeError) as exc:
            if torn:
                return None
            raise CorruptLogError(f"Malformed record in {path} at line {line_no}: {exc}") from exc

    def _max_seq_on_disk(self: JsonlRunStore, run_id: str) -> int:
        # -1 means "no events yet", so the first event gets seq 0.
        return max((stored.seq for stored in self.read(run_id)), default=-1)

    def _read_snapshot(self: JsonlRunStore, run_id: str) -> dict[str, Any] | None:
        path = self._snapshot_path(run_id)
        if not path.exists():
            return None
        payload: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
        return payload

    def _write_atomic(self: JsonlRunStore, path: Path, text: str) -> None:
        # Write to a temp file, fsync, then swap it in. Overwriting in place could
        # leave neither the old nor a valid new snapshot after a crash, destroying the
        # recovery point exactly when it is needed. os.replace (not os.rename) because
        # rename will not overwrite an existing file on Windows (NFR-010).
        tmp = path.with_suffix(".json.tmp")
        with tmp.open("w", encoding="utf-8", newline="\n") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
