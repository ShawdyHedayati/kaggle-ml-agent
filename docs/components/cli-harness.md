# CLI, Kaggle Integration & Harness

- Owner: Area E (Shawdy)
- Status: Partially implemented (flag parsing, `--state-file` resolution); harness and Kaggle download not implemented
- Requirements: proposal section 4 (mandatory flags), FR-018, FR-019, FR-021, FR-022, FR-023, NFR-014

## Purpose
The CLI is the only way a user starts or resumes a run. It parses the sponsor-mandated
flags plus user overrides, works out where the run lives in the run store, and hands off
to the harness. The harness (not implemented) wires the provider, run store, and graph
together and writes the artifact bundle.

It does not:
- read or write `scratchpad.json` itself: the run store owns the file and its format
  (see [memory.md](memory.md))
- decide graph routing or resume points: that is `resume_workflow` (Area B)
- generate run ids: the store's `create_run` does

## Public interface
| Function / class | Signature | Notes |
| -- | -- | -- |
| `main` | `(argv: Sequence[str] \| None = None) -> int` | Entry point (`kaggle-ml-agent`, `agent_cli.py`). Currently prints the resolved config. |
| `build_parser` | `() -> ArgumentParser` | Flags below. |
| `parse_state_file` | `(value: str) -> Path` | argparse `type` for `--state-file`. Rejects paths not shaped `<root>/<run_id>/scratchpad.json`. |
| `run_location` | `(state_file: Path \| None) -> RunLocation` | Maps the flag to store root + run id. |
| `RunLocation` | `NamedTuple(root: Path, run_id: str \| None)` | `run_id=None` means a new run. `.snapshot_path` gives the file path, or `None`. |

## Inputs and outputs
- Will produce `RunConfig` (from `agents/models.py`) for the harness.
- `RunLocation.root` is what the harness passes to `JsonlRunStore(root)`;
  `RunLocation.run_id` is what it passes to `create_run` / `resume_workflow`.

## Behavior
`--state-file` names a run, not a free-standing file. The store keeps each run in one
folder, so the flag must point at that run's snapshot:

```
--state-file artifacts/demo/scratchpad.json
             └─root──┘ └run_id┘
```

| `--state-file` | Store root | Run id | Harness does (planned) |
| -- | -- | -- | -- |
| omitted | `artifacts` | `None` | `create_run()` (store picks the id), `run_workflow` |
| `<root>/<id>/scratchpad.json`, run exists in store | `<root>` | `<id>` | `resume_workflow(<id>)` |
| `<root>/<id>/scratchpad.json`, run does not exist | `<root>` | `<id>` | `create_run(<id>)`, `run_workflow` |

"Run exists" means the store has its event log, not that the snapshot exists: a run can
crash after its first events but before its first snapshot, and it should still resume
under the same id rather than be recreated.

The snapshot format (`{"run_id", "last_seq", "state", "pending"}`) is owned by
`JsonlRunStore`. The CLI never writes a bare `WorkflowState` anywhere.

## Failure modes
| What goes wrong | How it is detected | What the caller sees |
| -- | -- | -- |
| `--state-file` not named `scratchpad.json` | `parse_state_file` | Usage error, exit code 2, with an example path |
| `--state-file` with no run folder (`scratchpad.json`, `./scratchpad.json`, `x/../scratchpad.json`) | `parse_state_file` | Usage error, exit code 2 |
| Missing `--dataset` | argparse | Usage error, exit code 2 |

## Configuration
| Flag | Default | Notes |
| -- | -- | -- |
| `--dataset` | required | Kaggle ref, URL, or local CSV |
| `--state-file` | omitted (new run under `artifacts/`) | `<root>/<run_id>/scratchpad.json` |
| `--provider` | `none` | `none`, `ollama`, `gemini`, `anthropic`, `litellm` |
| `--max-iterations` | `3` | Self-critique loop cap |
| `--target` | none | FR-022 override |
| `--task` | none | `regression` or `classification` |
| `--seed` | `42` | NFR-004 |

## Tests
`tests/unit/test_cli.py` proves:
- the mandatory flags parse and `--dataset` is required
- `--state-file` maps to the right store root and run id, and omitting it means a new run
- malformed `--state-file` values are usage errors (exit 2)
- `main` runs offline on the fixture

## Known limitations
- The harness is not implemented, so `main` only prints the resolved location.
- `SNAPSHOT_FILE` is duplicated from `memory/jsonl_memory.py` until PR #17 merges.
- `RunConfig.state_file` in `agents/models.py` still defaults to the old
  `artifacts/scratchpad.json` and is not used by the CLI. Raised with Area B.
- Resuming still requires `--dataset`. Checking that it matches the original run's
  input digest (FR-019) belongs in the harness.
- `mise run demo` uses the fixed run id `demo`, so once the harness exists a second
  demo run will resume the first instead of starting fresh.

## Changelog
- 2026-09-29: scaffold created
- 2026-10-28: `--state-file` now names a run in the store (`<root>/<run_id>/scratchpad.json`) instead of a bare `WorkflowState` file; default changed to "new run"; component doc filled in
