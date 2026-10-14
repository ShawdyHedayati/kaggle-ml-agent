# Scope and Priorities

Owner: PM. Draft until the sponsor confirms (see `open-questions.md`).

When time or feasibility gets tight, we cut from the **bottom up**. Nothing moves
between tiers without going through `docs/process/change-management.md`.

## Must (the project fails without these)
| Item | Req IDs | Area |
| -- | -- | -- |
| Deterministic ingest, EDA, task framing on one tabular CSV | FR-001..005 | C |
| Leakage-safe preprocessing in sklearn Pipelines, seeded split | FR-009..011, NFR-002 | C |
| Dummy baseline + at least 2 real models, small CV search | FR-007, FR-012, FR-4.1 | C |
| Test-set metrics and a readable report | FR-014, FR-5.2 | C, E |
| Explicit state graph with bounded retries | FR-017, NFR-007 | B |
| JSONL event log + state snapshot | FR-018, FR-7.1 | D |
| Deterministic supervisor checks (plan shape, pre-execution, outcome) | FR-6.1 | A |
| Offline mode (`--provider none`) for tests and demo | NFR-008 | A, E |
| CLI with mandated flags; `mise run setup/test/lint/demo` | proposal 4, acceptance | E |
| Docs + tests for everything above | NFR-012, NFR-016 | all |

## Should (core value, expected by the sponsor)
| Item | Req IDs | Area |
| -- | -- | -- |
| LLM planner + LLM critique in the 4 gates via pydantic-ai | FR-2, FR-6 | A |
| Self-critique loop showing R² improvement | proposal milestone | A, B |
| Context compaction for small models | FR-7.2, FR-020 | D |
| Resume from checkpoint | FR-019 | D, B |
| ELI5 summary | proposal | A |
| Kaggle API download + input manifest with digests | FR-001, FR-002 | E |
| min(precision, recall) @ 15% metric | proposal 3 | C |
| ask_user clarification | FR-6.2 | B |

## Could (stretch, only if Must + Should are solid)
| Item | Req IDs | Area |
| -- | -- | -- |
| FastMCP tool server | proposal 2 | E, C |
| CSUSM HPC / SLURM run | proposal 6 | E |
| SQLite run index | calibration | D |
| LightGBM, QuantileTransformer, log-transform target | calibration, proposal | C |
| Group/time-aware splits | requirements stretch | C |

## Won't (this term)
Web UI, executing generated code, image/audio/text/time-series data, datasets over 50 MB.

## Change history
| Date | Change | Record |
| -- | -- | -- |
| 2026-09-29 | Initial draft | n/a |
