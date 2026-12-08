# Plan of Attack

**Principle (from the sponsor):** the ML executor is the product, the LLM is a bounded
co-pilot. We build the deterministic core first, wrap it in a graph, then add the LLM.

Sources of truth, in priority order when they disagree:
1. `docs/sponsor/scope-calibration.md` (latest, scaled-down scope)
2. `docs/sponsor/requirements.md` (full FR/NFR list, acceptance matrix)
3. `docs/sponsor/proposal.pdf` (original vision, timeline, CLI flags)

Conflicts between them are tracked in [open-questions.md](open-questions.md).

## Team and roles

Roles as of Oct 13 (owners: confirm your row and fill in your GitHub handle via PR).

### Project manager: Shawdy
Shawdy is one of the 5 students, so the PM role sits **on top of** one component area.
Recommended: Area E, because its infra and integration work overlaps with PM duties
(repo admin, CI, demo runs, sponsor-facing acceptance). To keep that load fair:
- every owner writes the integration test for their own piece; E wires them together
- E's backup (D) takes over Kaggle download or E2E test upkeep if PM work spikes
- PM work is real work: it counts in sprint planning like any task

PM responsibilities:
- Runs sprint planning, sprint reviews, and the weekly sync
- Keeps the issue board, `docs/PLAN.md`, `docs/scope.md`, and `open-questions.md` current
- Main contact with the sponsor; batches questions and records answers
- Runs the change process when we need to pivot (`docs/process/change-management.md`)
- Tracks risks and calls scope cuts early instead of late

### Component areas (from the sponsor's split)

| Area | Owner | Backup | Summary |
| -- | -- | -- | -- |
| A. LLM prompts & 4 supervisors | Bellarose (@BellaroseJardin) | TBD | pydantic-ai, plan generation, critique gates |
| B. pydantic-graph state machine + contracts | Isak (@sakerogrejer), confirmed | Kyle | nodes, transitions, retries, ask_user, `models.py` |
| C. scikit-learn ML tools | Kyle (@kyle-bertrand), confirmed | Spencer | EDA, preprocessing, fitting, CV, metrics |
| D. Memory, JSONL, compaction | Spencer (@spencerpcode-cmd), confirmed | Shawdy | event log, snapshots, resume, compaction |
| E. CLI, Kaggle, harness, E2E tests, repo infra | Shawdy | TBD | integration lead for the code |

Backups review the owner's PRs and could pick up the work. Suggested rotation:
A backs up E, B backs up A, C backs up B, D backs up C, E backs up D.

### Picking roles
1. Everyone reads this plan and `docs/architecture.md`.
2. Everyone else posts their **top 2 areas** from A to D in Discord (plus anything they really don't want). If someone strongly wants E, Shawdy takes a different area instead.
3. PM assigns, balancing preference and experience, and fills in the table via PR.
4. PM updates `.github/CODEOWNERS` with real handles.

Roles can change at a sprint review if the work shifts. That's normal, see below.

## Milestones

> **This is a baseline, not a contract.** We expect to change approach or goals as we
> learn what's feasible. Every sprint ends with a review where we keep, cut, or change
> scope using `docs/process/change-management.md`. Scope priorities live in `docs/scope.md`.

Dates assume the term ends around **Dec 11**. Adjust once we confirm the course calendar.

A box is checked when the work is merged to `main` (or, for process items, actually
happened). Anything in review links its PR.

### Sprint 0: Foundation (Sep 29 to Oct 4)
Goal: everyone can build, test, and open a PR. Roles picked. Biggest unknowns spiked.
- [x] PM/E: repo settings, labels, `uv lock` committed
- [ ] PM/E: branch protection (not doing: needs GitHub Pro on a private repo, so `main` is
  protected by process: hooks, CI, PM review, squash merges)
- [x] PM: run role picking, fill in the table and CODEOWNERS
- [x] PM: send sponsor questions from `open-questions.md` (answers still to be recorded there)
- [x] All: clone, `mise run setup`, `mise run check` green on your machine (Windows + Mac/Linux)
- [x] All: open a tiny PR (add your name to the table above) to practice the workflow
- [ ] B: review and merge v0 contracts in `agents/models.py` with input from everyone

**Feasibility spikes** (timeboxed, 2 to 4 hours each, results in `docs/spikes/`):
- [x] A: which LLMs can we actually reach? (Ollama on our laptops, sponsor key, HPC)
- [x] A: can a small model (llama3.1:8b / flash) return valid structured output reliably?
- [x] B: hello-world pydantic-graph with 3 nodes, a retry, and a pause/resume
- [x] C: pick the car dataset; does a plain sklearn pipeline run under 3 min on a laptop?
  (`all_ultimate_cars.csv`, target `Avg_Cost`; full search budget runs in under 5 s, see spike 0001)
- [ ] D: what does a JSONL log for one fake run look like, and how many tokens is it?
  (in progress: minimal 8-event run measured; the multi-iteration numbers are still an estimate, see `docs/spikes/0001-sprint0-feasibility.md`)
- [ ] E (Shawdy): Kaggle API download works on Windows and Mac; FastMCP hello-world
  (not written up yet, spike 0001 section is empty)

Spike results decide whether Sprint 1 goes as written.

### Sprint 1: Deterministic core (Oct 5 to Oct 18)
Goal: pure-Python pipeline works end to end with no graph and no LLM.
- [x] C: `profile_dataset`, `infer_task`, plus `ml_tools/schemas.py` (ADR 0003) (#26)
- [x] C: `build_preprocessor`, `split_data`, baselines, `search_and_fit`, `evaluate` (#27)
- [x] D: `JsonlRunStore` append/read and snapshots (#17), `RunStore` protocol additions (#33)
- [ ] D: SQLite run index (not started)
- [x] B: node definitions + transitions table in docs, graph skeleton with stub nodes (#31)
- [x] A: offline planner (`provider="none"`), plan schema, pre-execution gate (deterministic)
- [x] E: `--state-file` aligned with the run store layout (#21)
- [x] E: CLI wiring to the harness, input manifest with SHA-256 (FR-002), linear runner (#42)
- [ ] E: Kaggle download (in review, #45)

### Sprint 2: Orchestrator (Oct 19 to Nov 1)
Goal: graph runs the full offline pipeline and writes JSONL + snapshot.
**Milestone: car dataset cleaned and modeled with no manual steps (proposal Phase 2).**
- [ ] B: all 9 nodes live, bounded retries, ask_user pause/resume (#46)
- [ ] D: snapshot save/load, resume from checkpoint (FR-019)
  (snapshots in #17 and node registry in #36 are merged; resume waits on B's `resume_workflow`)
- [ ] C: min(precision, recall) @15% custom metric, feature importances
- [x] E: offline E2E integration test in CI (`tests/integration/test_smoke.py`, #42)

### Sprint 3: LLM + self-critique (Nov 2 to Nov 15)
Goal: live planner and 4 supervisors with bounded revision loop.
**Milestone: demonstrate R² improvement across iterations (e.g. ~0.26 to ~0.79).**
- [x] A: pydantic-ai planner, 4 supervisors, exponential backoff (#35, #39, #40).
  The CLI can use Gemini for planning.
- [ ] D: compaction at ~8k tokens without losing audit evidence
- [ ] C: log-transform target, QuantileTransformer option
- [ ] B + A: test proving LLM text cannot bypass a failed deterministic gate (NFR-003)
  (A's side is tested in #35; B's routing on the real gates is #46)

### Sprint 4: Hardening (Nov 16 to Nov 29, Thanksgiving week is light)
- [ ] ELI5 summary, artifact bundle with digests, failure classification (FR-021, FR-023)
- [ ] Leakage test, reproducibility test (two identical runs), no-secrets-in-logs test (NFR-006, #24)
- [x] HPC run if access is granted (offline demo on `cpu001`, see `docs/hpc.md`)

### Sprint 5: Delivery (Nov 30 to Dec 11)
- [ ] Docs freeze: every component doc reflects real behavior, worked example in README
- [ ] Acceptance run: `mise run setup / test / lint / demo` on a clean machine
- [ ] Final presentation and handoff

## Integration contracts

These unblock parallel work. Agree on them in Sprint 0 and change them only by PR.

| Contract | Defined in | Producer | Consumers |
| -- | -- | -- | -- |
| `RunConfig`, `WorkflowState`, `Event`, `SupervisorReview` | `agents/models.py` | B | all |
| `ExecutionPlan` | `agents/models.py` | A + B | B, C |
| Tool signatures | `ml_tools/` + `ml_tools/registry.py` | C | B |
| `RunStore` protocol | `memory/repository.py` | D | B, E |
| CLI flags | `cli.py` | E | users, CI |

Rule: build against the contract with a stub or fake until the real piece lands.
Nobody waits on anybody.

## Team rhythm

- **Async standup** in Discord `#standup`, Mon and Thu: done / next / blocked
- **Weekly sync** (30 min, PM runs it): demo merged work, review board, unblock
- **Sprint review** (every 2 weeks, 45 min): what did we learn, keep / cut / change scope, re-plan next sprint
- **Issues** are the task list. If it's not an issue, it's not planned.
- **PR reviews** within 24 hours on school days
- **Sponsor questions** go in `open-questions.md` and get labeled `sponsor-question`

## Risks

| Risk | Mitigation |
| -- | -- |
| LLM access delayed | Offline planner is a first-class path; LLM is additive |
| Contract churn breaks others | Contract changes need lead + owner review; bump SCHEMA_VERSION |
| Integration crunch at the end | Offline E2E test in CI from Sprint 2 onward |
| Windows vs Mac drift | CI runs both; `.gitattributes` normalizes line endings |
| Docs rot | CI `docs-check` blocks code-only PRs |
| An approach turns out infeasible | Spikes early, scope tiers in `scope.md`, change process at every sprint review |
| Goal shifts mid-semester | Layered architecture keeps most components reusable; ADR records why |
