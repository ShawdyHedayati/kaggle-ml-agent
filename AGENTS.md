# AGENTS.md

Instructions for AI coding assistants (Claude Code, Codex, Cursor, etc.) working in
this repo. Humans: read this too, it's the short version of our standards.

## Project in one paragraph

A headless CLI that runs a supervised ML workflow on one tabular dataset per run.
Deterministic Python (pandas + scikit-learn) does ingestion, EDA, preprocessing,
training, CV, and metrics. An LLM (via pydantic-ai) proposes typed plans and critiques.
A pydantic-graph state machine sequences it. Every step is logged to JSONL.

## Hard rules

1. **The LLM never decides.** LLM output is a typed proposal. Deterministic validators
   accept or reject it. Never let model text fit a model, pick a metric, mutate data,
   or publish an artifact directly.
2. **No generated code execution.** Never add `eval`, `exec`, `subprocess` on model output,
   or dynamic package installs.
3. **No leakage.** All preprocessing goes inside sklearn `Pipeline` / `ColumnTransformer`
   and is fit on training data only. `random_state=42` by default.
4. **Offline must work.** Tests and `mise run demo` run with `--provider none`, no network.
5. **Never commit** `.env`, keys, `kaggle.json`, datasets, `artifacts/`, or JSONL/SQLite state.
6. **Stay in your lane.** Only edit files in the area the task is for. Touching
   `agents/models.py` or `pyproject.toml` requires calling it out in the PR.
7. **Never push to main.** Work on a branch named `<type>/<issue#>-<desc>`.

## Commands

- Setup: `mise run setup`
- Before finishing any task: `mise run check` (must pass)
- Auto-fix: `mise run fmt`
- Run: `uv run agent_cli.py --dataset tests/fixtures/cars_small.csv --target price --provider none`
- Add a dependency: `uv add <pkg>` (never `pip install`)

## Code standards

- Python 3.12, full type hints, mypy strict.
- Google-style docstrings on every public module, class, and function (ruff `D` rules enforce it).
  Module docstrings state: owner, purpose, requirement IDs (e.g. FR-009).
- Pydantic models for every boundary. Shared contracts live in `agents/models.py`.
- Small pure functions. ML logic in the `ml_tools/` package, never inside graph nodes.
- New tools are added with `@register_tool` in `ml_tools/registry.py`, not by editing the graph.
- Tests in `tests/unit/` mirror the module; mark end-to-end tests `@pytest.mark.integration`
  and live-LLM tests `@pytest.mark.llm`.

## Documentation is part of the task

A task is not done until:
- docstrings are written,
- `docs/components/<area>.md` reflects the new behavior,
- an ADR exists in `docs/adr/` if you made an architectural choice.
Describe what the code actually does, not what it will do someday.

## Spikes and experiments

- `experiments/` is scratch space: not imported by `src/`, relaxed standards.
- Spike findings go in `docs/spikes/` from the template. Spike code never merges into `src/`.
- Don't implement anything listed under Could/Won't in `docs/scope.md` unless the task says so.

## Commits

Conventional Commits: `feat(ml-tools): add cardinality check`. Types:
`feat`, `fix`, `docs`, `refactor`, `test`, `chore`, `ci`, `perf`, `build`, `spike`.
Scopes: `llm`, `graph`, `ml-tools`, `memory`, `cli`, `docs`, `infra`.
Checked by `scripts/check_commit_msg.py` (commit-msg hook + CI `pr-title`).

## Where things are

See `README.md` (layout), `docs/architecture.md` (design), `docs/PLAN.md` (who owns what),
`docs/sponsor/` (requirements, source of truth for FR/NFR IDs), `docs/scope.md` (current priorities).
