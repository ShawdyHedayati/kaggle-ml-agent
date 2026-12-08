<!-- PR title MUST follow Conventional Commits, e.g. `feat(ml-tools): add cardinality check`. CI enforces this. -->

## What & why
<!-- 1 to 3 sentences. What changed and why. -->

Closes #

## Area
- [ ] LLM / supervisors
- [ ] State machine / contracts
- [ ] ML tools
- [ ] Memory / compaction
- [ ] CLI / harness / infra

## How I tested it
<!-- Commands you ran, fixtures used, output you checked. -->

## Documentation (REQUIRED)
- [ ] Every new/changed public function, class, and module has a Google-style docstring
- [ ] `docs/components/<area>.md` updated (or label `docs-not-needed` applied with a reason below)
- [ ] Architecture or contract change? New ADR in `docs/adr/`
- [ ] Contract change in `agents/models.py`? Pinged affected owners in Discord

## Checklist
- [ ] `mise run check` passes locally
- [ ] No secrets, datasets, or run artifacts committed
- [ ] No raw LLM transcripts, exception text from providers, or dataset rows in event payloads (NFR-006)
- [ ] Branch is up to date with `main`

## AI assistance
<!-- Which tools (Claude, Codex, etc.) and for what. You are responsible for every line you submit. -->
