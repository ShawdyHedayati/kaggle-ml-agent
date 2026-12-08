# 0005: Opt-in Gemini planning in the CLI

- Status: Accepted
- Date: 2026-11-24
- Requirements: FR-2.1, FR-006, FR-008, FR-023, NFR-007, NFR-008

## Context

The live planner accepts a pydantic-ai model. The CLI and harness need to supply
one when a user chooses Gemini and keep the demo and tests runnable offline.

## Options considered

1. Select the provider when an API key is present. This makes shell credentials
   affect runs that previously used the deterministic planner.
2. Select the provider with the CLI flag and read credentials only for the
   selected provider. This keeps live calls opt-in.

## Decision

Use `--provider gemini` to opt in. The harness constructs a Google model with the
configured key and invokes the existing typed planner. Both runners share the
same planning stage. The graph awaits that synchronous stage in a worker thread
for Gemini so that the planner can run its async client. The graph passes prior
gate feedback to later plan attempts.

Default to Google's rolling `gemini-flash-latest` alias. `GEMINI_MODEL` can pin a
specific model ID for runs that need to use the same version.

## Consequences

The Gemini API receives the facts needed for planning. The harness applies the
deterministic scoring policy, reviews the proposal through the existing gates,
runs the ML tools, and renders the final report locally. The key lives in the
environment, outside the run configuration and artifacts. `--provider none`
stays the default.

Google can change the model behind the alias, so planning results may change
between runs that use it. [Gemini model versions](https://ai.google.dev/gemini-api/docs/models#model-versions)
