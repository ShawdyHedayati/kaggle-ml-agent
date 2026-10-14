# 0001: Bounded LLM with a layered, headless architecture

- Status: Accepted
- Date: 2026-09-29
- Deciders: team
- Requirements: NFR-003, NFR-004, NFR-008, NFR-011

## Context
The sponsor wants an agentic ML workflow that is auditable and reproducible, runs
headless on laptops and HPC, and may grow beyond the capstone.

## Options considered
1. LLM writes and runs code (autonomous data scientist): flexible, but unsafe, non-reproducible, hard to test.
2. LLM proposes typed plans; deterministic tools execute; graph sequences: less flexible, fully testable.

## Decision
Option 2. The LLM only returns Pydantic-typed proposals and critiques. Deterministic
tools own all data and model operations. Layers depend downward only. The core has no
UI and is driven through `workflow_harness.run(RunConfig)`.

## Consequences
- Every component is testable offline with `--provider none`.
- New tools/providers/storage plug in at defined seams (see architecture.md).
- Anything the LLM wants that isn't a registered tool is out of scope by design.
