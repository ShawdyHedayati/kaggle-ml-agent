# 0008: Record verifiable run evidence

- Status: Accepted
- Date: 2026-11-30
- Deciders: capstone workflow maintainers
- Requirements: FR-021, FR-024, NFR-001, NFR-005

## Context

The input manifest identified the dataset, and the summary and report described the
workflow outcome, but a reviewer could not verify the generated outputs or
reconstruct the software and effective execution settings from one record. The
append-only JSONL log also cannot be hashed by a record stored inside that same log
without creating an ordering or self-reference problem.

## Decision

Write `evidence.json` after the summary, report, and state snapshot are finalized.
Record the installed project version, Python version, dependency lock digest when
available, input digest, provider and requested model, provider-reported model
version when available, seed and effective split, effective plan and execution
settings, development CV metrics, final test metrics, and SHA-256 digests for the
input manifest and finalized run outputs.

Write JSON and Markdown artifacts through same-directory temporary files and replace
the final path atomically. The evidence file does not hash itself or
`execution_memory.jsonl`. Instead, after writing the evidence file, append an artifact
event containing its SHA-256 digest to the JSONL log. Fields unavailable in a given
installation or response are recorded as `unavailable` or `null`; no Git command or
network request is required at runtime. Unexpected exceptions are logged by class
and stage only, so provider or library messages cannot echo credentials or private
values into artifacts.

## Consequences

- Reviewers can verify the manifest, summary, report, and state snapshot against
  `evidence.json` and compare the logged evidence digest with the JSONL event.
- Runs without package metadata or a lockfile remain usable and state that those
  values are unavailable.
- A failed artifact replacement leaves the previous complete file in place and
  removes its temporary file.
- The append-only log and evidence file each require an external trusted copy or
  signature if protection against later tampering is required; the internal digest
  chain detects accidental changes but is not a signature.
