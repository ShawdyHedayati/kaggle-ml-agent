Document the code changed on this branch so it meets docs/standards/documentation.md.

1. Run `git diff main...HEAD --name-only` to find changed files.
2. For every changed public module, class, and function in `src/`, add or fix Google-style
   docstrings (Args, Returns, Raises). Module docstrings must list owner and requirement IDs.
3. Update the matching `docs/components/<area>.md`: behavior, inputs/outputs, failure modes,
   and any new config. Describe what the code does now, not future plans.
4. If an architectural decision was made, draft an ADR with /new-adr.
5. Run `mise run lint` and fix any `D` (docstring) errors.
6. Summarize what you documented.
