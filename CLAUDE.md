# CLAUDE.md

@AGENTS.md

## Claude Code specifics

- Shared settings live in `.claude/settings.json` (committed). Personal overrides go in
  `.claude/settings.local.json` (gitignored).
- Team slash commands: `/document`, `/pr-ready`, `/new-adr`, `/new-component-task`, `/spike-report`.
- Use plan mode for anything touching more than one component.
