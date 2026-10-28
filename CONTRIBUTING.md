# Contributing

Short version: **never push to main, one issue = one branch = one PR, docs ship with code.**

## 1. Workflow

```
issue  ->  branch off main  ->  commits  ->  mise run check  ->  PR  ->  review  ->  squash merge
```

1. Pick or create an issue (use the Task template). Assign yourself.
2. Update main and branch off it:
   ```bash
   git switch main && git pull
   git switch -c feat/12-eda-profile
   ```
3. Commit small and often (format below).
4. Before pushing: `mise run check`
5. Open a PR, fill in the template, request review. CODEOWNERS auto-requests the right people.
6. Address comments, resolve conversations, then **squash merge**. The branch auto-deletes.

## 2. Branch names

`<type>/<issue#>-<short-kebab-desc>`

| type | use for |
| -- | -- |
| `feat` | new behavior |
| `fix` | bug fix |
| `docs` | docs only |
| `refactor` | no behavior change |
| `test` | tests only |
| `chore` / `ci` | tooling, deps, CI |
| `spike` | timeboxed experiment (code doesn't merge, findings doc does) |

Examples: `feat/12-eda-profile`, `fix/31-jsonl-dup-events`, `docs/7-adr-provider-choice`

Branches should live **days, not weeks**. If yours is getting big, split it.

## 3. Commit messages: Conventional Commits

Enforced by a commit-msg hook, and CI runs the same check on PR titles
(`scripts/check_commit_msg.py`, the one place the type list lives).

```
<type>(<scope>): <imperative summary, lowercase, no period>

<optional body: why, not what>
```

Types: `feat`, `fix`, `docs`, `refactor`, `test`, `chore`, `ci`, `perf`, `build`, `spike`
(add `!` before the colon for a breaking change)

Scopes: `llm`, `graph`, `ml-tools`, `memory`, `cli`, `docs`, `infra`

Merge commits git writes for you (`git merge main`, `git pull`, GitHub's
"Update branch") and `fixup!` / `squash!` commits pass the hook. They get
squashed away on merge. PR titles never get that pass.

```
feat(ml-tools): add cardinality threshold to one-hot encoder
fix(memory): prevent duplicate events on replay
docs(graph): document retry counter transitions
```

## 4. Pull requests

- **PR title = the squash commit**, so it must also be a Conventional Commit (CI checks it).
- Keep PRs under ~400 changed lines when possible.
- Link the issue (`Closes #12`).
- Draft PRs are encouraged for early feedback.

## 5. Merge rules (enforced on GitHub)

- No direct pushes to `main`, including admins
- 1 approval required, from a CODEOWNER of the files touched
- All CI checks green: `lint`, `test (ubuntu)`, `test (windows)`, `secrets`, `docs-check`, `pr-title`
- Branch up to date with main, all conversations resolved
- Squash merge only, linear history

## 6. Reviews

- Review turnaround: **within 24 hours** on school days. Say so in Discord if you can't.
- Review for: correctness, tests, docs, leakage risks, and whether the LLM can bypass a gate.
- Be specific. Suggest code with GitHub suggestions when it's small.
- Approve when it's good enough and safe, not when it's how you'd write it.

## 7. Definition of done

- [ ] Typed code, small functions
- [ ] Unit tests for new behavior (offline, no network)
- [ ] Docstrings on every public module, class, function
- [ ] Component doc updated in `docs/components/`
- [ ] ADR added if an architectural decision was made
- [ ] `mise run check` green

## 8. Changing shared contracts (`agents/models.py`)

Everyone depends on it. Post in Discord first, tag affected owners, keep changes
additive where possible, and bump `SCHEMA_VERSION` when a stored shape changes.

## 9. Secrets and data

- Keys go in `.env` (gitignored). Never in code, prompts, logs, or issues.
- Datasets go in `data/` (gitignored). Tiny test data goes in `tests/fixtures/`.
- If you leak a key: rotate it immediately, then tell the team. Deleting the commit is not enough.

## 10. Changing direction

Plans will change. Use `docs/process/change-management.md`: small changes are the
owner's call, medium ones need a change-request issue + ADR, large ones go through
sprint review and the sponsor. Unsure if something works? Run a spike first.

## 11. Emergency bypass

`git commit --no-verify` skips local hooks. Don't. CI runs the same checks anyway.
