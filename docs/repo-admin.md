# Repo Admin Runbook

One-time setup for whoever has admin on the GitHub repo (PM by default).

```bash
# 1. Generate lockfile and secrets baseline, commit them
uv lock
uvx --from detect-secrets detect-secrets scan --exclude-files 'uv\.lock|docs/sponsor/.*' > .secrets.baseline
git add -A && git commit -m "chore(infra): initial repo scaffold"
git push -u origin main

# 2. Then install hooks (after the first commit, since hooks block commits to main)
mise run setup

# 3. Labels + branch protection: either use the GitHub website (Settings > Branches,
#    Issues > Labels) or these scripts (need gh CLI + admin)
./scripts/create-labels.sh <owner>/<repo>
./scripts/apply-branch-protection.sh <owner>/<repo>
```

Then replace `@studentN` in `.github/CODEOWNERS` with real handles (via PR).

Notes:
- Branch protection only enforces on private repos if the account/org is on
  GitHub Pro, Team, or an Education plan. If it isn't, the pre-commit
  `no-commit-to-branch` hook and CI are the fallback guardrails.
- Required status check names must match CI job names exactly. If you rename a job
  in `ci.yml`, re-run the protection script with the new names.
