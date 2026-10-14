#!/usr/bin/env bash
# Protects `main` on GitHub. Requires: gh CLI, logged in, ADMIN on the repo.
# Usage: ./scripts/apply-branch-protection.sh owner/repo
# NOTE: private repos need GitHub Pro/Team (or an Education org) for this to be enforced.
set -euo pipefail
REPO="${1:?usage: $0 owner/repo}"

gh api -X PUT "repos/${REPO}/branches/main/protection" \
  -H "Accept: application/vnd.github+json" \
  --input - <<'JSON'
{
  "required_status_checks": {
    "strict": true,
    "contexts": ["lint", "test (ubuntu-latest)", "test (windows-latest)", "secrets", "docs-check", "pr-title"]
  },
  "enforce_admins": true,
  "required_pull_request_reviews": {
    "required_approving_review_count": 1,
    "require_code_owner_reviews": true,
    "dismiss_stale_reviews": true
  },
  "restrictions": null,
  "required_linear_history": true,
  "required_conversation_resolution": true,
  "allow_force_pushes": false,
  "allow_deletions": false
}
JSON

# Squash-merge only, auto-delete merged branches
gh api -X PATCH "repos/${REPO}" \
  -F allow_squash_merge=true -F allow_merge_commit=false -F allow_rebase_merge=false \
  -F delete_branch_on_merge=true -f squash_merge_commit_title=PR_TITLE -f squash_merge_commit_message=PR_BODY

echo "main is protected on ${REPO}"
