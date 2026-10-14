Get this branch ready for a pull request.

1. Confirm the branch name follows `<type>/<issue#>-<desc>` and we are NOT on main.
2. Run `mise run check`. Fix failures and re-run until green.
3. Check `git diff main...HEAD --name-only`. If `src/` changed but nothing in `docs/`
   changed, run the /document steps.
4. Check no secrets, datasets, `.env`, or `artifacts/` files are staged.
5. Draft a PR title in Conventional Commits format and a PR body that fills in
   `.github/pull_request_template.md`, including how it was tested.
6. Print the title and body. Do not push unless I ask.
