# Onboarding: your first day in the repo

Do these in order. Ask in Discord if anything breaks, and paste the full error.

## 1. Tools (once per computer)

**Windows (PowerShell):**
```powershell
winget install --id Git.Git -e
winget install --id jdx.mise -e
```
**Mac:**
```bash
brew install git mise
```
Close and reopen your terminal (and VS Code) after installing. On Windows, use **Git Bash**
as your terminal (VS Code: `Ctrl+Shift+P` > "Terminal: Select Default Profile" > Git Bash).

## 2. Make sure git uses the right GitHub account

Set your name and email (use the email on your GitHub account):
```bash
git config --global user.name "Your Name"
git config --global user.email "you@example.com"
```

Git for Windows logs in through a browser the first time you push or clone a private
repo. Make sure you're signed into **your** GitHub account in the browser first. If git
keeps using a different account, open Windows **Credential Manager** > Windows
Credentials, remove the `git:https://github.com` entries, and try again.

## 3. Accept the invite and clone

Accept the collaborator invite (email or github.com/notifications), then:
```bash
mkdir -p ~/dev && cd ~/dev
git clone https://github.com/ShawdyHedayati/kaggle-ml-agent.git
cd kaggle-ml-agent
code -n .
```
In VS Code: trust the folder, install the recommended extensions.

## 4. Set up the environment

```bash
mise trust
mise install
mise run setup
mise run check     # should be green
```

## 5. Your first PR (practice the workflow)

1. Branch off main:
   ```bash
   git switch main && git pull
   git switch -c docs/<issue#>-onboard-<yourname>
   ```
2. Make your changes:
   - `docs/PLAN.md`: confirm your row, fill in your GitHub handle, update your Sprint tasks
   - `.github/CODEOWNERS`: replace your `*_HANDLE` placeholder with your username
   - `docs/spikes/0001-sprint0-feasibility.md`: fill in your section (whatever you have so far)
   - `docs/components/<your-area>.md`: fill in Purpose and the files you own
3. Commit with a Conventional Commit message:
   ```bash
   git add -A
   git commit -m "docs(plan): add <yourname> onboarding and area details"
   git push -u origin HEAD
   ```
4. Open the PR: go to the repo on github.com, click **Compare & pull request** on the
   yellow banner, and set base = `main`. Make sure the **PR title** is also a Conventional Commit, fill in the template, and wait for review.

## Rules to remember

- Never commit to `main`. Branch names: `<type>/<issue#>-<desc>`
- Commits and PR titles: `type(scope): summary` (types: feat, fix, docs, refactor, test, chore, ci). Spike branches use `spike/`, but their commits use `docs` or `chore`.
- Docs ship with code. `src/` changes without `docs/` changes fail CI.
- No keys, `.env`, or datasets in git. Hooks will stop you; don't bypass them.

Full details: `CONTRIBUTING.md`. AI assistant rules: `AGENTS.md`.
