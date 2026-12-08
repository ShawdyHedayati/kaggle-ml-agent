# Running on the CSUSM HPC

- Owner: Area E (Shawdy)
- Status: Paused (see Not done yet). When last used, the offline demo ran as SLURM
  job 152047 on `cpu001` on 2026-11-17, with the same results as on a laptop.
- Requirements: proposal section 6 (HPC run), NFR-004 (same results on any machine)

## What the cluster is
| | |
| -- | -- |
| Web portal | https://hpc-ondemand.csusm.edu/ (shell, files, desktop) |
| SSH | `ssh <campus-username>@hpc-login.csusm.edu`, from a wired campus network, the campus VPN (GlobalProtect), or CougarApps |
| Scheduler | SLURM 21.08.8. Example scripts in `/cm/shared/examples/` |
| Partitions | `CPU` (2 nodes), `GPU` (5 nodes, 8x NVIDIA A5500 each), `HIMEM` (2 nodes) |
| Storage | `/home/<you>` 100 GB, `/data/users/<you>` multi-TB, `/scratch/<you>` temporary |
| Help | hpcsupport@csusm.edu (software installs, firewall exceptions) |

Source: https://www.csusm.edu/iits/iitsforyou/hpc/ and our own checks.

What the login node can and can't reach (checked 2026-11-17; Ollama and Hugging Face
checked later by Bellarose):

| Reachable | Blocked |
| -- | -- |
| PyPI, conda-forge, github.com (clone), huggingface.co | astral.sh, GitHub release downloads, kaggle.com, ollama.com, registry.ollama.ai |

Because ollama.com and registry.ollama.ai are blocked, Ollama can't be installed or pull
models on the cluster as it is.

No sudo. Everything below installs into your home folder.

## One-time setup
Run these in the portal's shell (Clusters, Shell Access) on `hpc-login`.

1. **uv**, from PyPI (its usual installer at astral.sh is blocked):
   ```bash
   python3 -m pip install --user uv
   echo 'export PATH="$HOME/.local/bin:$PATH"' >> ~/.bashrc
   source ~/.bashrc
   ```
2. **Python 3.12.** The system has 3.9, and `uv python install` fails because GitHub
   release downloads are blocked. conda-forge works:
   ```bash
   module load micromamba/2.3.3
   micromamba create -y -p ~/envs/py312 -c conda-forge python=3.12
   ```
3. **Get the code.** The repo is private. Which way works depends on whose account you
   use:

   **Repo owner (Shawdy):** make a fine-grained GitHub token: only this repo, Contents
   read-only, expiring at the end of the term. The password prompt wants the token, not
   your GitHub password. The first two lines stop git trying to open a graphical
   password window, which fails in the browser shell.
   ```bash
   unset SSH_ASKPASS
   export GIT_ASKPASS=
   git clone https://<github-username>@github.com/ShawdyHedayati/kaggle-ml-agent.git
   ```

   **Collaborators (everyone else):** a fine-grained token can only reach repos owned by
   you or by an organization you belong to, so it can't see this repo. Two options:
   - **Upload (recommended).** On your laptop, clone the repo and zip it without the
     `.venv` folder. Upload the zip with the portal's file browser (Files, Home
     Directory), then in the portal shell:
     ```bash
     cd ~ && unzip kaggle-ml-agent.zip && cd kaggle-ml-agent
     ```
     To update later, upload a fresh zip and unzip it over the old folder.
   - **Classic token.** Make a classic token with the `repo` scope and the shortest
     expiry that covers your run, and use it with the clone commands above. The `repo`
     scope reaches every private repo you can access, not just this one, so delete the
     token when you're done.

4. **Install**, with that Python and no Python downloads:
   ```bash
   cd ~/kaggle-ml-agent
   export UV_PYTHON_DOWNLOADS=never
   uv sync --python ~/envs/py312/bin/python
   uv run python -c "import kaggle_ml_agent, sklearn; print('ok', sklearn.__version__)"
   ```

To update later: `git pull` (or upload a fresh zip), then the `uv sync` line again.

## Running jobs
Don't run the pipeline on the login node. Submit it:

```bash
cd ~/kaggle-ml-agent
sbatch scripts/hpc/demo.sbatch          # five datasets, one line each
squeue -u $USER                         # PD = waiting, R = running, gone = done
cat artifacts/slurm-<job id>.out
```

One run on your own CSV, with any CLI flags:

```bash
sbatch scripts/hpc/run.sbatch --dataset /data/users/$USER/cars.csv --target price
```

Run folders (`report.md`, `summary.json`, events) land in `artifacts/` as usual. Open
them in the portal's file browser.

The scripts ask for 4 CPUs on the `CPU` partition, and 30 minutes (`demo`) or 1 hour
(`run`). Change the `#SBATCH` lines if a dataset needs more.

## Data
Kaggle is blocked from the cluster, so `--dataset owner/dataset` doesn't work here.
Either:
- download it on your laptop (`python agent_cli.py --dataset owner/dataset` caches it in
  `artifacts/datasets/`), then upload the CSV with the portal's file browser to
  `/data/users/<you>/`; or
- ask hpcsupport@csusm.edu for a firewall exception for kaggle.com.

Datasets don't go in git (the pre-commit hook blocks them).

## Not done yet
- GPU jobs. Nothing in the pipeline needs a GPU.
- Local LLMs. Ollama can't install or pull models while ollama.com and
  registry.ollama.ai are blocked. The live planner uses Gemini (`--provider gemini`,
  ADR 0005); whether the cluster can reach the Gemini API hasn't been checked, so run
  the offline planner here.
- Firewall exceptions for kaggle.com and Ollama.

HPC work stopped here on 2026-11-24: the professor and our mentor decided it isn't worth
more time this term. This page records what worked so a later team can pick it up.

## Changelog
- 2026-11-17: first HPC run; setup steps, job scripts, and what's blocked
- 2026-12-07: Ollama and Hugging Face reachability; collaborator setup without a
  fine-grained token (PR #48 review)
