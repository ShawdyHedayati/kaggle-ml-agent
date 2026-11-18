#!/bin/bash
# One pipeline run on a CSUSM HPC compute node. Every argument goes to the CLI.
# Setup and details: docs/hpc.md.
#
#   cd ~/kaggle-ml-agent
#   sbatch scripts/hpc/run.sbatch --dataset /data/users/$USER/cars.csv --target price
#
# Compute nodes can't reach Kaggle, so pass a CSV you uploaded (docs/hpc.md, Data).
#
#SBATCH -J kaggle-ml-run
#SBATCH --partition=CPU
#SBATCH --get-user-env
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=01:00:00
#SBATCH --output=artifacts/slurm-%j.out

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
echo "node: $(hostname)  job: $SLURM_JOB_ID  cpus: $SLURM_CPUS_PER_TASK  start: $(date)"
echo "args: $*"
.venv/bin/python agent_cli.py "$@"
echo "done: $(date)"
