#!/bin/bash
# Offline demo on a CSUSM HPC compute node: the car fixture plus four scikit-learn
# datasets, one line each. Setup and details: docs/hpc.md.
#
#   cd ~/kaggle-ml-agent && sbatch scripts/hpc/demo.sbatch
#
#SBATCH -J kaggle-ml-demo
#SBATCH --partition=CPU
#SBATCH --get-user-env
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=00:30:00
#SBATCH --output=artifacts/slurm-%j.out

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
echo "node: $(hostname)  job: $SLURM_JOB_ID  cpus: $SLURM_CPUS_PER_TASK  start: $(date)"
# The venv was built on the login node. Home is shared, so the compute node sees it,
# and using its python directly means nothing is installed or downloaded here.
.venv/bin/python scripts/demo_datasets.py
echo "done: $(date)"
