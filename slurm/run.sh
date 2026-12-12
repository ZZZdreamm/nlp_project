#!/bin/bash
# Właściwy przebieg llmbench na klastrze (po udanym smoke teście - venv już jest).
# Zasoby podaje się w sbatch, argumenty po nazwie skryptu trafiają do `llmbench run`. Przykłady: docs/PLGRID.md.
#   Athena, 1 GPU: sbatch -A <grant>-gpu-a100 -p plgrid-gpu-a100 --gres=gpu:1 slurm/run.sh
#   Athena, 2 GPU: sbatch -A <grant>-gpu-a100 -p plgrid-gpu-a100 --gres=gpu:2 -c 32 --mem=240G slurm/run.sh
#   kontrolny:     sbatch ... slurm/run.sh --config configs/anchor_qwen25.yaml
#SBATCH -J llmbench
#SBATCH -c 16
#SBATCH --mem=120G
#SBATCH -t 02:00:00
#SBATCH -o llmbench-%j.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
source slurm/env.sh
source "$VENV/bin/activate"
scontrol show job "${SLURM_JOB_ID}" | grep -oE '(SubmitTime|StartTime)=[^ ]+' || true
nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv
python -m llmbench run "$@"
