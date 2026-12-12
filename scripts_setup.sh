#!/bin/bash
# Lokalnie: venv + zależności przez uv. Użycie: ./scripts_setup.sh [vllm|hf]   (domyślnie vllm)
# vLLM ma własną przypiętą wersję torcha, dlatego torch nie jest instalowany osobno.
# Na klastrze PLGrid instalację robi slurm/smoke.sh (patrz docs/PLGRID.md).
set -euo pipefail
command -v uv >/dev/null || { echo "Brak uv - instalacja: https://docs.astral.sh/uv/"; exit 1; }
[ -d .venv ] || uv venv --python 3.12 .venv
source .venv/bin/activate
if [ "${1:-vllm}" = "vllm" ]; then
  uv pip install -e ".[dev,vllm]" --torch-backend=auto
  flashinfer download-kernels --mode minimal
else
  uv pip install -e ".[dev,hf]" --torch-backend=auto
fi
python -m llmbench info
