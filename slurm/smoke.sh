#!/bin/bash
# Smoke test na klastrze PLGrid: środowisko, instalacja vLLM, krótki przebieg llmbench.
# Konto, partycję i GPU podaje się w wywołaniu sbatch (pełny opis: docs/PLGRID.md):
#   Athena: sbatch -A <grant>-gpu-a100 -p plgrid-gpu-a100 --gres=gpu:1 slurm/smoke.sh
#   Lem:    sbatch -p plgrid-lem-gpu-h100 --gres=gpu:hopper:1 slurm/smoke.sh
# Przy 2+ GPU dodatkowo sprawdza tensor parallelism (vllm bench latency).
#SBATCH -J llmbench-smoke
#SBATCH -c 16
#SBATCH --mem=120G
#SBATCH -t 00:45:00
#SBATCH -o smoke-%j.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
source slurm/env.sh
MODEL="${SMOKE_MODEL:-Qwen/Qwen3-0.6B}"
step() { echo; echo "== $(date +%T) $*"; }   # godzina przy każdym kroku - widać, ile trwa instalacja i start vLLM

step "Job ${SLURM_JOB_ID:-?} na $(hostname)"
scontrol show job "${SLURM_JOB_ID}" | grep -oE '(SubmitTime|StartTime)=[^ ]+' || true
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-<brak>}"

step "GPU"
nvidia-smi
nvidia-smi topo -m || true

step "Internet z węzła obliczeniowego"
curl -sSI --max-time 15 https://huggingface.co | head -1 || echo "BRAK dostępu do huggingface.co"
curl -sSI --max-time 15 https://pypi.org/simple/ | head -1 || echo "BRAK dostępu do pypi.org"

step "Dysk: $LLMBENCH_BASE"
df -h "$LLMBENCH_BASE" | tail -1

step "Instalacja (uv + Python 3.12 + vLLM)"
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | env UV_NO_MODIFY_PATH=1 sh
[ -x "$VENV/bin/python" ] || uv venv --python 3.12 "$VENV"
source "$VENV/bin/activate"
uv pip install -e ".[dev,vllm]" --torch-backend=auto
uv pip show -q flashinfer-cubin 2>/dev/null || flashinfer download-kernels --mode minimal \
    || echo "UWAGA: flashinfer download-kernels nie powiódł się"
python -c "import torch, vllm; print('torch', torch.__version__, 'cuda', torch.version.cuda, '| vllm', vllm.__version__)"
du -sh "$VENV"; quota -s -f ~ 2>/dev/null | tail -2 || true

step "Przepustowość pamięci GPU (kopiowanie 4 GiB; informacyjnie, do weryfikacji wartości z karty katalogowej)"
python - <<'PY'
import time, torch
a = torch.empty(2 * 2**30, dtype=torch.bfloat16, device="cuda"); b = torch.empty_like(a)
for _ in range(3):
    b.copy_(a)
torch.cuda.synchronize(); t = time.perf_counter()
for _ in range(20):
    b.copy_(a)
torch.cuda.synchronize()
print(f"{torch.cuda.get_device_name()}: {2 * a.nbytes * 20 / (time.perf_counter() - t) / 1e9:.0f} GB/s (odczyt + zapis)")
PY

step "llmbench"
python -m llmbench info
python -m llmbench run --backend vllm --models "$MODEL" --quick

NGPU=$(echo "${CUDA_VISIBLE_DEVICES:-0}" | tr ',' '\n' | wc -l)
step "Podsumowanie llmbench (kolumny Granica kontekstu i KV [tok] nie powinny być puste)"
awk '/^## Podsumowanie/{p=1} p && /^## .*\//{exit} p' results/*_"${SLURM_JOB_ID}"/report.md || true

step "vllm bench latency, TP=$NGPU (porównanie z llmbench --quick: wejście 128, wyjście 32, batch 1)"
vllm bench latency --model "$MODEL" --tensor-parallel-size "$NGPU" --disable-prefix-caching \
    --input-len 128 --output-len 32 --batch-size 1 --num-iters-warmup 3 --num-iters 10

step "Koniec"
