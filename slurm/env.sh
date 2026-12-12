# Wspólne środowisko jobów llmbench na klastrze. Użycie: source slurm/env.sh
#
# LLMBENCH_BASE - katalog na Pythona, venv, cache i wagi modeli. Musi być na dużym dysku, nie w $HOME
# (Athena: $HOME ma 10 GB, sam vLLM z torchem zajmuje kilka GB, Qwen3-32B ok. 61 GiB).
#   Athena: domyślnie $SCRATCH/llmbench (uwaga: pliki starsze niż 30 dni są kasowane).
#   Lem:    brak $SCRATCH - przed sbatch: export LLMBENCH_BASE=<katalog grupy z PD-info>/llmbench
# LLMBENCH_ENV - opcjonalnie osobny katalog na venv, Pythona i cache kompilacji (dziesiątki tysięcy małych plików).
#   Lem: WCSS zaleca małe pliki trzymać w /home, nie na Lustre (PD ma też limit liczby plików),
#   a w PD duże pliki - więc modele w PD, env w $HOME:  export LLMBENCH_ENV=$HOME/llmbench-env
: "${LLMBENCH_BASE:=${SCRATCH:?Brak \$SCRATCH - ustaw LLMBENCH_BASE (patrz docs/PLGRID.md)}/llmbench}"
: "${LLMBENCH_ENV:=$LLMBENCH_BASE}"
export LLMBENCH_BASE LLMBENCH_ENV
export VENV="$LLMBENCH_ENV/venv"
export HF_HOME="$LLMBENCH_BASE/hf"
export HF_TOKEN_PATH="$HOME/.cache/huggingface/token"   # token HF w $HOME, nie we współdzielonym katalogu grupy
export XDG_CACHE_HOME="$LLMBENCH_ENV/cache"
export VLLM_CACHE_ROOT="$XDG_CACHE_HOME/vllm"
export TRITON_CACHE_DIR="$XDG_CACHE_HOME/triton"
# Cache instalatora potrzebny tylko w trakcie instalacji -> $TMPDIR joba (Slurm go tworzy i sprząta).
export UV_CACHE_DIR="${TMPDIR:-$XDG_CACHE_HOME}/uv"
export PIP_CACHE_DIR="${TMPDIR:-$XDG_CACHE_HOME}/pip"
export UV_LINK_MODE=copy       # cache i venv są na różnych dyskach, twarde linki i tak nie działają
export UV_PYTHON_INSTALL_DIR="$LLMBENCH_ENV/python"
export PATH="$HOME/.local/bin:$PATH"
mkdir -p "$HF_HOME" "$XDG_CACHE_HOME"
