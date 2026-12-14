# Analiza wydajności inferencji LLM vs. zasoby GPU

Benchmark mierzący: **TTFT** (prefill), **TPOT / tok/s** (decode), **skalowanie przepustowości z batchem**,
**maksymalny użyteczny kontekst** (do OOM) i zużycie pamięci - dla różnych GPU i silników (HF Transformers, vLLM).
Narzędzie samo wykrywa GPU, dobiera modele do VRAM-u i zapisuje raport.

## Szybki start
```bash
./scripts_setup.sh            # venv (uv) + vLLM; ./scripts_setup.sh hf - tylko HF Transformers
source .venv/bin/activate
python -m llmbench info                       # wykryte GPU / środowisko
python -m llmbench run --backend fake --quick # test bez GPU (symulator)
python -m llmbench run                        # pełny benchmark na wykrytym GPU (vLLM, TP = liczba GPU)
python -m llmbench run --tp 1 2               # tensor parallelism 1 i 2 (przycinane do liczby GPU)
python -m llmbench run --models Qwen/Qwen3-8B --quick
python -m llmbench run --config configs/anchor_qwen25.yaml   # przebieg kontrolny vs literatura
python -m llmbench compare results/*_vllm_*   # porównanie wielu GPU -> results/comparison/comparison.md
pytest                                        # testy logiki
```
Wynik: `results/<gpu-slug>_<backend>_<czas>/{results.json,report.md,config.yaml,*.png,run_*.log}`.
Wybór GPU na maszynie wielokartowej: `--device N` (lub `CUDA_VISIBLE_DEVICES`).

Pełny opis projektu: [docs/DOKUMENTACJA.md](docs/DOKUMENTACJA.md). Rozwiązanie i wyniki pomiarów: [docs/DOKUMENTACJA_WYNIKOW.md](docs/DOKUMENTACJA_WYNIKOW.md).

## Jak to działa
- `llmbench/gpu.py` - detekcja (NVML → nvidia-smi → torch): nazwa, VRAM, compute capability, sterownik, bf16.
- `llmbench/backends.py` - wspólny interfejs `Backend` (HF, vLLM, fake). Dodanie np. llama.cpp = 1 klasa.
- `llmbench/bench.py` - scenariusze: latency (b=1), batch scaling, context scaling; OOM jest łapany i raportowany
  jako granica (max batch / max kontekst). Prompty to losowe tokeny o dokładnej długości, generacja greedy bez EOS.
- Prefill mierzony osobno (generacja 1 tokenu), `TPOT = (T_całość − TTFT)/(n−1)`.
- Modele (Qwen3 0.6B-32B) dobierane automatycznie: wagi [GiB] ≤ 80% VRAM × TP (`max_weights_fraction`).
  Nadpisanie: `--models`. TP > 1 tylko dla modeli ≥ `tensor_parallel.min_params_b`.
- Każda para (model, TP) działa w osobnym procesie (`llmbench worker`); awaria jednego przebiegu nie przerywa reszty.
- Maksymalny kontekst w vLLM: model ładowany z YaRN ×4 i `max_model_len=-1`, vLLM sam dobiera największy kontekst
  mieszczący się w KV-cache; zapisywana jest ta granica i pojemność KV w tokenach, potem przebieg długości do granicy.
- Pamięć: HF → `torch.cuda.max_memory_allocated`; vLLM prealokuje (`gpu_memory_utilization`), więc
  mierzona jest pamięć kart przebiegu (NVML).
- Wszystkie parametry pomiaru są w `configs/default.yaml`; `--config X` nakłada X na domyślny config
  (configi kontrolne `configs/anchor_*.yaml` odtwarzają protokoły z literatury).
- Raport zawiera też teoretyczny rozmiar KV-cache na token (`2·L·kv_heads·head_dim·bajty`).

## Dostępne zasoby (z maila prowadzącego)
| Zasób | Jak |
|---|---|
| PLGrid **Athena** (A100) i **Lem** (H100) | instrukcja i smoke test: [docs/PLGRID.md](docs/PLGRID.md) |
| Klaster Instytutu Informatyki **obelix** | promotor wnioskuje o dostęp |
| Sprzęt z kartą **24 GB** | kontakt: Mateusz Ostaszewski (dyplomant prowadzącego), ustalić termin |
| Sprzęt z kartą **8 GB** | mail od 18.12 → dostęp |

Na każdej maszynie: `git clone`, `./scripts_setup.sh`, `python -m llmbench run`, potem zebrać katalogi
`results/*` w jedno miejsce i `python -m llmbench compare results/*`.
Uwaga: na 8 GB automatycznie zostaną modele ≤1.5B; modele gated (Llama) wymagają `huggingface-cli login`.

## Pomysły na rozszerzenie analizy
vLLM vs HF (continuous batching, PagedAttention), kwantyzacja (AWQ/GPTQ/FP8), KV-cache FP8,
multi-GPU (tensor parallel) na Athenie/Lem, wpływ limitu mocy GPU.
