# Raport wydajności inferencji LLM - NVIDIA H100

## Środowisko

- **GPU:** NVIDIA H100 x1 (używane: #0), 93.6 GB VRAM, compute capability 9.0
- **Sterownik / CUDA:** 595.112.07 / 13.2
- **Backend:** vllm (bf16), data: 2026-12-12T23:06:19
- **Host:** r18-4.lem.kdm.wcss.pl | 64 rdzeni CPU | 1006.1 GB RAM
- **Pakiety:** torch 2.14.0+cu132, transformers 5.25.1, vllm 0.35.0

## Podsumowanie

| Model | TP | Status | Wagi [GB] | Zajęte [GB] | KV [KB/tok] | KV [tok] | Granica kontekstu | Decode tok/s (b=1) | TTFT [s] | TPOT [ms] | Max batch | Max kontekst |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Meta-Llama-3-8B | 1 | ok | - | 82.5 | 128.0 | 536576 | 8192 | - | - | - | 64 | 0 |

## Teoria vs pomiar

Teoria: wagi = parametry × bajty; KV-cache = (TP·util·VRAM − wagi) / KV na token (bez aktywacji); sufit decode = TP·przepustowość pamięci / wagi; MBU = decode(b=1) / sufit.

| Model | TP | Wagi teoria [GiB] | KV teoria [tok] | KV vLLM [tok] | Decode b=1 [tok/s] | Sufit [tok/s] | MBU |
|---|---|---|---|---|---|---|---|
| Meta-Llama-3-8B | 1 | 15.0 | 567447 | 536576 | - | 208.6 | - |

## meta-llama/Meta-Llama-3-8B (TP=1)

### Skalowanie batcha

| prompt | wyjście | batch | tok/s | total tok/s | TPOT [ms] | TTFT [s] | peak mem [GB] |
|---|---|---|---|---|---|---|---|
| 128 | 128 | 1 | 123.9 | 247.8 | 8.0 | 0.011 | 83.06 |
| 128 | 128 | 16 | 1813.0 | 3626.0 | 8.5 | 0.054 | 83.46 |
| 128 | 128 | 32 | 3356.4 | 6712.8 | 8.9 | 0.096 | 83.57 |
| 128 | 128 | 64 | 5733.6 | 11467.2 | 9.8 | 0.186 | 84.99 |
| 1024 | 1024 | 1 | 122.7 | 245.4 | 8.1 | 0.025 | 84.99 |
| 1024 | 1024 | 16 | 1584.5 | 3169.1 | 9.8 | 0.366 | 85.81 |
| 1024 | 1024 | 32 | 2661.5 | 5323.0 | 11.3 | 0.736 | 86.68 |
| 1024 | 1024 | 64 | 4015.3 | 8030.6 | 14.5 | 1.463 | 86.68 |
| 2048 | 2048 | 1 | 122.8 | 245.6 | 8.1 | 0.048 | 86.68 |
| 2048 | 2048 | 16 | 1408.3 | 2816.6 | 11.0 | 0.752 | 86.68 |
| 2048 | 2048 | 32 | 2177.8 | 4355.6 | 14.0 | 1.498 | 86.68 |
| 2048 | 2048 | 64 | 2985.1 | 5970.2 | 20.0 | 2.987 | 86.68 |

## Wykresy

![batch_throughput.png](batch_throughput.png)
