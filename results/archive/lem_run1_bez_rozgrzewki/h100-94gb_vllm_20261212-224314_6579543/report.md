# Raport wydajności inferencji LLM - NVIDIA H100

## Środowisko

- **GPU:** NVIDIA H100 x1 (używane: #0), 93.6 GB VRAM, compute capability 9.0
- **Sterownik / CUDA:** 595.112.07 / 13.2
- **Backend:** vllm (bf16), data: 2026-12-12T22:43:14
- **Host:** r10-9.lem.kdm.wcss.pl | 64 rdzeni CPU | 1006.1 GB RAM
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
| 128 | 128 | 1 | 126.1 | 252.2 | 7.9 | 0.012 | 83.06 |
| 128 | 128 | 16 | 1847.3 | 3694.6 | 8.3 | 0.052 | 83.46 |
| 128 | 128 | 32 | 3404.6 | 6809.1 | 8.7 | 0.098 | 83.57 |
| 128 | 128 | 64 | 5818.0 | 11636.0 | 9.6 | 0.189 | 84.22 |
| 1024 | 1024 | 1 | 125.0 | 250.0 | 8.0 | 0.025 | 84.22 |
| 1024 | 1024 | 16 | 1613.2 | 3226.4 | 9.6 | 0.365 | 85.86 |
| 1024 | 1024 | 32 | 2697.1 | 5394.2 | 11.2 | 0.726 | 86.74 |
| 1024 | 1024 | 64 | 4049.9 | 8099.8 | 14.4 | 1.480 | 86.74 |
| 2048 | 2048 | 1 | 123.6 | 247.1 | 8.1 | 0.048 | 86.74 |
| 2048 | 2048 | 16 | 1407.1 | 2814.3 | 11.0 | 0.742 | 86.74 |
| 2048 | 2048 | 32 | 2178.8 | 4357.7 | 14.0 | 1.510 | 86.74 |
| 2048 | 2048 | 64 | 2980.4 | 5960.8 | 20.0 | 3.015 | 86.74 |

## Wykresy

![batch_throughput.png](batch_throughput.png)
