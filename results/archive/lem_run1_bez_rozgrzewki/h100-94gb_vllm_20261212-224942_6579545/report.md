# Raport wydajności inferencji LLM - NVIDIA H100

## Środowisko

- **GPU:** NVIDIA H100 x4 (używane: #0), 93.6 GB VRAM, compute capability 9.0
- **Sterownik / CUDA:** 595.112.07 / 13.2
- **Backend:** vllm (bf16), data: 2026-12-12T22:49:42
- **Host:** r10-14.lem.kdm.wcss.pl | 64 rdzeni CPU | 1006.1 GB RAM
- **Pakiety:** torch 2.14.0+cu132, transformers 5.25.1, vllm 0.35.0

## Podsumowanie

| Model | TP | Status | Wagi [GB] | Zajęte [GB] | KV [KB/tok] | KV [tok] | Granica kontekstu | Decode tok/s (b=1) | TTFT [s] | TPOT [ms] | Max batch | Max kontekst |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Meta-Llama-3-8B | 4 | ok | - | 334.0 | 128.0 | 2519040 | 8192 | - | - | - | 64 | 0 |

## Teoria vs pomiar

Teoria: wagi = parametry × bajty; KV-cache = (TP·util·VRAM − wagi) / KV na token (bez aktywacji); sufit decode = TP·przepustowość pamięci / wagi; MBU = decode(b=1) / sufit.

| Model | TP | Wagi teoria [GiB] | KV teoria [tok] | KV vLLM [tok] | Decode b=1 [tok/s] | Sufit [tok/s] | MBU |
|---|---|---|---|---|---|---|---|
| Meta-Llama-3-8B | 4 | 15.0 | 2637375 | 2519040 | - | 834.4 | - |

## meta-llama/Meta-Llama-3-8B (TP=4)

### Skalowanie batcha

| prompt | wyjście | batch | tok/s | total tok/s | TPOT [ms] | TTFT [s] | peak mem [GB] |
|---|---|---|---|---|---|---|---|
| 128 | 128 | 1 | 305.6 | 611.2 | 3.2 | 0.007 | 336.00 |
| 128 | 128 | 16 | 4149.4 | 8298.9 | 3.6 | 0.037 | 336.00 |
| 128 | 128 | 32 | 7705.0 | 15409.9 | 3.8 | 0.052 | 336.03 |
| 128 | 128 | 64 | 13304.0 | 26608.1 | 4.2 | 0.087 | 337.16 |
| 1024 | 1024 | 1 | 304.4 | 608.9 | 3.3 | 0.017 | 337.16 |
| 1024 | 1024 | 16 | 3934.9 | 7869.8 | 3.9 | 0.155 | 339.57 |
| 1024 | 1024 | 32 | 6701.0 | 13402.0 | 4.5 | 0.297 | 340.94 |
| 1024 | 1024 | 64 | 10405.8 | 20811.6 | 5.6 | 0.591 | 340.94 |
| 2048 | 2048 | 1 | 301.7 | 603.3 | 3.3 | 0.024 | 340.94 |
| 2048 | 2048 | 16 | 3583.4 | 7166.8 | 4.3 | 0.300 | 340.94 |
| 2048 | 2048 | 32 | 5812.7 | 11625.3 | 5.2 | 0.591 | 340.94 |
| 2048 | 2048 | 64 | 8483.6 | 16967.2 | 7.0 | 1.173 | 340.94 |

## Wykresy

![batch_throughput.png](batch_throughput.png)
