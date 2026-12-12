# Raport wydajności inferencji LLM - NVIDIA H100

## Środowisko

- **GPU:** NVIDIA H100 x4 (używane: #0), 93.6 GB VRAM, compute capability 9.0
- **Sterownik / CUDA:** 595.112.07 / 13.2
- **Backend:** vllm (bf16), data: 2026-12-12T23:06:19
- **Host:** r18-7.lem.kdm.wcss.pl | 64 rdzeni CPU | 1006.1 GB RAM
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
| 128 | 128 | 1 | 305.9 | 611.8 | 3.2 | 0.008 | 336.00 |
| 128 | 128 | 16 | 4150.7 | 8301.3 | 3.6 | 0.039 | 336.00 |
| 128 | 128 | 32 | 7691.8 | 15383.5 | 3.8 | 0.048 | 336.03 |
| 128 | 128 | 64 | 13176.5 | 26353.0 | 4.3 | 0.082 | 337.60 |
| 1024 | 1024 | 1 | 305.3 | 610.5 | 3.3 | 0.018 | 337.60 |
| 1024 | 1024 | 16 | 3923.5 | 7846.9 | 3.9 | 0.152 | 339.71 |
| 1024 | 1024 | 32 | 6700.5 | 13400.9 | 4.5 | 0.295 | 341.58 |
| 1024 | 1024 | 64 | 10455.0 | 20910.0 | 5.6 | 0.580 | 341.58 |
| 2048 | 2048 | 1 | 301.8 | 603.5 | 3.3 | 0.023 | 341.58 |
| 2048 | 2048 | 16 | 3580.6 | 7161.2 | 4.3 | 0.296 | 341.58 |
| 2048 | 2048 | 32 | 5829.6 | 11659.3 | 5.2 | 0.585 | 341.58 |
| 2048 | 2048 | 64 | 8511.1 | 17022.3 | 7.0 | 1.164 | 341.58 |

## Wykresy

![batch_throughput.png](batch_throughput.png)
