# Raport wydajności inferencji LLM - NVIDIA H100

## Środowisko

- **GPU:** NVIDIA H100 x2 (używane: #0), 93.6 GB VRAM, compute capability 9.0
- **Sterownik / CUDA:** 595.112.07 / 13.2
- **Backend:** vllm (bf16), data: 2026-12-12T22:44:10
- **Host:** r10-9.lem.kdm.wcss.pl | 64 rdzeni CPU | 1006.1 GB RAM
- **Pakiety:** torch 2.14.0+cu132, transformers 5.25.1, vllm 0.35.0

## Podsumowanie

| Model | TP | Status | Wagi [GB] | Zajęte [GB] | KV [KB/tok] | KV [tok] | Granica kontekstu | Decode tok/s (b=1) | TTFT [s] | TPOT [ms] | Max batch | Max kontekst |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Meta-Llama-3-8B | 2 | ok | - | 166.5 | 128.0 | 1190912 | 8192 | - | - | - | 64 | 0 |

## Teoria vs pomiar

Teoria: wagi = parametry × bajty; KV-cache = (TP·util·VRAM − wagi) / KV na token (bez aktywacji); sufit decode = TP·przepustowość pamięci / wagi; MBU = decode(b=1) / sufit.

| Model | TP | Wagi teoria [GiB] | KV teoria [tok] | KV vLLM [tok] | Decode b=1 [tok/s] | Sufit [tok/s] | MBU |
|---|---|---|---|---|---|---|---|
| Meta-Llama-3-8B | 2 | 15.0 | 1257423 | 1190912 | - | 417.2 | - |

## meta-llama/Meta-Llama-3-8B (TP=2)

### Skalowanie batcha

| prompt | wyjście | batch | tok/s | total tok/s | TPOT [ms] | TTFT [s] | peak mem [GB] |
|---|---|---|---|---|---|---|---|
| 128 | 128 | 1 | 201.4 | 402.7 | 4.9 | 0.009 | 167.47 |
| 128 | 128 | 16 | 2799.1 | 5598.2 | 5.4 | 0.051 | 167.83 |
| 128 | 128 | 32 | 5149.4 | 10298.9 | 5.7 | 0.076 | 168.04 |
| 128 | 128 | 64 | 8704.0 | 17407.9 | 6.3 | 0.147 | 168.60 |
| 1024 | 1024 | 1 | 200.2 | 400.5 | 5.0 | 0.020 | 168.60 |
| 1024 | 1024 | 16 | 2534.4 | 5068.9 | 6.1 | 0.273 | 169.97 |
| 1024 | 1024 | 32 | 4309.2 | 8618.4 | 6.9 | 0.539 | 170.85 |
| 1024 | 1024 | 64 | 6547.2 | 13094.4 | 8.7 | 1.074 | 170.85 |
| 2048 | 2048 | 1 | 197.9 | 395.8 | 5.0 | 0.037 | 170.85 |
| 2048 | 2048 | 16 | 2275.0 | 4550.1 | 6.8 | 0.546 | 170.85 |
| 2048 | 2048 | 32 | 3626.9 | 7253.8 | 8.3 | 1.089 | 170.85 |
| 2048 | 2048 | 64 | 5082.6 | 10165.2 | 11.5 | 2.176 | 170.85 |

## Wykresy

![batch_throughput.png](batch_throughput.png)
