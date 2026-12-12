# Raport wydajności inferencji LLM - NVIDIA H100

## Środowisko

- **GPU:** NVIDIA H100 x2 (używane: #0), 93.6 GB VRAM, compute capability 9.0
- **Sterownik / CUDA:** 595.112.07 / 13.2
- **Backend:** vllm (bf16), data: 2026-12-12T22:21:06
- **Host:** r10-10.lem.kdm.wcss.pl | 64 rdzeni CPU | 1006.1 GB RAM
- **Pakiety:** torch 2.14.0+cu132, transformers 5.25.1, vllm 0.35.0

## Podsumowanie

| Model | TP | Status | Wagi [GB] | Zajęte [GB] | KV [KB/tok] | KV [tok] | Granica kontekstu | Decode tok/s (b=1) | TTFT [s] | TPOT [ms] | Max batch | Max kontekst |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Qwen3-0.6B | 2 | ok | - | 166.0 | 112.0 | 1491968 | 131072 | 665.9 | 0.006 | 1.5 | 16 | 8192 |

## Teoria vs pomiar

Teoria: wagi = parametry × bajty; KV-cache = (TP·util·VRAM − wagi) / KV na token (bez aktywacji); sufit decode = TP·przepustowość pamięci / wagi; MBU = decode(b=1) / sufit.

| Model | TP | Wagi teoria [GiB] | KV teoria [tok] | KV vLLM [tok] | Decode b=1 [tok/s] | Sufit [tok/s] | MBU |
|---|---|---|---|---|---|---|---|
| Qwen3-0.6B | 2 | 1.4 | 1563974 | 1491968 | 665.9 | 4454.8 | 15% |

## Qwen/Qwen3-0.6B (TP=2)

### Skalowanie batcha

| prompt | wyjście | batch | tok/s | total tok/s | TPOT [ms] | TTFT [s] | peak mem [GB] |
|---|---|---|---|---|---|---|---|
| 128 | 16 | 1 | 558.8 | 5029.1 | 1.5 | 0.006 | 167.04 |
| 128 | 16 | 4 | 2133.8 | 19203.9 | 1.6 | 0.006 | 167.04 |
| 128 | 16 | 16 | 4364.6 | 39281.1 | 2.0 | 0.028 | 167.04 |

### Skalowanie kontekstu (batch=1)

| kontekst | TTFT [s] | prefill tok/s | decode tok/s | tok/s (e2e) | peak mem [GB] |
|---|---|---|---|---|---|
| 512 | 0.005 | 97369 | 604.3 | 475.0 | 167.04 |
| 2048 | 0.011 | 179906 | 576.2 | 340.0 | 167.04 |
| 8192 | 0.031 | 264310 | 544.3 | 182.4 | 167.17 |

## Wykresy

![batch_throughput.png](batch_throughput.png)
![context_ttft.png](context_ttft.png)
![context_decode.png](context_decode.png)
![context_mem.png](context_mem.png)
