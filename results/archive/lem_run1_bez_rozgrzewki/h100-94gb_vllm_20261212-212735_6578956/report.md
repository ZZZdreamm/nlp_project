# Raport wydajności inferencji LLM - NVIDIA H100

## Środowisko

- **GPU:** NVIDIA H100 x1 (używane: #0), 93.6 GB VRAM, compute capability 9.0
- **Sterownik / CUDA:** 595.112.07 / 13.2
- **Backend:** vllm (bf16), data: 2026-12-12T21:27:35
- **Host:** r16-7.lem.kdm.wcss.pl | 64 rdzeni CPU | 1006.1 GB RAM
- **Pakiety:** torch 2.14.0+cu132, transformers 5.25.1, vllm 0.35.0

## Podsumowanie

| Model | TP | Status | Wagi [GB] | Zajęte [GB] | KV [KB/tok] | KV [tok] | Granica kontekstu | Decode tok/s (b=1) | TTFT [s] | TPOT [ms] | Max batch | Max kontekst |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Qwen3-0.6B | 1 | ok | - | 83.5 | 112.0 | 752128 | 131072 | 580.9 | 0.007 | 1.7 | 16 | 8192 |

## Teoria vs pomiar

Teoria: wagi = parametry × bajty; KV-cache = (TP·util·VRAM − wagi) / KV na token (bez aktywacji); sufit decode = TP·przepustowość pamięci / wagi; MBU = decode(b=1) / sufit.

| Model | TP | Wagi teoria [GiB] | KV teoria [tok] | KV vLLM [tok] | Decode b=1 [tok/s] | Sufit [tok/s] | MBU |
|---|---|---|---|---|---|---|---|
| Qwen3-0.6B | 1 | 1.4 | 775430 | 752128 | 580.9 | - | - |

## Qwen/Qwen3-0.6B (TP=1)

### Skalowanie batcha

| prompt | wyjście | batch | tok/s | total tok/s | TPOT [ms] | TTFT [s] | peak mem [GB] |
|---|---|---|---|---|---|---|---|
| 128 | 16 | 1 | 499.8 | 4498.1 | 1.7 | 0.006 | 84.01 |
| 128 | 16 | 4 | 1965.7 | 17691.3 | 1.7 | 0.006 | 84.13 |
| 128 | 16 | 16 | 4700.4 | 42303.2 | 2.1 | 0.023 | 84.13 |

### Skalowanie kontekstu (batch=1)

| kontekst | TTFT [s] | prefill tok/s | decode tok/s | tok/s (e2e) | peak mem [GB] |
|---|---|---|---|---|---|
| 512 | 0.005 | 96258 | 538.3 | 436.6 | 84.13 |
| 2048 | 0.009 | 225255 | 517.5 | 353.7 | 84.13 |
| 8192 | 0.031 | 260793 | 447.8 | 170.1 | 84.32 |

## Wykresy

![batch_throughput.png](batch_throughput.png)
![context_ttft.png](context_ttft.png)
![context_decode.png](context_decode.png)
![context_mem.png](context_mem.png)
