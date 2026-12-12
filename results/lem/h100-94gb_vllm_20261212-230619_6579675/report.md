# Raport wydajności inferencji LLM - NVIDIA H100

## Środowisko

- **GPU:** NVIDIA H100 x4 (używane: #0), 93.6 GB VRAM, compute capability 9.0
- **Sterownik / CUDA:** 595.112.07 / 13.2
- **Backend:** vllm (bf16), data: 2026-12-12T23:06:19
- **Host:** r10-14.lem.kdm.wcss.pl | 64 rdzeni CPU | 1006.1 GB RAM
- **Pakiety:** torch 2.14.0+cu132, transformers 5.25.1, vllm 0.35.0

## Podsumowanie

| Model | TP | Status | Wagi [GB] | Zajęte [GB] | KV [KB/tok] | KV [tok] | Granica kontekstu | Decode tok/s (b=1) | TTFT [s] | TPOT [ms] | Max batch | Max kontekst |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Qwen3-8B | 4 | ok | - | 332.6 | 144.0 | 2220032 | 131072 | 281.9 | 0.008 | 3.5 | 64 | 131040 |
| Qwen3-32B | 4 | ok | - | 332.6 | 256.0 | 1052672 | 131072 | 96.9 | 0.017 | 10.3 | 64 | 131040 |

## Teoria vs pomiar

Teoria: wagi = parametry × bajty; KV-cache = (TP·util·VRAM − wagi) / KV na token (bez aktywacji); sufit decode = TP·przepustowość pamięci / wagi; MBU = decode(b=1) / sufit.

| Model | TP | Wagi teoria [GiB] | KV teoria [tok] | KV vLLM [tok] | Decode b=1 [tok/s] | Sufit [tok/s] | MBU |
|---|---|---|---|---|---|---|---|
| Qwen3-8B | 4 | 15.3 | 2342164 | 2220032 | 281.9 | 818.1 | 34% |
| Qwen3-32B | 4 | 61.0 | 1130013 | 1052672 | 96.9 | 204.5 | 47% |

## Qwen/Qwen3-8B (TP=4)

### Skalowanie batcha

| prompt | wyjście | batch | tok/s | total tok/s | TPOT [ms] | TTFT [s] | peak mem [GB] |
|---|---|---|---|---|---|---|---|
| 128 | 64 | 1 | 277.2 | 831.5 | 3.6 | 0.007 | 334.60 |
| 128 | 64 | 2 | 549.4 | 1648.3 | 3.6 | 0.009 | 334.60 |
| 128 | 64 | 4 | 1081.8 | 3245.5 | 3.6 | 0.009 | 334.60 |
| 128 | 64 | 8 | 1976.2 | 5928.7 | 3.7 | 0.024 | 334.60 |
| 128 | 64 | 16 | 3577.2 | 10731.7 | 3.9 | 0.043 | 334.60 |
| 128 | 64 | 32 | 6499.6 | 19498.9 | 4.2 | 0.050 | 334.60 |
| 128 | 64 | 64 | 10614.5 | 31843.6 | 4.6 | 0.094 | 335.67 |

### Skalowanie kontekstu (batch=1)

| kontekst | TTFT [s] | prefill tok/s | decode tok/s | tok/s (e2e) | peak mem [GB] |
|---|---|---|---|---|---|
| 512 | 0.009 | 55881 | 279.8 | 266.7 | 335.67 |
| 1024 | 0.016 | 64960 | 276.9 | 250.6 | 335.67 |
| 2048 | 0.025 | 82233 | 273.8 | 231.7 | 335.67 |
| 4096 | 0.044 | 93048 | 272.8 | 203.0 | 335.67 |
| 8192 | 0.086 | 95082 | 263.4 | 157.0 | 335.67 |
| 16384 | 0.181 | 90489 | 250.0 | 104.9 | 337.92 |
| 32768 | 0.425 | 77092 | 219.3 | 56.5 | 337.92 |
| 65536 | 1.127 | 58167 | 212.3 | 25.1 | 337.92 |
| 131040 | 3.298 | 39730 | 160.9 | 9.2 | 337.92 |

## Qwen/Qwen3-32B (TP=4)

### Skalowanie batcha

| prompt | wyjście | batch | tok/s | total tok/s | TPOT [ms] | TTFT [s] | peak mem [GB] |
|---|---|---|---|---|---|---|---|
| 128 | 64 | 1 | 95.8 | 287.5 | 10.3 | 0.016 | 334.58 |
| 128 | 64 | 2 | 189.7 | 569.0 | 10.4 | 0.018 | 334.58 |
| 128 | 64 | 4 | 368.9 | 1106.6 | 10.6 | 0.024 | 334.59 |
| 128 | 64 | 8 | 699.9 | 2099.6 | 10.7 | 0.055 | 334.59 |
| 128 | 64 | 16 | 1298.7 | 3896.2 | 11.1 | 0.087 | 334.59 |
| 128 | 64 | 32 | 2313.7 | 6941.1 | 11.6 | 0.152 | 335.17 |
| 128 | 64 | 64 | 3852.1 | 11556.2 | 12.5 | 0.278 | 337.00 |

### Skalowanie kontekstu (batch=1)

| kontekst | TTFT [s] | prefill tok/s | decode tok/s | tok/s (e2e) | peak mem [GB] |
|---|---|---|---|---|---|
| 512 | 0.024 | 21726 | 96.2 | 92.5 | 337.00 |
| 1024 | 0.042 | 24587 | 95.4 | 87.3 | 337.00 |
| 2048 | 0.073 | 27883 | 95.1 | 80.1 | 337.00 |
| 4096 | 0.144 | 28531 | 94.5 | 67.9 | 337.00 |
| 8192 | 0.291 | 28107 | 91.4 | 50.7 | 337.00 |
| 16384 | 0.645 | 25413 | 91.5 | 32.5 | 339.97 |
| 32768 | 1.512 | 21667 | 85.0 | 17.0 | 339.97 |
| 65536 | 3.974 | 16491 | 82.8 | 7.4 | 339.97 |
| 131040 | 11.608 | 11289 | 68.5 | 2.7 | 339.97 |

## Wykresy

![batch_throughput.png](batch_throughput.png)
![context_ttft.png](context_ttft.png)
![context_decode.png](context_decode.png)
![context_mem.png](context_mem.png)
