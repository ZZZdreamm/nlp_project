# Raport wydajności inferencji LLM - NVIDIA H100

## Środowisko

- **GPU:** NVIDIA H100 x4 (używane: #0), 93.6 GB VRAM, compute capability 9.0
- **Sterownik / CUDA:** 595.112.07 / 13.2
- **Backend:** vllm (bf16), data: 2026-12-12T22:40:14
- **Host:** r16-15.lem.kdm.wcss.pl | 64 rdzeni CPU | 1006.1 GB RAM
- **Pakiety:** torch 2.14.0+cu132, transformers 5.25.1, vllm 0.35.0

## Podsumowanie

| Model | TP | Status | Wagi [GB] | Zajęte [GB] | KV [KB/tok] | KV [tok] | Granica kontekstu | Decode tok/s (b=1) | TTFT [s] | TPOT [ms] | Max batch | Max kontekst |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Qwen3-8B | 4 | ok | - | 332.7 | 144.0 | 2220032 | 131072 | 282.6 | 0.008 | 3.5 | 64 | 131040 |
| Qwen3-32B | 4 | ok | - | 332.8 | 256.0 | 1052672 | 131072 | 96.9 | 0.019 | 10.3 | 64 | 131040 |

## Teoria vs pomiar

Teoria: wagi = parametry × bajty; KV-cache = (TP·util·VRAM − wagi) / KV na token (bez aktywacji); sufit decode = TP·przepustowość pamięci / wagi; MBU = decode(b=1) / sufit.

| Model | TP | Wagi teoria [GiB] | KV teoria [tok] | KV vLLM [tok] | Decode b=1 [tok/s] | Sufit [tok/s] | MBU |
|---|---|---|---|---|---|---|---|
| Qwen3-8B | 4 | 15.3 | 2342164 | 2220032 | 282.6 | 818.1 | 35% |
| Qwen3-32B | 4 | 61.0 | 1130013 | 1052672 | 96.9 | 204.5 | 47% |

## Qwen/Qwen3-8B (TP=4)

### Skalowanie batcha

| prompt | wyjście | batch | tok/s | total tok/s | TPOT [ms] | TTFT [s] | peak mem [GB] |
|---|---|---|---|---|---|---|---|
| 128 | 64 | 1 | 279.4 | 838.1 | 3.5 | 0.008 | 334.74 |
| 128 | 64 | 2 | 533.2 | 1599.7 | 3.6 | 0.015 | 334.74 |
| 128 | 64 | 4 | 1044.4 | 3133.2 | 3.6 | 0.017 | 334.74 |
| 128 | 64 | 8 | 1922.1 | 5766.2 | 3.8 | 0.027 | 334.74 |
| 128 | 64 | 16 | 3598.6 | 10795.8 | 3.9 | 0.037 | 334.74 |
| 128 | 64 | 32 | 6297.3 | 18891.8 | 4.3 | 0.057 | 334.74 |
| 128 | 64 | 64 | 10523.4 | 31570.3 | 4.5 | 0.104 | 335.33 |

### Skalowanie kontekstu (batch=1)

| kontekst | TTFT [s] | prefill tok/s | decode tok/s | tok/s (e2e) | peak mem [GB] |
|---|---|---|---|---|---|
| 512 | 0.011 | 47528 | 287.0 | 269.4 | 335.33 |
| 1024 | 0.017 | 58545 | 282.2 | 251.3 | 335.33 |
| 2048 | 0.027 | 77185 | 277.8 | 231.7 | 335.33 |
| 4096 | 0.046 | 89358 | 275.5 | 202.1 | 335.33 |
| 8192 | 0.087 | 94064 | 264.4 | 156.6 | 335.70 |
| 16384 | 0.200 | 81827 | 299.2 | 105.3 | 337.95 |
| 32768 | 0.422 | 77601 | 233.3 | 57.6 | 337.95 |
| 65536 | 1.120 | 58492 | 206.8 | 25.2 | 337.95 |
| 131040 | 3.280 | 39949 | 158.1 | 9.2 | 337.95 |

## Qwen/Qwen3-32B (TP=4)

### Skalowanie batcha

| prompt | wyjście | batch | tok/s | total tok/s | TPOT [ms] | TTFT [s] | peak mem [GB] |
|---|---|---|---|---|---|---|---|
| 128 | 64 | 1 | 95.9 | 287.8 | 10.3 | 0.018 | 334.76 |
| 128 | 64 | 2 | 185.5 | 556.4 | 10.4 | 0.032 | 334.76 |
| 128 | 64 | 4 | 359.4 | 1078.3 | 10.7 | 0.038 | 334.76 |
| 128 | 64 | 8 | 686.3 | 2059.0 | 10.9 | 0.058 | 334.76 |
| 128 | 64 | 16 | 1293.7 | 3881.0 | 11.0 | 0.095 | 334.76 |
| 128 | 64 | 32 | 2291.0 | 6873.0 | 11.6 | 0.163 | 335.34 |
| 128 | 64 | 64 | 2017.8 | 6053.3 | 27.8 | 0.281 | 337.16 |

### Skalowanie kontekstu (batch=1)

| kontekst | TTFT [s] | prefill tok/s | decode tok/s | tok/s (e2e) | peak mem [GB] |
|---|---|---|---|---|---|
| 512 | 0.218 | 2345 | 41.5 | 33.1 | 337.16 |
| 1024 | 0.506 | 2024 | 31000000000.0 | 69.7 | 337.16 |
| 2048 | 0.075 | 27460 | 94.9 | 79.8 | 337.16 |
| 4096 | 0.144 | 28518 | 94.7 | 68.0 | 337.16 |
| 8192 | 0.289 | 28321 | 92.6 | 51.3 | 337.16 |
| 16384 | 0.632 | 25911 | 87.0 | 32.4 | 340.12 |
| 32768 | 1.505 | 21773 | 85.1 | 17.1 | 340.12 |
| 65536 | 3.920 | 16717 | 77.6 | 7.4 | 340.12 |
| 131040 | 11.511 | 11384 | 67.7 | 2.7 | 340.12 |

## Wykresy

![batch_throughput.png](batch_throughput.png)
![context_ttft.png](context_ttft.png)
![context_decode.png](context_decode.png)
![context_mem.png](context_mem.png)
