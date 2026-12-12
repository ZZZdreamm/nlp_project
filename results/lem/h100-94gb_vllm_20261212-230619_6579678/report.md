# Raport wydajności inferencji LLM - NVIDIA H100

## Środowisko

- **GPU:** NVIDIA H100 x2 (używane: #0), 93.6 GB VRAM, compute capability 9.0
- **Sterownik / CUDA:** 595.112.07 / 13.2
- **Backend:** vllm (bf16), data: 2026-12-12T23:06:19
- **Host:** r12-3.lem.kdm.wcss.pl | 64 rdzeni CPU | 1006.1 GB RAM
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
| 128 | 128 | 1 | 202.0 | 403.9 | 4.9 | 0.009 | 167.47 |
| 128 | 128 | 16 | 2811.2 | 5622.3 | 5.3 | 0.050 | 167.57 |
| 128 | 128 | 32 | 5166.0 | 10332.0 | 5.6 | 0.076 | 168.17 |
| 128 | 128 | 64 | 8677.4 | 17354.8 | 6.3 | 0.147 | 168.73 |
| 1024 | 1024 | 1 | 200.6 | 401.2 | 5.0 | 0.021 | 168.73 |
| 1024 | 1024 | 16 | 2538.4 | 5076.8 | 6.0 | 0.275 | 170.10 |
| 1024 | 1024 | 32 | 4312.5 | 8625.0 | 6.9 | 0.544 | 170.97 |
| 1024 | 1024 | 64 | 6554.6 | 13109.2 | 8.7 | 1.082 | 170.97 |
| 2048 | 2048 | 1 | 201.5 | 402.9 | 4.9 | 0.038 | 170.97 |
| 2048 | 2048 | 16 | 2338.4 | 4676.8 | 6.6 | 0.554 | 170.97 |
| 2048 | 2048 | 32 | 3703.7 | 7407.4 | 8.1 | 1.096 | 170.97 |
| 2048 | 2048 | 64 | 5151.1 | 10302.1 | 11.4 | 2.182 | 170.97 |

## Wykresy

![batch_throughput.png](batch_throughput.png)
