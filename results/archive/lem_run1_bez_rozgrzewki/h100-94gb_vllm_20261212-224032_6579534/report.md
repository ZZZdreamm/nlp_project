# Raport wydajności inferencji LLM - NVIDIA H100

## Środowisko

- **GPU:** NVIDIA H100 x1 (używane: #0), 93.6 GB VRAM, compute capability 9.0
- **Sterownik / CUDA:** 595.112.07 / 13.2
- **Backend:** vllm (bf16), data: 2026-12-12T22:40:32
- **Host:** r16-12.lem.kdm.wcss.pl | 64 rdzeni CPU | 1006.1 GB RAM
- **Pakiety:** torch 2.14.0+cu132, transformers 5.25.1, vllm 0.35.0

## Podsumowanie

| Model | TP | Status | Wagi [GB] | Zajęte [GB] | KV [KB/tok] | KV [tok] | Granica kontekstu | Decode tok/s (b=1) | TTFT [s] | TPOT [ms] | Max batch | Max kontekst |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Qwen2.5-7B-Instruct | 1 | ok | - | 82.2 | 56.0 | 1232896 | 32768 | - | - | - | 0 | 30720 |

## Teoria vs pomiar

Teoria: wagi = parametry × bajty; KV-cache = (TP·util·VRAM − wagi) / KV na token (bez aktywacji); sufit decode = TP·przepustowość pamięci / wagi; MBU = decode(b=1) / sufit.

| Model | TP | Wagi teoria [GiB] | KV teoria [tok] | KV vLLM [tok] | Decode b=1 [tok/s] | Sufit [tok/s] | MBU |
|---|---|---|---|---|---|---|---|
| Qwen2.5-7B-Instruct | 1 | 14.2 | 1311323 | 1232896 | - | 219.8 | - |

## Qwen/Qwen2.5-7B-Instruct (TP=1)


### Skalowanie kontekstu (batch=1)

| kontekst | TTFT [s] | prefill tok/s | decode tok/s | tok/s (e2e) | peak mem [GB] |
|---|---|---|---|---|---|
| 1 | 0.011 | 93 | 131.1 | 131.1 | 82.73 |
| 6144 | 0.140 | 43869 | 130.0 | 128.9 | 83.55 |
| 14336 | 0.356 | 40317 | 126.7 | 124.0 | 85.07 |
| 30720 | 0.935 | 32869 | 120.4 | 114.2 | 86.23 |

## Wykresy

![context_ttft.png](context_ttft.png)
![context_decode.png](context_decode.png)
![context_mem.png](context_mem.png)
