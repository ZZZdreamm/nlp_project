# Porównanie GPU

GPU: NVIDIA H100 (vllm), NVIDIA H100 (vllm), NVIDIA H100 (vllm), NVIDIA H100 (vllm), NVIDIA H100 (vllm), NVIDIA H100 (vllm), NVIDIA H100 (vllm)

## Qwen3-0.6B (TP=1)

| GPU | backend | VRAM [GB] | decode tok/s (b=1) | TTFT [s] | max tok/s (batch) | KV [tok] | max kontekst |
|---|---|---|---|---|---|---|---|
| NVIDIA H100 | vllm | 94 | 592.0 | 0.006 | 20179.8 | 741888 | 131040 |

![Qwen3-0.6B (TP=1)](cmp_Qwen3-0.6B_tp1.png)

## Qwen3-1.7B (TP=1)

| GPU | backend | VRAM [GB] | decode tok/s (b=1) | TTFT [s] | max tok/s (batch) | KV [tok] | max kontekst |
|---|---|---|---|---|---|---|---|
| NVIDIA H100 | vllm | 94 | 367.3 | 0.006 | 13972.4 | 721408 | 131040 |

![Qwen3-1.7B (TP=1)](cmp_Qwen3-1.7B_tp1.png)

## Qwen3-4B (TP=1)

| GPU | backend | VRAM [GB] | decode tok/s (b=1) | TTFT [s] | max tok/s (batch) | KV [tok] | max kontekst |
|---|---|---|---|---|---|---|---|
| NVIDIA H100 | vllm | 94 | 192.3 | 0.008 | 7726.7 | 527872 | 131040 |

![Qwen3-4B (TP=1)](cmp_Qwen3-4B_tp1.png)

## Qwen3-8B (TP=1)

| GPU | backend | VRAM [GB] | decode tok/s (b=1) | TTFT [s] | max tok/s (batch) | KV [tok] | max kontekst |
|---|---|---|---|---|---|---|---|
| NVIDIA H100 | vllm | 94 | 118.7 | 0.012 | 5000.7 | 471552 | 131040 |

![Qwen3-8B (TP=1)](cmp_Qwen3-8B_tp1.png)

## Qwen3-14B (TP=1)

| GPU | backend | VRAM [GB] | decode tok/s (b=1) | TTFT [s] | max tok/s (batch) | KV [tok] | max kontekst |
|---|---|---|---|---|---|---|---|
| NVIDIA H100 | vllm | 94 | 69.9 | 0.018 | 2986.6 | 338944 | 131040 |

![Qwen3-14B (TP=1)](cmp_Qwen3-14B_tp1.png)

## Qwen3-32B (TP=1)

| GPU | backend | VRAM [GB] | decode tok/s (b=1) | TTFT [s] | max tok/s (batch) | KV [tok] | max kontekst |
|---|---|---|---|---|---|---|---|
| NVIDIA H100 | vllm | 94 | 32.1 | 0.038 | 1349.5 | 67072 | 66976 |

![Qwen3-32B (TP=1)](cmp_Qwen3-32B_tp1.png)

## Qwen3-4B (TP=2)

| GPU | backend | VRAM [GB] | decode tok/s (b=1) | TTFT [s] | max tok/s (batch) | KV [tok] | max kontekst |
|---|---|---|---|---|---|---|---|
| NVIDIA H100 | vllm | 94 | 284.9 | 0.007 | 10442.7 | 1103872 | 131040 |

![Qwen3-4B (TP=2)](cmp_Qwen3-4B_tp2.png)

## Qwen3-8B (TP=2)

| GPU | backend | VRAM [GB] | decode tok/s (b=1) | TTFT [s] | max tok/s (batch) | KV [tok] | max kontekst |
|---|---|---|---|---|---|---|---|
| NVIDIA H100 | vllm | 94 | 191.0 | 0.009 | 7276.5 | 1047552 | 131040 |

![Qwen3-8B (TP=2)](cmp_Qwen3-8B_tp2.png)

## Qwen3-14B (TP=2)

| GPU | backend | VRAM [GB] | decode tok/s (b=1) | TTFT [s] | max tok/s (batch) | KV [tok] | max kontekst |
|---|---|---|---|---|---|---|---|
| NVIDIA H100 | vllm | 94 | 119.3 | 0.013 | 4682.4 | 859136 | 131040 |

![Qwen3-14B (TP=2)](cmp_Qwen3-14B_tp2.png)

## Qwen3-32B (TP=2)

| GPU | backend | VRAM [GB] | decode tok/s (b=1) | TTFT [s] | max tok/s (batch) | KV [tok] | max kontekst |
|---|---|---|---|---|---|---|---|
| NVIDIA H100 | vllm | 94 | 58.2 | 0.024 | 2262.4 | 397312 | 131040 |

![Qwen3-32B (TP=2)](cmp_Qwen3-32B_tp2.png)

## Qwen3-8B (TP=4)

| GPU | backend | VRAM [GB] | decode tok/s (b=1) | TTFT [s] | max tok/s (batch) | KV [tok] | max kontekst |
|---|---|---|---|---|---|---|---|
| NVIDIA H100 | vllm | 94 | 281.9 | 0.008 | 10614.5 | 2220032 | 131040 |

![Qwen3-8B (TP=4)](cmp_Qwen3-8B_tp4.png)

## Qwen3-32B (TP=4)

| GPU | backend | VRAM [GB] | decode tok/s (b=1) | TTFT [s] | max tok/s (batch) | KV [tok] | max kontekst |
|---|---|---|---|---|---|---|---|
| NVIDIA H100 | vllm | 94 | 96.9 | 0.017 | 3852.1 | 1052672 | 131040 |

![Qwen3-32B (TP=4)](cmp_Qwen3-32B_tp4.png)

## Qwen2.5-7B-Instruct (TP=1)

| GPU | backend | VRAM [GB] | decode tok/s (b=1) | TTFT [s] | max tok/s (batch) | KV [tok] | max kontekst |
|---|---|---|---|---|---|---|---|
| NVIDIA H100 | vllm | 94 | - | - | - | 1232896 | 30720 |

## Meta-Llama-3-8B (TP=1)

| GPU | backend | VRAM [GB] | decode tok/s (b=1) | TTFT [s] | max tok/s (batch) | KV [tok] | max kontekst |
|---|---|---|---|---|---|---|---|
| NVIDIA H100 | vllm | 94 | - | - | 5733.6 | 536576 | 0 |

![Meta-Llama-3-8B (TP=1)](cmp_Meta-Llama-3-8B_tp1.png)

## Meta-Llama-3-8B (TP=2)

| GPU | backend | VRAM [GB] | decode tok/s (b=1) | TTFT [s] | max tok/s (batch) | KV [tok] | max kontekst |
|---|---|---|---|---|---|---|---|
| NVIDIA H100 | vllm | 94 | - | - | 8677.4 | 1190912 | 0 |

![Meta-Llama-3-8B (TP=2)](cmp_Meta-Llama-3-8B_tp2.png)

## Meta-Llama-3-8B (TP=4)

| GPU | backend | VRAM [GB] | decode tok/s (b=1) | TTFT [s] | max tok/s (batch) | KV [tok] | max kontekst |
|---|---|---|---|---|---|---|---|
| NVIDIA H100 | vllm | 94 | - | - | 13176.5 | 2519040 | 0 |

![Meta-Llama-3-8B (TP=4)](cmp_Meta-Llama-3-8B_tp4.png)

## Literatura vs pomiar

| Źródło | Model | Scenariusz | TP | prompt/wyjście | batch | GPU (lit.) | lit. | GPU (nasze) | nasze | nasze/lit. | nasze/lit. po skalowaniu |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Qwen2.5 Speed Benchmark [13] | Qwen2.5-7B-Instruct | context | 1 | 1/2048 | 1 | NVIDIA A100-SXM4-80GB | 84.28 | NVIDIA H100 | 130.8 | 1.55 | 0.94 |
| Qwen2.5 Speed Benchmark [13] | Qwen2.5-7B-Instruct | context | 1 | 6144/2048 | 1 | NVIDIA A100-SXM4-80GB | 80.7 | NVIDIA H100 | 127.0 | 1.57 | 0.96 |
| Qwen2.5 Speed Benchmark [13] | Qwen2.5-7B-Instruct | context | 1 | 14336/2048 | 1 | NVIDIA A100-SXM4-80GB | 77.69 | NVIDIA H100 | 121.9 | 1.57 | 0.96 |
| Qwen2.5 Speed Benchmark [13] | Qwen2.5-7B-Instruct | context | 1 | 30720/2048 | 1 | NVIDIA A100-SXM4-80GB | 70.33 | NVIDIA H100 | 113.1 | 1.61 | 0.98 |
| LLM-Inference-Bench [12] | Meta-Llama-3-8B | batch | 1 | 128/128 | 1 | NVIDIA A100-SXM4-40GB | 140.2 | NVIDIA H100 | 247.8 | 1.77 | 0.82 |
| LLM-Inference-Bench [12] | Meta-Llama-3-8B | batch | 1 | 128/128 | 16 | NVIDIA A100-SXM4-40GB | 1869.0 | NVIDIA H100 | 3626.0 | 1.94 | - |
| LLM-Inference-Bench [12] | Meta-Llama-3-8B | batch | 1 | 128/128 | 32 | NVIDIA A100-SXM4-40GB | 3136.7 | NVIDIA H100 | 6712.8 | 2.14 | - |
| LLM-Inference-Bench [12] | Meta-Llama-3-8B | batch | 1 | 128/128 | 64 | NVIDIA A100-SXM4-40GB | 4981.9 | NVIDIA H100 | 11467.2 | 2.30 | - |
| LLM-Inference-Bench [12] | Meta-Llama-3-8B | batch | 1 | 1024/1024 | 1 | NVIDIA A100-SXM4-40GB | 137.1 | NVIDIA H100 | 245.4 | 1.79 | 0.83 |
| LLM-Inference-Bench [12] | Meta-Llama-3-8B | batch | 1 | 1024/1024 | 16 | NVIDIA A100-SXM4-40GB | 1645.4 | NVIDIA H100 | 3169.1 | 1.93 | - |
| LLM-Inference-Bench [12] | Meta-Llama-3-8B | batch | 1 | 1024/1024 | 32 | NVIDIA A100-SXM4-40GB | 2486.6 | NVIDIA H100 | 5323.0 | 2.14 | - |
| LLM-Inference-Bench [12] | Meta-Llama-3-8B | batch | 1 | 1024/1024 | 64 | NVIDIA A100-SXM4-40GB | 3624.6 | NVIDIA H100 | 8030.6 | 2.22 | - |
| LLM-Inference-Bench [12] | Meta-Llama-3-8B | batch | 1 | 2048/2048 | 1 | NVIDIA A100-SXM4-40GB | 136.2 | NVIDIA H100 | 245.6 | 1.80 | 0.84 |
| LLM-Inference-Bench [12] | Meta-Llama-3-8B | batch | 1 | 2048/2048 | 16 | NVIDIA A100-SXM4-40GB | 1422.5 | NVIDIA H100 | 2816.6 | 1.98 | - |
| LLM-Inference-Bench [12] | Meta-Llama-3-8B | batch | 1 | 2048/2048 | 32 | NVIDIA A100-SXM4-40GB | 1980.0 | NVIDIA H100 | 4355.6 | 2.20 | - |
| LLM-Inference-Bench [12] | Meta-Llama-3-8B | batch | 1 | 2048/2048 | 64 | NVIDIA A100-SXM4-40GB | 2084.8 | NVIDIA H100 | 5970.2 | 2.86 | - |
| LLM-Inference-Bench [12] | Meta-Llama-3-8B | batch | 2 | 128/128 | 1 | NVIDIA A100-SXM4-40GB | 203.7 | NVIDIA H100 | 403.9 | 1.98 | 0.92 |
| LLM-Inference-Bench [12] | Meta-Llama-3-8B | batch | 2 | 128/128 | 16 | NVIDIA A100-SXM4-40GB | 2667.8 | NVIDIA H100 | 5622.3 | 2.11 | - |
| LLM-Inference-Bench [12] | Meta-Llama-3-8B | batch | 2 | 128/128 | 32 | NVIDIA A100-SXM4-40GB | 4605.4 | NVIDIA H100 | 10332.0 | 2.24 | - |
| LLM-Inference-Bench [12] | Meta-Llama-3-8B | batch | 2 | 128/128 | 64 | NVIDIA A100-SXM4-40GB | 6813.3 | NVIDIA H100 | 17354.8 | 2.55 | - |
| LLM-Inference-Bench [12] | Meta-Llama-3-8B | batch | 2 | 1024/1024 | 1 | NVIDIA A100-SXM4-40GB | 204.0 | NVIDIA H100 | 401.2 | 1.97 | 0.91 |
| LLM-Inference-Bench [12] | Meta-Llama-3-8B | batch | 2 | 1024/1024 | 16 | NVIDIA A100-SXM4-40GB | 2261.3 | NVIDIA H100 | 5076.8 | 2.25 | - |
| LLM-Inference-Bench [12] | Meta-Llama-3-8B | batch | 2 | 1024/1024 | 32 | NVIDIA A100-SXM4-40GB | 3758.8 | NVIDIA H100 | 8625.0 | 2.29 | - |
| LLM-Inference-Bench [12] | Meta-Llama-3-8B | batch | 2 | 1024/1024 | 64 | NVIDIA A100-SXM4-40GB | 5071.8 | NVIDIA H100 | 13109.2 | 2.58 | - |
| LLM-Inference-Bench [12] | Meta-Llama-3-8B | batch | 2 | 2048/2048 | 1 | NVIDIA A100-SXM4-40GB | 201.2 | NVIDIA H100 | 402.9 | 2.00 | 0.93 |
| LLM-Inference-Bench [12] | Meta-Llama-3-8B | batch | 2 | 2048/2048 | 16 | NVIDIA A100-SXM4-40GB | 1995.9 | NVIDIA H100 | 4676.8 | 2.34 | - |
| LLM-Inference-Bench [12] | Meta-Llama-3-8B | batch | 2 | 2048/2048 | 32 | NVIDIA A100-SXM4-40GB | 3106.1 | NVIDIA H100 | 7407.4 | 2.38 | - |
| LLM-Inference-Bench [12] | Meta-Llama-3-8B | batch | 2 | 2048/2048 | 64 | NVIDIA A100-SXM4-40GB | 3895.0 | NVIDIA H100 | 10302.1 | 2.64 | - |
| LLM-Inference-Bench [12] | Meta-Llama-3-8B | batch | 1 | 128/128 | 1 | NVIDIA H100 80GB HBM3 | 257.6 | NVIDIA H100 | 247.8 | 0.96 | 0.96 |
| LLM-Inference-Bench [12] | Meta-Llama-3-8B | batch | 1 | 128/128 | 16 | NVIDIA H100 80GB HBM3 | 3515.6 | NVIDIA H100 | 3626.0 | 1.03 | - |
| LLM-Inference-Bench [12] | Meta-Llama-3-8B | batch | 1 | 128/128 | 32 | NVIDIA H100 80GB HBM3 | 6269.9 | NVIDIA H100 | 6712.8 | 1.07 | - |
| LLM-Inference-Bench [12] | Meta-Llama-3-8B | batch | 1 | 128/128 | 64 | NVIDIA H100 80GB HBM3 | 9704.7 | NVIDIA H100 | 11467.2 | 1.18 | - |
| LLM-Inference-Bench [12] | Meta-Llama-3-8B | batch | 1 | 1024/1024 | 1 | NVIDIA H100 80GB HBM3 | 252.9 | NVIDIA H100 | 245.4 | 0.97 | 0.97 |
| LLM-Inference-Bench [12] | Meta-Llama-3-8B | batch | 1 | 1024/1024 | 16 | NVIDIA H100 80GB HBM3 | 2972.2 | NVIDIA H100 | 3169.1 | 1.07 | - |
| LLM-Inference-Bench [12] | Meta-Llama-3-8B | batch | 1 | 1024/1024 | 32 | NVIDIA H100 80GB HBM3 | 5019.3 | NVIDIA H100 | 5323.0 | 1.06 | - |
| LLM-Inference-Bench [12] | Meta-Llama-3-8B | batch | 1 | 1024/1024 | 64 | NVIDIA H100 80GB HBM3 | 6968.7 | NVIDIA H100 | 8030.6 | 1.15 | - |
| LLM-Inference-Bench [12] | Meta-Llama-3-8B | batch | 1 | 2048/2048 | 1 | NVIDIA H100 80GB HBM3 | 251.3 | NVIDIA H100 | 245.6 | 0.98 | 0.98 |
| LLM-Inference-Bench [12] | Meta-Llama-3-8B | batch | 1 | 2048/2048 | 16 | NVIDIA H100 80GB HBM3 | 2567.0 | NVIDIA H100 | 2816.6 | 1.10 | - |
| LLM-Inference-Bench [12] | Meta-Llama-3-8B | batch | 1 | 2048/2048 | 32 | NVIDIA H100 80GB HBM3 | 4138.1 | NVIDIA H100 | 4355.6 | 1.05 | - |
| LLM-Inference-Bench [12] | Meta-Llama-3-8B | batch | 1 | 2048/2048 | 64 | NVIDIA H100 80GB HBM3 | 5437.0 | NVIDIA H100 | 5970.2 | 1.10 | - |
| LLM-Inference-Bench [12] | Meta-Llama-3-8B | batch | 2 | 128/128 | 1 | NVIDIA H100 80GB HBM3 | 300.7 | NVIDIA H100 | 403.9 | 1.34 | 1.34 |
| LLM-Inference-Bench [12] | Meta-Llama-3-8B | batch | 2 | 128/128 | 16 | NVIDIA H100 80GB HBM3 | 4114.2 | NVIDIA H100 | 5622.3 | 1.37 | - |
| LLM-Inference-Bench [12] | Meta-Llama-3-8B | batch | 2 | 128/128 | 32 | NVIDIA H100 80GB HBM3 | 7042.5 | NVIDIA H100 | 10332.0 | 1.47 | - |
| LLM-Inference-Bench [12] | Meta-Llama-3-8B | batch | 2 | 128/128 | 64 | NVIDIA H100 80GB HBM3 | 10650.7 | NVIDIA H100 | 17354.8 | 1.63 | - |
| LLM-Inference-Bench [12] | Meta-Llama-3-8B | batch | 2 | 1024/1024 | 1 | NVIDIA H100 80GB HBM3 | 306.3 | NVIDIA H100 | 401.2 | 1.31 | 1.31 |
| LLM-Inference-Bench [12] | Meta-Llama-3-8B | batch | 2 | 1024/1024 | 16 | NVIDIA H100 80GB HBM3 | 3389.5 | NVIDIA H100 | 5076.8 | 1.50 | - |
| LLM-Inference-Bench [12] | Meta-Llama-3-8B | batch | 2 | 1024/1024 | 32 | NVIDIA H100 80GB HBM3 | 5753.9 | NVIDIA H100 | 8625.0 | 1.50 | - |
| LLM-Inference-Bench [12] | Meta-Llama-3-8B | batch | 2 | 1024/1024 | 64 | NVIDIA H100 80GB HBM3 | 8340.8 | NVIDIA H100 | 13109.2 | 1.57 | - |
| LLM-Inference-Bench [12] | Meta-Llama-3-8B | batch | 2 | 2048/2048 | 1 | NVIDIA H100 80GB HBM3 | 302.0 | NVIDIA H100 | 402.9 | 1.33 | 1.33 |
| LLM-Inference-Bench [12] | Meta-Llama-3-8B | batch | 2 | 2048/2048 | 16 | NVIDIA H100 80GB HBM3 | 3169.5 | NVIDIA H100 | 4676.8 | 1.48 | - |
| LLM-Inference-Bench [12] | Meta-Llama-3-8B | batch | 2 | 2048/2048 | 32 | NVIDIA H100 80GB HBM3 | 4831.7 | NVIDIA H100 | 7407.4 | 1.53 | - |
| LLM-Inference-Bench [12] | Meta-Llama-3-8B | batch | 2 | 2048/2048 | 64 | NVIDIA H100 80GB HBM3 | 6617.7 | NVIDIA H100 | 10302.1 | 1.56 | - |
| LLM-Inference-Bench [12] | Meta-Llama-3-8B | batch | 4 | 128/128 | 1 | NVIDIA H100 80GB HBM3 | 336.8 | NVIDIA H100 | 611.8 | 1.82 | 1.82 |
| LLM-Inference-Bench [12] | Meta-Llama-3-8B | batch | 4 | 128/128 | 16 | NVIDIA H100 80GB HBM3 | 5071.7 | NVIDIA H100 | 8301.3 | 1.64 | - |
| LLM-Inference-Bench [12] | Meta-Llama-3-8B | batch | 4 | 128/128 | 32 | NVIDIA H100 80GB HBM3 | 8451.0 | NVIDIA H100 | 15383.5 | 1.82 | - |
| LLM-Inference-Bench [12] | Meta-Llama-3-8B | batch | 4 | 128/128 | 64 | NVIDIA H100 80GB HBM3 | 12527.3 | NVIDIA H100 | 26353.0 | 2.10 | - |
| LLM-Inference-Bench [12] | Meta-Llama-3-8B | batch | 4 | 1024/1024 | 1 | NVIDIA H100 80GB HBM3 | 340.4 | NVIDIA H100 | 610.5 | 1.79 | 1.79 |
| LLM-Inference-Bench [12] | Meta-Llama-3-8B | batch | 4 | 1024/1024 | 16 | NVIDIA H100 80GB HBM3 | 4205.4 | NVIDIA H100 | 7846.9 | 1.87 | - |
| LLM-Inference-Bench [12] | Meta-Llama-3-8B | batch | 4 | 1024/1024 | 32 | NVIDIA H100 80GB HBM3 | 6752.6 | NVIDIA H100 | 13400.9 | 1.98 | - |
| LLM-Inference-Bench [12] | Meta-Llama-3-8B | batch | 4 | 1024/1024 | 64 | NVIDIA H100 80GB HBM3 | 9601.9 | NVIDIA H100 | 20910.0 | 2.18 | - |
| LLM-Inference-Bench [12] | Meta-Llama-3-8B | batch | 4 | 2048/2048 | 1 | NVIDIA H100 80GB HBM3 | 341.7 | NVIDIA H100 | 603.5 | 1.77 | 1.77 |
| LLM-Inference-Bench [12] | Meta-Llama-3-8B | batch | 4 | 2048/2048 | 16 | NVIDIA H100 80GB HBM3 | 4033.0 | NVIDIA H100 | 7161.2 | 1.78 | - |
| LLM-Inference-Bench [12] | Meta-Llama-3-8B | batch | 4 | 2048/2048 | 32 | NVIDIA H100 80GB HBM3 | 5976.8 | NVIDIA H100 | 11659.3 | 1.95 | - |
| LLM-Inference-Bench [12] | Meta-Llama-3-8B | batch | 4 | 2048/2048 | 64 | NVIDIA H100 80GB HBM3 | 7862.1 | NVIDIA H100 | 17022.3 | 2.17 | - |

