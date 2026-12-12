# Porównanie GPU

GPU: NVIDIA H100 (vllm), NVIDIA H100 (vllm), NVIDIA H100 (vllm), NVIDIA H100 (vllm), NVIDIA H100 (vllm), NVIDIA H100 (vllm), NVIDIA H100 (vllm)

## Qwen3-0.6B (TP=1)

| GPU | backend | VRAM [GB] | decode tok/s (b=1) | TTFT [s] | max tok/s (batch) | KV [tok] | max kontekst |
|---|---|---|---|---|---|---|---|
| NVIDIA H100 | vllm | 94 | 589.6 | 0.006 | 19520.7 | 741888 | 131040 |

![Qwen3-0.6B (TP=1)](cmp_Qwen3-0.6B_tp1.png)

## Qwen3-1.7B (TP=1)

| GPU | backend | VRAM [GB] | decode tok/s (b=1) | TTFT [s] | max tok/s (batch) | KV [tok] | max kontekst |
|---|---|---|---|---|---|---|---|
| NVIDIA H100 | vllm | 94 | 366.9 | 0.006 | 13982.4 | 721408 | 131040 |

![Qwen3-1.7B (TP=1)](cmp_Qwen3-1.7B_tp1.png)

## Qwen3-4B (TP=1)

| GPU | backend | VRAM [GB] | decode tok/s (b=1) | TTFT [s] | max tok/s (batch) | KV [tok] | max kontekst |
|---|---|---|---|---|---|---|---|
| NVIDIA H100 | vllm | 94 | 192.5 | 0.008 | 7756.7 | 527872 | 131040 |

![Qwen3-4B (TP=1)](cmp_Qwen3-4B_tp1.png)

## Qwen3-8B (TP=1)

| GPU | backend | VRAM [GB] | decode tok/s (b=1) | TTFT [s] | max tok/s (batch) | KV [tok] | max kontekst |
|---|---|---|---|---|---|---|---|
| NVIDIA H100 | vllm | 94 | 118.6 | 0.012 | 4994.6 | 471552 | 131040 |

![Qwen3-8B (TP=1)](cmp_Qwen3-8B_tp1.png)

## Qwen3-14B (TP=1)

| GPU | backend | VRAM [GB] | decode tok/s (b=1) | TTFT [s] | max tok/s (batch) | KV [tok] | max kontekst |
|---|---|---|---|---|---|---|---|
| NVIDIA H100 | vllm | 94 | 70.0 | 0.018 | 3004.7 | 338944 | 131040 |

![Qwen3-14B (TP=1)](cmp_Qwen3-14B_tp1.png)

## Qwen3-32B (TP=1)

| GPU | backend | VRAM [GB] | decode tok/s (b=1) | TTFT [s] | max tok/s (batch) | KV [tok] | max kontekst |
|---|---|---|---|---|---|---|---|
| NVIDIA H100 | vllm | 94 | 32.1 | 0.037 | 1352.7 | 67072 | 66976 |

![Qwen3-32B (TP=1)](cmp_Qwen3-32B_tp1.png)

## Qwen3-4B (TP=2)

| GPU | backend | VRAM [GB] | decode tok/s (b=1) | TTFT [s] | max tok/s (batch) | KV [tok] | max kontekst |
|---|---|---|---|---|---|---|---|
| NVIDIA H100 | vllm | 94 | 284.8 | 0.007 | 10345.5 | 1104896 | 131040 |

![Qwen3-4B (TP=2)](cmp_Qwen3-4B_tp2.png)

## Qwen3-8B (TP=2)

| GPU | backend | VRAM [GB] | decode tok/s (b=1) | TTFT [s] | max tok/s (batch) | KV [tok] | max kontekst |
|---|---|---|---|---|---|---|---|
| NVIDIA H100 | vllm | 94 | 190.5 | 0.009 | 7264.3 | 1048576 | 131040 |

![Qwen3-8B (TP=2)](cmp_Qwen3-8B_tp2.png)

## Qwen3-14B (TP=2)

| GPU | backend | VRAM [GB] | decode tok/s (b=1) | TTFT [s] | max tok/s (batch) | KV [tok] | max kontekst |
|---|---|---|---|---|---|---|---|
| NVIDIA H100 | vllm | 94 | 119.6 | 0.013 | 4680.7 | 861184 | 131040 |

![Qwen3-14B (TP=2)](cmp_Qwen3-14B_tp2.png)

## Qwen3-32B (TP=2)

| GPU | backend | VRAM [GB] | decode tok/s (b=1) | TTFT [s] | max tok/s (batch) | KV [tok] | max kontekst |
|---|---|---|---|---|---|---|---|
| NVIDIA H100 | vllm | 94 | 58.1 | 0.024 | 2262.0 | 397312 | 131040 |

![Qwen3-32B (TP=2)](cmp_Qwen3-32B_tp2.png)

## Qwen3-8B (TP=4)

| GPU | backend | VRAM [GB] | decode tok/s (b=1) | TTFT [s] | max tok/s (batch) | KV [tok] | max kontekst |
|---|---|---|---|---|---|---|---|
| NVIDIA H100 | vllm | 94 | 282.6 | 0.008 | 10523.4 | 2220032 | 131040 |

![Qwen3-8B (TP=4)](cmp_Qwen3-8B_tp4.png)

## Qwen3-32B (TP=4)

| GPU | backend | VRAM [GB] | decode tok/s (b=1) | TTFT [s] | max tok/s (batch) | KV [tok] | max kontekst |
|---|---|---|---|---|---|---|---|
| NVIDIA H100 | vllm | 94 | 96.9 | 0.019 | 2291.0 | 1052672 | 131040 |

![Qwen3-32B (TP=4)](cmp_Qwen3-32B_tp4.png)

## Qwen2.5-7B-Instruct (TP=1)

| GPU | backend | VRAM [GB] | decode tok/s (b=1) | TTFT [s] | max tok/s (batch) | KV [tok] | max kontekst |
|---|---|---|---|---|---|---|---|
| NVIDIA H100 | vllm | 94 | - | - | - | 1232896 | 30720 |

## Meta-Llama-3-8B (TP=1)

| GPU | backend | VRAM [GB] | decode tok/s (b=1) | TTFT [s] | max tok/s (batch) | KV [tok] | max kontekst |
|---|---|---|---|---|---|---|---|
| NVIDIA H100 | vllm | 94 | - | - | 5818.0 | 536576 | 0 |

![Meta-Llama-3-8B (TP=1)](cmp_Meta-Llama-3-8B_tp1.png)

## Meta-Llama-3-8B (TP=2)

| GPU | backend | VRAM [GB] | decode tok/s (b=1) | TTFT [s] | max tok/s (batch) | KV [tok] | max kontekst |
|---|---|---|---|---|---|---|---|
| NVIDIA H100 | vllm | 94 | - | - | 8704.0 | 1190912 | 0 |

![Meta-Llama-3-8B (TP=2)](cmp_Meta-Llama-3-8B_tp2.png)

## Meta-Llama-3-8B (TP=4)

| GPU | backend | VRAM [GB] | decode tok/s (b=1) | TTFT [s] | max tok/s (batch) | KV [tok] | max kontekst |
|---|---|---|---|---|---|---|---|
| NVIDIA H100 | vllm | 94 | - | - | 13304.0 | 2519040 | 0 |

![Meta-Llama-3-8B (TP=4)](cmp_Meta-Llama-3-8B_tp4.png)

## Literatura vs pomiar

| Źródło | Model | Scenariusz | TP | prompt/wyjście | batch | GPU (lit.) | lit. | GPU (nasze) | nasze | nasze/lit. | nasze/lit. po skalowaniu |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Qwen2.5 Speed Benchmark [13] | Qwen2.5-7B-Instruct | context | 1 | 1/2048 | 1 | NVIDIA A100-SXM4-80GB | 84.28 | NVIDIA H100 | 131.1 | 1.56 | 0.95 |
| Qwen2.5 Speed Benchmark [13] | Qwen2.5-7B-Instruct | context | 1 | 6144/2048 | 1 | NVIDIA A100-SXM4-80GB | 80.7 | NVIDIA H100 | 128.9 | 1.60 | 0.97 |
| Qwen2.5 Speed Benchmark [13] | Qwen2.5-7B-Instruct | context | 1 | 14336/2048 | 1 | NVIDIA A100-SXM4-80GB | 77.69 | NVIDIA H100 | 124.0 | 1.60 | 0.97 |
| Qwen2.5 Speed Benchmark [13] | Qwen2.5-7B-Instruct | context | 1 | 30720/2048 | 1 | NVIDIA A100-SXM4-80GB | 70.33 | NVIDIA H100 | 114.2 | 1.62 | 0.99 |
| LLM-Inference-Bench [12] | Meta-Llama-3-8B | batch | 1 | 128/128 | 1 | NVIDIA A100-SXM4-40GB | 140.2 | NVIDIA H100 | 252.2 | 1.80 | 0.84 |
| LLM-Inference-Bench [12] | Meta-Llama-3-8B | batch | 1 | 128/128 | 16 | NVIDIA A100-SXM4-40GB | 1869.0 | NVIDIA H100 | 3694.6 | 1.98 | - |
| LLM-Inference-Bench [12] | Meta-Llama-3-8B | batch | 1 | 128/128 | 32 | NVIDIA A100-SXM4-40GB | 3136.7 | NVIDIA H100 | 6809.1 | 2.17 | - |
| LLM-Inference-Bench [12] | Meta-Llama-3-8B | batch | 1 | 128/128 | 64 | NVIDIA A100-SXM4-40GB | 4981.9 | NVIDIA H100 | 11636.0 | 2.34 | - |
| LLM-Inference-Bench [12] | Meta-Llama-3-8B | batch | 1 | 1024/1024 | 1 | NVIDIA A100-SXM4-40GB | 137.1 | NVIDIA H100 | 250.0 | 1.82 | 0.85 |
| LLM-Inference-Bench [12] | Meta-Llama-3-8B | batch | 1 | 1024/1024 | 16 | NVIDIA A100-SXM4-40GB | 1645.4 | NVIDIA H100 | 3226.4 | 1.96 | - |
| LLM-Inference-Bench [12] | Meta-Llama-3-8B | batch | 1 | 1024/1024 | 32 | NVIDIA A100-SXM4-40GB | 2486.6 | NVIDIA H100 | 5394.2 | 2.17 | - |
| LLM-Inference-Bench [12] | Meta-Llama-3-8B | batch | 1 | 1024/1024 | 64 | NVIDIA A100-SXM4-40GB | 3624.6 | NVIDIA H100 | 8099.8 | 2.23 | - |
| LLM-Inference-Bench [12] | Meta-Llama-3-8B | batch | 1 | 2048/2048 | 1 | NVIDIA A100-SXM4-40GB | 136.2 | NVIDIA H100 | 247.1 | 1.81 | 0.84 |
| LLM-Inference-Bench [12] | Meta-Llama-3-8B | batch | 1 | 2048/2048 | 16 | NVIDIA A100-SXM4-40GB | 1422.5 | NVIDIA H100 | 2814.3 | 1.98 | - |
| LLM-Inference-Bench [12] | Meta-Llama-3-8B | batch | 1 | 2048/2048 | 32 | NVIDIA A100-SXM4-40GB | 1980.0 | NVIDIA H100 | 4357.7 | 2.20 | - |
| LLM-Inference-Bench [12] | Meta-Llama-3-8B | batch | 1 | 2048/2048 | 64 | NVIDIA A100-SXM4-40GB | 2084.8 | NVIDIA H100 | 5960.8 | 2.86 | - |
| LLM-Inference-Bench [12] | Meta-Llama-3-8B | batch | 2 | 128/128 | 1 | NVIDIA A100-SXM4-40GB | 203.7 | NVIDIA H100 | 402.7 | 1.98 | 0.92 |
| LLM-Inference-Bench [12] | Meta-Llama-3-8B | batch | 2 | 128/128 | 16 | NVIDIA A100-SXM4-40GB | 2667.8 | NVIDIA H100 | 5598.2 | 2.10 | - |
| LLM-Inference-Bench [12] | Meta-Llama-3-8B | batch | 2 | 128/128 | 32 | NVIDIA A100-SXM4-40GB | 4605.4 | NVIDIA H100 | 10298.9 | 2.24 | - |
| LLM-Inference-Bench [12] | Meta-Llama-3-8B | batch | 2 | 128/128 | 64 | NVIDIA A100-SXM4-40GB | 6813.3 | NVIDIA H100 | 17407.9 | 2.55 | - |
| LLM-Inference-Bench [12] | Meta-Llama-3-8B | batch | 2 | 1024/1024 | 1 | NVIDIA A100-SXM4-40GB | 204.0 | NVIDIA H100 | 400.5 | 1.96 | 0.91 |
| LLM-Inference-Bench [12] | Meta-Llama-3-8B | batch | 2 | 1024/1024 | 16 | NVIDIA A100-SXM4-40GB | 2261.3 | NVIDIA H100 | 5068.9 | 2.24 | - |
| LLM-Inference-Bench [12] | Meta-Llama-3-8B | batch | 2 | 1024/1024 | 32 | NVIDIA A100-SXM4-40GB | 3758.8 | NVIDIA H100 | 8618.4 | 2.29 | - |
| LLM-Inference-Bench [12] | Meta-Llama-3-8B | batch | 2 | 1024/1024 | 64 | NVIDIA A100-SXM4-40GB | 5071.8 | NVIDIA H100 | 13094.4 | 2.58 | - |
| LLM-Inference-Bench [12] | Meta-Llama-3-8B | batch | 2 | 2048/2048 | 1 | NVIDIA A100-SXM4-40GB | 201.2 | NVIDIA H100 | 395.8 | 1.97 | 0.91 |
| LLM-Inference-Bench [12] | Meta-Llama-3-8B | batch | 2 | 2048/2048 | 16 | NVIDIA A100-SXM4-40GB | 1995.9 | NVIDIA H100 | 4550.1 | 2.28 | - |
| LLM-Inference-Bench [12] | Meta-Llama-3-8B | batch | 2 | 2048/2048 | 32 | NVIDIA A100-SXM4-40GB | 3106.1 | NVIDIA H100 | 7253.8 | 2.34 | - |
| LLM-Inference-Bench [12] | Meta-Llama-3-8B | batch | 2 | 2048/2048 | 64 | NVIDIA A100-SXM4-40GB | 3895.0 | NVIDIA H100 | 10165.2 | 2.61 | - |
| LLM-Inference-Bench [12] | Meta-Llama-3-8B | batch | 1 | 128/128 | 1 | NVIDIA H100 80GB HBM3 | 257.6 | NVIDIA H100 | 252.2 | 0.98 | 0.98 |
| LLM-Inference-Bench [12] | Meta-Llama-3-8B | batch | 1 | 128/128 | 16 | NVIDIA H100 80GB HBM3 | 3515.6 | NVIDIA H100 | 3694.6 | 1.05 | - |
| LLM-Inference-Bench [12] | Meta-Llama-3-8B | batch | 1 | 128/128 | 32 | NVIDIA H100 80GB HBM3 | 6269.9 | NVIDIA H100 | 6809.1 | 1.09 | - |
| LLM-Inference-Bench [12] | Meta-Llama-3-8B | batch | 1 | 128/128 | 64 | NVIDIA H100 80GB HBM3 | 9704.7 | NVIDIA H100 | 11636.0 | 1.20 | - |
| LLM-Inference-Bench [12] | Meta-Llama-3-8B | batch | 1 | 1024/1024 | 1 | NVIDIA H100 80GB HBM3 | 252.9 | NVIDIA H100 | 250.0 | 0.99 | 0.99 |
| LLM-Inference-Bench [12] | Meta-Llama-3-8B | batch | 1 | 1024/1024 | 16 | NVIDIA H100 80GB HBM3 | 2972.2 | NVIDIA H100 | 3226.4 | 1.09 | - |
| LLM-Inference-Bench [12] | Meta-Llama-3-8B | batch | 1 | 1024/1024 | 32 | NVIDIA H100 80GB HBM3 | 5019.3 | NVIDIA H100 | 5394.2 | 1.07 | - |
| LLM-Inference-Bench [12] | Meta-Llama-3-8B | batch | 1 | 1024/1024 | 64 | NVIDIA H100 80GB HBM3 | 6968.7 | NVIDIA H100 | 8099.8 | 1.16 | - |
| LLM-Inference-Bench [12] | Meta-Llama-3-8B | batch | 1 | 2048/2048 | 1 | NVIDIA H100 80GB HBM3 | 251.3 | NVIDIA H100 | 247.1 | 0.98 | 0.98 |
| LLM-Inference-Bench [12] | Meta-Llama-3-8B | batch | 1 | 2048/2048 | 16 | NVIDIA H100 80GB HBM3 | 2567.0 | NVIDIA H100 | 2814.3 | 1.10 | - |
| LLM-Inference-Bench [12] | Meta-Llama-3-8B | batch | 1 | 2048/2048 | 32 | NVIDIA H100 80GB HBM3 | 4138.1 | NVIDIA H100 | 4357.7 | 1.05 | - |
| LLM-Inference-Bench [12] | Meta-Llama-3-8B | batch | 1 | 2048/2048 | 64 | NVIDIA H100 80GB HBM3 | 5437.0 | NVIDIA H100 | 5960.8 | 1.10 | - |
| LLM-Inference-Bench [12] | Meta-Llama-3-8B | batch | 2 | 128/128 | 1 | NVIDIA H100 80GB HBM3 | 300.7 | NVIDIA H100 | 402.7 | 1.34 | 1.34 |
| LLM-Inference-Bench [12] | Meta-Llama-3-8B | batch | 2 | 128/128 | 16 | NVIDIA H100 80GB HBM3 | 4114.2 | NVIDIA H100 | 5598.2 | 1.36 | - |
| LLM-Inference-Bench [12] | Meta-Llama-3-8B | batch | 2 | 128/128 | 32 | NVIDIA H100 80GB HBM3 | 7042.5 | NVIDIA H100 | 10298.9 | 1.46 | - |
| LLM-Inference-Bench [12] | Meta-Llama-3-8B | batch | 2 | 128/128 | 64 | NVIDIA H100 80GB HBM3 | 10650.7 | NVIDIA H100 | 17407.9 | 1.63 | - |
| LLM-Inference-Bench [12] | Meta-Llama-3-8B | batch | 2 | 1024/1024 | 1 | NVIDIA H100 80GB HBM3 | 306.3 | NVIDIA H100 | 400.5 | 1.31 | 1.31 |
| LLM-Inference-Bench [12] | Meta-Llama-3-8B | batch | 2 | 1024/1024 | 16 | NVIDIA H100 80GB HBM3 | 3389.5 | NVIDIA H100 | 5068.9 | 1.50 | - |
| LLM-Inference-Bench [12] | Meta-Llama-3-8B | batch | 2 | 1024/1024 | 32 | NVIDIA H100 80GB HBM3 | 5753.9 | NVIDIA H100 | 8618.4 | 1.50 | - |
| LLM-Inference-Bench [12] | Meta-Llama-3-8B | batch | 2 | 1024/1024 | 64 | NVIDIA H100 80GB HBM3 | 8340.8 | NVIDIA H100 | 13094.4 | 1.57 | - |
| LLM-Inference-Bench [12] | Meta-Llama-3-8B | batch | 2 | 2048/2048 | 1 | NVIDIA H100 80GB HBM3 | 302.0 | NVIDIA H100 | 395.8 | 1.31 | 1.31 |
| LLM-Inference-Bench [12] | Meta-Llama-3-8B | batch | 2 | 2048/2048 | 16 | NVIDIA H100 80GB HBM3 | 3169.5 | NVIDIA H100 | 4550.1 | 1.44 | - |
| LLM-Inference-Bench [12] | Meta-Llama-3-8B | batch | 2 | 2048/2048 | 32 | NVIDIA H100 80GB HBM3 | 4831.7 | NVIDIA H100 | 7253.8 | 1.50 | - |
| LLM-Inference-Bench [12] | Meta-Llama-3-8B | batch | 2 | 2048/2048 | 64 | NVIDIA H100 80GB HBM3 | 6617.7 | NVIDIA H100 | 10165.2 | 1.54 | - |
| LLM-Inference-Bench [12] | Meta-Llama-3-8B | batch | 4 | 128/128 | 1 | NVIDIA H100 80GB HBM3 | 336.8 | NVIDIA H100 | 611.2 | 1.81 | 1.81 |
| LLM-Inference-Bench [12] | Meta-Llama-3-8B | batch | 4 | 128/128 | 16 | NVIDIA H100 80GB HBM3 | 5071.7 | NVIDIA H100 | 8298.9 | 1.64 | - |
| LLM-Inference-Bench [12] | Meta-Llama-3-8B | batch | 4 | 128/128 | 32 | NVIDIA H100 80GB HBM3 | 8451.0 | NVIDIA H100 | 15409.9 | 1.82 | - |
| LLM-Inference-Bench [12] | Meta-Llama-3-8B | batch | 4 | 128/128 | 64 | NVIDIA H100 80GB HBM3 | 12527.3 | NVIDIA H100 | 26608.1 | 2.12 | - |
| LLM-Inference-Bench [12] | Meta-Llama-3-8B | batch | 4 | 1024/1024 | 1 | NVIDIA H100 80GB HBM3 | 340.4 | NVIDIA H100 | 608.9 | 1.79 | 1.79 |
| LLM-Inference-Bench [12] | Meta-Llama-3-8B | batch | 4 | 1024/1024 | 16 | NVIDIA H100 80GB HBM3 | 4205.4 | NVIDIA H100 | 7869.8 | 1.87 | - |
| LLM-Inference-Bench [12] | Meta-Llama-3-8B | batch | 4 | 1024/1024 | 32 | NVIDIA H100 80GB HBM3 | 6752.6 | NVIDIA H100 | 13402.0 | 1.98 | - |
| LLM-Inference-Bench [12] | Meta-Llama-3-8B | batch | 4 | 1024/1024 | 64 | NVIDIA H100 80GB HBM3 | 9601.9 | NVIDIA H100 | 20811.6 | 2.17 | - |
| LLM-Inference-Bench [12] | Meta-Llama-3-8B | batch | 4 | 2048/2048 | 1 | NVIDIA H100 80GB HBM3 | 341.7 | NVIDIA H100 | 603.3 | 1.77 | 1.77 |
| LLM-Inference-Bench [12] | Meta-Llama-3-8B | batch | 4 | 2048/2048 | 16 | NVIDIA H100 80GB HBM3 | 4033.0 | NVIDIA H100 | 7166.8 | 1.78 | - |
| LLM-Inference-Bench [12] | Meta-Llama-3-8B | batch | 4 | 2048/2048 | 32 | NVIDIA H100 80GB HBM3 | 5976.8 | NVIDIA H100 | 11625.3 | 1.95 | - |
| LLM-Inference-Bench [12] | Meta-Llama-3-8B | batch | 4 | 2048/2048 | 64 | NVIDIA H100 80GB HBM3 | 7862.1 | NVIDIA H100 | 16967.2 | 2.16 | - |

