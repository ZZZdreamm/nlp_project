"""Model teoretyczny (p. 3.1 dokumentacji): wagi, maksymalny kontekst z pamięci, sufit decode (roofline), MBU."""
from __future__ import annotations


def weights_gib(params_b: float, bytes_per_param: float = 2.0) -> float:
    return params_b * 1e9 * bytes_per_param / 2**30


def max_context_tokens(vram_gib: float, util: float, weights_gib_: float, kv_bytes_per_token: int,
                       tp: int = 1) -> int:
    """Tokeny KV-cache mieszczące się w pamięci: (TP·util·VRAM − W) / k. Pomija aktywacje i narzut CUDA."""
    free = tp * util * vram_gib - weights_gib_
    return max(0, int(free * 2**30 // kv_bytes_per_token))


def decode_roofline_tok_s(bandwidth_gbs: float, params_b: float, tp: int = 1, bytes_per_param: float = 2.0) -> float:
    """Górna granica decode przy batch=1: każdy token czyta wszystkie wagi; TP sumuje przepustowość kart."""
    return tp * bandwidth_gbs * 1e9 / (params_b * 1e9 * bytes_per_param)


def gpu_bandwidth_gbs(gpu_name: str, table: dict) -> float | None:
    """Przepustowość pamięci z tabeli configu; klucz to podciąg nazwy GPU (najdłuższe dopasowanie wygrywa)."""
    hits = [k for k in table if k.lower() in gpu_name.lower()]
    return table[max(hits, key=len)] if hits else None


def annotate(run: dict, gpu_name: str, vram_gib: float, cfg: dict) -> dict:
    """Dopisuje do przebiegu wartości teoretyczne (`theory`) i MBU = decode(b=1) / sufit."""
    if run.get("status") != "ok" or not run.get("params_b"):
        return run
    bpp = 4.0 if run.get("dtype") == "fp32" else 2.0
    tp, w = run["tp"], weights_gib(run["params_b"], bpp)
    bw = gpu_bandwidth_gbs(gpu_name, cfg["gpu_bandwidth_gbs"])
    kv = run.get("kv_bytes_per_token")
    roof = decode_roofline_tok_s(bw, run["params_b"], tp, bpp) if bw else None
    run["theory"] = {
        "weights_gib": w,
        "max_context_tokens": max_context_tokens(vram_gib, cfg["vllm"]["gpu_memory_utilization"], w, kv, tp)
        if kv else None,
        "bandwidth_gbs": bw,
        "decode_roofline_tok_s": roof,
    }
    dec = (run.get("latency") or {}).get("decode_tok_s")
    run["mbu"] = dec / roof if dec and roof else None
    return run
