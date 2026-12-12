"""Scenariusze pomiarowe: latency (TTFT/TPOT), skalowanie batcha, skalowanie kontekstu."""
from __future__ import annotations

import random
import statistics as st
import time

from .backends import Backend, OOMError


def make_prompts(token_range: list[int], vocab: int, batch: int, length: int,
                 rng: random.Random) -> list[list[int]]:
    lo, hi = token_range[0], min(token_range[1], vocab)
    return [[rng.randrange(lo, hi) for _ in range(length)] for _ in range(batch)]


def _timed(be: Backend, prompts, n: int) -> float:
    t = time.perf_counter()
    be.generate(prompts, n)
    return time.perf_counter() - t


def measure(be: Backend, prompts, new_tokens: int, repeats: int = 1, warmup: int = 0) -> dict:
    """Prefill mierzony osobno (1 token), decode = (całość - prefill)/(n-1)."""
    for _ in range(warmup):
        be.generate(prompts, 2)
    be.reset_peak()
    pre, tot = [], []
    for _ in range(repeats):
        pre.append(_timed(be, prompts, 1))
        tot.append(_timed(be, prompts, new_tokens))
    b, n = len(prompts), len(prompts[0])
    ttft, total = st.median(pre), st.median(tot)
    decode = total - ttft
    invalid = decode <= 0  # prefill dłuższy niż całe wywołanie (np. jednorazowa rozgrzewka) - decode nie do wyznaczenia
    steps = max(new_tokens - 1, 1)
    return {
        "batch": b, "prompt_len": n, "new_tokens": new_tokens,
        "ttft_s": ttft,
        "invalid": invalid,
        "tpot_ms": None if invalid else decode / steps * 1000,
        "decode_tok_s": None if invalid else b * steps / decode,   # przepustowość generacji
        "prefill_tok_s": b * n / ttft,
        "e2e_s": total,
        "throughput_tok_s": b * new_tokens / total,     # tokeny wyjściowe / czas
        "total_tok_s": b * (n + new_tokens) / total,    # (wejście + wyjście) / czas, jak w LLM-Inference-Bench
        "stdev_total_s": st.pstdev(tot) if len(tot) > 1 else 0.0,
        "peak_mem_gb": be.peak_mem_gb(),
    }


def _prompts(be, cfg, batch, length, rng):
    return make_prompts(cfg["prompt_token_range"], be.vocab_size, batch, length, rng)


def run_latency(be, cfg, rng):
    c = cfg["latency"]
    return measure(be, _prompts(be, cfg, 1, c["prompt_len"], rng), c["new_tokens"], c["repeats"], c["warmup"])


def run_batch_scaling(be, cfg, rng):
    c, rows = cfg["batch"], []
    for shape in c["shapes"]:
        n, new = shape["prompt_len"], shape["new_tokens"]
        for b in c["sizes"]:
            try:
                rows.append(measure(be, _prompts(be, cfg, b, n, rng), new, c["repeats"], c["warmup"]))
            except OOMError:
                rows.append({"batch": b, "prompt_len": n, "new_tokens": new, "oom": True})
                break
    return rows


def run_context_scaling(be, cfg, rng):
    """Długości z configu do granicy kontekstu silnika; jeśli lista wychodzi poza granicę,
    ostatni punkt to granica - new_tokens (pokazuje, że maksymalny kontekst faktycznie działa)."""
    c, rows = cfg["context"], []
    new, limit = c["new_tokens"], be.max_context
    lengths = [n for n in c["lengths"] if limit is None or n + new <= limit]
    cut = len(lengths) < len(c["lengths"])
    if cut and lengths and limit - new > lengths[-1]:
        lengths.append(limit - new)
    for n in lengths:
        try:
            rows.append(measure(be, _prompts(be, cfg, 1, n, rng), new, c["repeats"], c["warmup"]))
        except OOMError:
            rows.append({"batch": 1, "prompt_len": n, "new_tokens": new, "oom": True})
            break
    return rows


def kv_bytes_per_token(model_id: str, dtype_bytes: int = 2) -> int | None:
    """Teoretyczny rozmiar KV-cache na token: 2 * warstwy * kv_heads * head_dim * bajty."""
    try:
        from transformers import AutoConfig

        c = AutoConfig.from_pretrained(model_id)
        heads = c.num_attention_heads
        kv = getattr(c, "num_key_value_heads", heads)
        hd = getattr(c, "head_dim", None) or c.hidden_size // heads
        return 2 * c.num_hidden_layers * kv * hd * dtype_bytes
    except Exception:
        return None


def select_models(models: list[dict], vram_gib: float, frac: float, tp: int = 1,
                  bytes_per_param: float = 2.0) -> list[dict]:
    """Modele, których wagi [GiB] mieszczą się w `frac` łącznej pamięci `tp` kart."""
    return [m for m in models if m["params_b"] * 1e9 * bytes_per_param / 2**30 <= frac * vram_gib * tp]


def plan_runs(models: list[dict], cfg: dict, vram_gib: float, n_gpus: int,
              explicit: bool = False) -> tuple[list[tuple[dict, int]], list[str]]:
    """Pary (model, TP) do uruchomienia oraz modele pominięte, bo nie mieszczą się przy żadnym TP.
    explicit (modele z --models): bez filtra pamięci i min_params_b."""
    tpc = cfg["tensor_parallel"]
    sizes = [n_gpus] if tpc["sizes"] == "auto" else [t for t in tpc["sizes"] if t <= n_gpus]
    bpp = 4.0 if cfg["dtype"] == "fp32" else 2.0
    fits = lambda m, tp: explicit or bool(select_models([m], vram_gib, cfg["max_weights_fraction"], tp, bpp))
    runs = [(m, tp) for tp in sizes for m in models
            if fits(m, tp) and (tp == 1 or explicit or m["params_b"] >= tpc["min_params_b"])]
    skipped = [m["id"] for m in models if not any(fits(m, tp) for tp in sizes)]
    return runs, skipped


def run_model(be: Backend, model: dict, cfg: dict, rng: random.Random, tp: int = 1, log=print,
              on_progress=None) -> dict:
    """on_progress(res, done) - wywoływane po każdym scenariuszu (done=False) i po wszystkich (done=True),
    przed zwolnieniem modelu; pozwala zachować wyniki, gdy proces padnie później."""
    mid, ctx = model["id"], cfg["context"]
    res: dict = {"model": mid, "params_b": model["params_b"], "tp": tp, "status": "ok"}
    t = time.perf_counter()
    try:
        be.load(mid, ctx["max_model_len"], tp, ctx.get("yarn"))
    except OOMError as e:
        res.update(status="oom_on_load", error=str(e)[:300])
        log(f"  OOM podczas ładowania {mid}")
        return res
    res["load_time_s"] = time.perf_counter() - t
    res["weights_mem_gb"] = be.weights_mem_gb()
    res["reserved_mem_gb"] = be.reserved_mem_gb()
    res["dtype"] = be.dtype
    res["max_position"] = be.max_position
    res["max_model_len"] = be.max_context
    res["kv_cache_tokens"] = be.kv_cache_tokens
    res["kv_bytes_per_token"] = kv_bytes_per_token(mid, 2 if be.dtype != "fp32" else 4)
    scenarios = {"latency": run_latency, "batch": run_batch_scaling, "context": run_context_scaling}
    try:
        for key in cfg["scenarios"]:
            log(f"  {key} ...")
            try:
                res[key] = scenarios[key](be, cfg, rng)
            except OOMError as e:
                res[key] = None
                res.setdefault("errors", {})[key] = str(e)[:300]
            if on_progress:
                on_progress(res, False)
        ok = lambda rows, k: [r[k] for r in rows or [] if not r.get("oom")]
        res["max_context_ok"] = max(ok(res.get("context"), "prompt_len"), default=0)
        res["max_batch_ok"] = max(ok(res.get("batch"), "batch"), default=0)
        if on_progress:
            on_progress(res, True)
    finally:
        be.unload()
    return res
