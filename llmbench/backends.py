"""Backendy inferencji. Wspólny interfejs pozwala porównywać silniki (HF vs vLLM)."""
from __future__ import annotations

import os
import time
from abc import ABC, abstractmethod

from . import gpu as gpumod


class OOMError(Exception):
    """Brak pamięci GPU (lub kontekst ponad możliwości silnika)."""


class Backend(ABC):
    name = "base"

    def __init__(self, dtype: str = "auto", device_index: int = 0, **opts):
        self.dtype, self.device_index, self.opts = dtype, device_index, opts

    @abstractmethod
    def load(self, model_id: str, max_model_len: int | str, tp: int = 1, yarn: dict | None = None) -> None:
        """max_model_len: liczba tokenów albo "auto" (silnik dobiera największy mieszczący się w pamięci)."""

    @abstractmethod
    def generate(self, prompts: list[list[int]], new_tokens: int) -> None:
        """Generuje dokładnie `new_tokens` tokenów (greedy, bez EOS) dla każdego promptu."""

    @abstractmethod
    def unload(self) -> None: ...

    def reset_peak(self) -> None: ...

    def peak_mem_gb(self) -> float | None:
        return None

    def weights_mem_gb(self) -> float | None:
        return None

    def reserved_mem_gb(self) -> float | None:
        """Pamięć zajęta przez silnik na wszystkich kartach przebiegu (vLLM prealokuje KV-cache)."""
        return None

    @property
    def max_context(self) -> int | None:
        """Granica długości (prompt + wyjście) obsługiwana przez załadowany model."""
        return self.max_position

    @property
    def kv_cache_tokens(self) -> int | None:
        return None

    @property
    def vocab_size(self) -> int:
        return 32000

    @property
    def max_position(self) -> int | None:
        return None


def resolve_dtype(dtype: str, supports_bf16: bool) -> str:
    return ("bf16" if supports_bf16 else "fp16") if dtype == "auto" else dtype


class HFBackend(Backend):
    name = "hf"

    def load(self, model_id, max_model_len, tp=1, yarn=None):
        """HF jest tylko punktem odniesienia: jedna karta, bez YaRN (granica = max_position_embeddings)."""
        if tp != 1:
            raise ValueError("Backend hf obsługuje tylko TP=1")
        import torch
        from transformers import AutoConfig, AutoModelForCausalLM

        self.torch = torch
        info = gpumod.detect_gpu(self.device_index)
        self.dtype = resolve_dtype(self.dtype, info.supports_bf16)
        td = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[self.dtype]
        self.device = f"cuda:{self.device_index}"
        self._cfg = AutoConfig.from_pretrained(model_id)
        try:
            self.model = AutoModelForCausalLM.from_pretrained(
                model_id, torch_dtype=td, attn_implementation="sdpa").to(self.device).eval()
        except torch.cuda.OutOfMemoryError as e:
            self.unload()
            raise OOMError(str(e)) from e
        torch.cuda.synchronize()
        self._weights = torch.cuda.memory_allocated(self.device) / 1024**3

    def generate(self, prompts, new_tokens):
        torch = self.torch
        ids = torch.tensor(prompts, device=self.device)
        try:
            with torch.inference_mode():
                self.model.generate(
                    input_ids=ids, attention_mask=torch.ones_like(ids), do_sample=False,
                    max_new_tokens=new_tokens, min_new_tokens=new_tokens, pad_token_id=0)
            torch.cuda.synchronize()
        except torch.cuda.OutOfMemoryError as e:
            torch.cuda.empty_cache()
            raise OOMError(str(e)) from e

    def unload(self):
        import gc

        self.__dict__.pop("model", None)
        gc.collect()
        if hasattr(self, "torch"):
            self.torch.cuda.empty_cache()

    def reset_peak(self):
        self.torch.cuda.reset_peak_memory_stats(self.device)

    def peak_mem_gb(self):
        return self.torch.cuda.max_memory_allocated(self.device) / 1024**3

    def weights_mem_gb(self):
        return self._weights

    @property
    def vocab_size(self):
        return self._cfg.vocab_size

    @property
    def max_position(self):
        return getattr(self._cfg, "max_position_embeddings", None)


VLLM_DTYPES = {"bf16": "bfloat16", "fp16": "float16", "fp32": "float32"}


def vllm_engine_kwargs(model_id: str, dtype: str, max_model_len: int | str, tp: int, yarn: dict | None,
                       rope_theta: float | None, opts: dict) -> dict:
    """Argumenty vllm.LLM. max_model_len "auto" -> -1 (vLLM dobiera największy kontekst mieszczący się w KV-cache).
    YaRN przez hf_overrides["rope_parameters"], jak w przykładzie context_extension z dokumentacji vLLM."""
    kw = {**opts, "model": model_id, "dtype": VLLM_DTYPES[dtype], "tensor_parallel_size": tp,
          "max_model_len": -1 if max_model_len == "auto" else max_model_len}
    if yarn:
        orig = yarn["original_max_position_embeddings"]
        rope = {"rope_type": "yarn", "factor": yarn["factor"], "original_max_position_embeddings": orig}
        if rope_theta is not None:
            rope["rope_theta"] = rope_theta
        # vLLM dla YaRN nie mnoży limitu przez factor - bierze max_position_embeddings jako już przeskalowany.
        kw["hf_overrides"] = {"rope_parameters": rope, "max_position_embeddings": int(orig * yarn["factor"])}
    return kw


def is_oom_error(e: Exception) -> bool:
    """Czy błąd silnika oznacza brak pamięci (a nie np. awarię NCCL czy jądra)."""
    msg = str(e).lower()
    return "memory" in msg or "oom" in msg


def _rope_theta(hf_cfg) -> float | None:
    """rope_theta z configu HF (transformers v5 trzyma go w rope_parameters)."""
    rp = getattr(hf_cfg, "rope_parameters", None) or {}
    return rp.get("rope_theta") or getattr(hf_cfg, "rope_theta", None)


class VLLMBackend(Backend):
    name = "vllm"

    def _used_gb(self) -> float:
        return sum(gpumod.used_memory_gb(i) or 0 for i in self._devices)

    def load(self, model_id, max_model_len, tp=1, yarn=None):
        from transformers import AutoConfig
        from vllm import LLM

        info = gpumod.detect_gpu(self.device_index)
        self.dtype = resolve_dtype(self.dtype, info.supports_bf16)
        self._cfg = AutoConfig.from_pretrained(model_id)
        self._devices = gpumod.nvml_indices(self.device_index, tp)
        before = self._used_gb()
        try:
            self.llm = LLM(**vllm_engine_kwargs(model_id, self.dtype, max_model_len, tp, yarn,
                                                _rope_theta(self._cfg), self.opts))
        except Exception as e:  # inne błędy (NCCL, jądra) kończą proces -> przebieg "crashed" z logiem
            if is_oom_error(e):
                raise OOMError(str(e)) from e
            raise
        self._reserved = self._used_gb() - before
        # Wartości rozstrzygnięte przez vLLM po profilowaniu pamięci (None, jeśli API ich nie udostępnia).
        vc = getattr(self.llm.llm_engine, "vllm_config", None)
        cc = getattr(vc, "cache_config", None)
        self._max_context = getattr(getattr(vc, "model_config", None), "max_model_len", None)
        blocks = getattr(cc, "num_gpu_blocks", None)
        self._kv_tokens = getattr(cc, "kv_cache_size_tokens", None) or (blocks and blocks * cc.block_size)

    def generate(self, prompts, new_tokens):
        from vllm import SamplingParams

        sp = SamplingParams(temperature=0, max_tokens=new_tokens, min_tokens=new_tokens,
                            ignore_eos=True)
        try:
            self.llm.generate([{"prompt_token_ids": p} for p in prompts], sp, use_tqdm=False)
        except Exception as e:
            if is_oom_error(e):
                raise OOMError(str(e)) from e
            raise

    def unload(self):
        import gc

        self.__dict__.pop("llm", None)
        gc.collect()

    def peak_mem_gb(self):  # vLLM prealokuje pamięć -> zajęta pamięć kart przebiegu
        return self._used_gb()

    def reserved_mem_gb(self):
        return self._reserved

    @property
    def max_context(self):
        return self._max_context

    @property
    def kv_cache_tokens(self):
        return self._kv_tokens

    @property
    def vocab_size(self):
        return self._cfg.vocab_size

    @property
    def max_position(self):
        return getattr(self._cfg, "max_position_embeddings", None)


class FakeBackend(Backend):
    """Symulator do testów i 'dry-run' bez GPU. Prefill ~ liniowy, decode ~ stały,
    OOM gdy batch*(prompt+wyjście) > OOM_TOKENS*tp. Model z 'crash' w nazwie zabija proces (test awarii)."""
    name = "fake"
    OOM_TOKENS = 5000
    MAX_CONTEXT = 32768
    tp, _max_context, _crash = 1, MAX_CONTEXT, None

    def load(self, model_id, max_model_len, tp=1, yarn=None):
        self._crash = model_id.split("/")[-1]   # testy awarii: crash (load), crashbatch (batch>1), crashexit (koniec)
        if self._crash == "crash":
            os._exit(3)
        self.tp = tp
        self._max_context = max_model_len if isinstance(max_model_len, int) else self.MAX_CONTEXT

    def generate(self, prompts, new_tokens):
        b, n = len(prompts), len(prompts[0])
        if self._crash == "crashbatch" and b > 1:
            os._exit(5)
        if b * (n + new_tokens) > self.OOM_TOKENS * self.tp:
            raise OOMError("fake OOM")
        time.sleep(1e-6 * b * n + 1e-4 * new_tokens)

    def unload(self):
        if self._crash == "crashexit":
            os._exit(4)

    def peak_mem_gb(self):
        return 1.0

    def weights_mem_gb(self):
        return 1.0

    @property
    def max_position(self):
        return self.MAX_CONTEXT

    @property
    def max_context(self):
        return self._max_context

    @property
    def kv_cache_tokens(self):
        return self.OOM_TOKENS * self.tp


def make_backend(name: str, **kw) -> Backend:
    return {"hf": HFBackend, "vllm": VLLMBackend, "fake": FakeBackend}[name](**kw)
