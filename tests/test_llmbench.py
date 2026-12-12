import json
import random
import time

import pytest

from llmbench import backends, bench, cli, gpu, report, theory
from llmbench.backends import FakeBackend

CFG = cli.load_config(None)


def test_slug():
    g = gpu.GPUInfo(name="NVIDIA A100-SXM4-40GB", memory_total_gb=40.0)
    assert g.slug == "a100-sxm4-40gb"
    assert gpu.GPUInfo(name="NVIDIA GeForce RTX 4090", memory_total_gb=24).slug == "rtx-4090-24gb"


def test_detect_never_crashes():
    assert isinstance(gpu.detect_gpu(0), gpu.GPUInfo)


def test_select_models_qwen3():
    frac = CFG["max_weights_fraction"]
    ids = lambda v, tp=1: [m["id"].split("/")[-1] for m in bench.select_models(CFG["models"], v, frac, tp)]
    assert "Qwen3-14B" in ids(39.4) and "Qwen3-32B" not in ids(39.4)   # A100 40GB, TP1
    assert "Qwen3-32B" in ids(39.4, tp=2)
    assert ids(7.6) == ["Qwen3-0.6B", "Qwen3-1.7B"]                      # karta 8 GB
    assert "Qwen3-4B" in ids(15.9) and "Qwen3-8B" not in ids(15.9)      # karta 16 GB


def test_load_config_overlay(tmp_path):
    f = tmp_path / "over.yaml"
    f.write_text("latency: {repeats: 9}\n")
    cfg = cli.load_config(str(f))
    assert cfg["latency"]["repeats"] == 9
    assert cfg["latency"]["prompt_len"] == CFG["latency"]["prompt_len"]
    assert cfg["models"] == CFG["models"]


QUIET = dict(log=lambda *_: None)


def cfg_with(**over):
    return cli.deep_merge(CFG, over)


def run_fake(cfg, tp=1):
    return bench.run_model(FakeBackend(), {"id": "x/fake", "params_b": 1}, cfg, random.Random(0), tp=tp, **QUIET)


def test_run_model_fake_finds_oom():
    res = run_fake(CFG)
    assert res["status"] == "ok" and res["latency"]["decode_tok_s"] > 0
    assert res["tp"] == 1 and res["kv_cache_tokens"] == FakeBackend.OOM_TOKENS
    assert res["max_context_ok"] == 4096  # FakeBackend.OOM_TOKENS=5000
    assert res["max_batch_ok"] == 16
    assert any(r.get("oom") for r in res["context"])


def test_measure_total_tok_s():
    r = bench.measure(FakeBackend(), [[1] * 100] * 2, 20)
    assert r["total_tok_s"] == pytest.approx(r["throughput_tok_s"] * (100 + 20) / 20)


def test_batch_shapes():
    cfg = cfg_with(scenarios=["batch"], batch={"sizes": [1, 2], "shapes": [
        {"prompt_len": 64, "new_tokens": 8}, {"prompt_len": 256, "new_tokens": 16}]})
    rows = run_fake(cfg)["batch"]
    assert [(r["prompt_len"], r["batch"]) for r in rows] == [(64, 1), (64, 2), (256, 1), (256, 2)]


def test_context_limit_point():
    cfg = cfg_with(scenarios=["context"], context={"lengths": [512, 2048, 4096], "new_tokens": 8,
                                                     "max_model_len": 3000})
    res = run_fake(cfg)
    assert [r["prompt_len"] for r in res["context"]] == [512, 2048, 2992]
    assert res["max_context_ok"] == 2992 and res["max_model_len"] == 3000


def test_context_limit_below_min():
    cfg = cfg_with(scenarios=["context"], context={"lengths": [512, 2048], "max_model_len": 100})
    res = run_fake(cfg)
    assert res["context"] == [] and res["max_context_ok"] == 0


def test_scenarios_subset():
    res = run_fake(cfg_with(scenarios=["batch"], batch={"sizes": [1]}))
    assert "batch" in res and "latency" not in res and "context" not in res


def plan(sizes, n_gpus, vram=39.4, models=None, explicit=False):
    cfg = cfg_with(tensor_parallel={"sizes": sizes})
    runs, skipped = bench.plan_runs(models or CFG["models"], cfg, vram, n_gpus, explicit)
    return [(m["id"].split("/")[-1], tp) for m, tp in runs], skipped


def test_plan_runs_clip():
    runs, _ = plan([1, 2, 4], n_gpus=2)
    assert {tp for _, tp in runs} == {1, 2}


def test_plan_runs_min_params():
    runs, _ = plan([1, 2], n_gpus=2)
    assert ("Qwen3-0.6B", 2) not in runs and ("Qwen3-8B", 2) in runs and ("Qwen3-0.6B", 1) in runs


def test_plan_runs_auto():
    runs, _ = plan("auto", n_gpus=2)
    assert runs and {tp for _, tp in runs} == {2} and ("Qwen3-32B", 2) in runs


def test_plan_runs_skipped():
    runs, skipped = plan([1], n_gpus=1, vram=7.6)
    assert "Qwen/Qwen3-32B" in skipped and ("Qwen3-32B", 1) not in runs


def test_plan_runs_explicit_unknown():
    runs, skipped = plan([1, 2, 4], n_gpus=4, models=[{"id": "x/y", "params_b": 0.0}], explicit=True)
    assert runs == [("y", 1), ("y", 2), ("y", 4)] and skipped == []


def test_visible_gpu_count_env(monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "3,5")
    assert gpu.visible_gpu_count() == 2


def run_cli(tmp_path, *args):
    cli.main(["run", "--backend", "fake", "--quick", "--out", str(tmp_path), *args])
    d = next(p for p in tmp_path.iterdir() if p.is_dir())
    return d, json.loads((d / "results.json").read_text())


def test_cli_fake_end_to_end(tmp_path):
    d, data = run_cli(tmp_path, "--tp", "1", "2", "--models", "x/a")
    assert [(r["model"], r["tp"], r["status"]) for r in data["models"]] == [("x/a", 1, "ok"), ("x/a", 2, "ok")]
    assert data["models"][1]["kv_cache_tokens"] == 2 * FakeBackend.OOM_TOKENS
    assert (d / "report.md").exists() and (d / "config.yaml").exists()
    cli.main(["compare", str(d), str(d), "--out", str(tmp_path / "cmp")])
    assert (tmp_path / "cmp" / "comparison.md").exists()


def test_worker_crash(tmp_path):
    _, data = run_cli(tmp_path, "--tp", "1", "--models", "x/crash", "x/ok")
    assert [r["status"] for r in data["models"]] == ["crashed", "ok"]
    assert data["models"][0]["returncode"] == 3


VLLM_OPTS = {"gpu_memory_utilization": 0.9, "enforce_eager": False, "seed": 0}


def test_vllm_engine_kwargs_yarn():
    kw = backends.vllm_engine_kwargs("Qwen/Qwen3-8B", "bf16", "auto", 2,
                                     {"factor": 4.0, "original_max_position_embeddings": 32768}, 1e6, VLLM_OPTS)
    assert kw["max_model_len"] == -1 and kw["tensor_parallel_size"] == 2 and kw["dtype"] == "bfloat16"
    assert kw["hf_overrides"] == {
        "rope_parameters": {"rope_type": "yarn", "factor": 4.0, "original_max_position_embeddings": 32768,
                            "rope_theta": 1e6},
        "max_position_embeddings": 131072}   # vLLM nie mnoży limitu przez factor dla YaRN
    assert kw["gpu_memory_utilization"] == 0.9 and kw["seed"] == 0


def test_vllm_engine_kwargs_plain():
    kw = backends.vllm_engine_kwargs("Qwen/Qwen2.5-7B-Instruct", "fp16", 32768, 1, None, 1e6, VLLM_OPTS)
    assert "hf_overrides" not in kw and kw["max_model_len"] == 32768 and kw["dtype"] == "float16"


def test_report_columns(tmp_path):
    d, _ = run_cli(tmp_path, "--tp", "1", "2", "--models", "x/a")
    rep = (d / "report.md").read_text()
    assert "| TP |" in rep and "KV [tok]" in rep and "total tok/s" in rep and "## x/a (TP=2)" in rep
    cli.main(["compare", str(d), "--out", str(tmp_path / "cmp")])
    cmp = (tmp_path / "cmp" / "comparison.md").read_text()
    assert "## a (TP=1)" in cmp and "## a (TP=2)" in cmp


@pytest.mark.parametrize("name", ["anchor_llama3.yaml", "anchor_qwen25.yaml"])
def test_anchor_configs_run_fake(tmp_path, name):
    cli.main(["run", "--backend", "fake", "--config", str(cli.ROOT / "configs" / name), "--out", str(tmp_path)])
    data = json.loads(next(tmp_path.iterdir()).joinpath("results.json").read_text())
    assert data["models"] and all(r["status"] == "ok" for r in data["models"])
    assert all(set(data["meta"]["config"]["scenarios"]) <= set(r) for r in data["models"])


def test_theory_values():
    assert theory.weights_gib(8.19) == pytest.approx(15.26, abs=0.01)
    assert theory.max_context_tokens(39.4, 0.9, 27.51, 160 * 1024) == pytest.approx(52_000, abs=1000)
    assert theory.max_context_tokens(15.9, 0.9, 15.26, 144 * 1024) == 0       # wagi się nie mieszczą
    assert theory.decode_roofline_tok_s(1555, 8.19) == pytest.approx(94.9, abs=0.1)
    assert theory.decode_roofline_tok_s(1555, 8.19, tp=2) == pytest.approx(189.9, abs=0.2)


def test_gpu_bandwidth_lookup():
    t = CFG["gpu_bandwidth_gbs"]
    assert theory.gpu_bandwidth_gbs("NVIDIA A100-SXM4-40GB", t) == 1555
    assert theory.gpu_bandwidth_gbs("NVIDIA A100-SXM4-80GB", t) == 2039
    assert theory.gpu_bandwidth_gbs("Some Unknown GPU", t) is None


def test_annotate_run():
    run = {"params_b": 8.19, "tp": 1, "status": "ok", "kv_bytes_per_token": 144 * 1024,
           "latency": {"decode_tok_s": 66.4}}
    theory.annotate(run, "NVIDIA A100-SXM4-40GB", 39.4, CFG)
    assert run["theory"]["decode_roofline_tok_s"] == pytest.approx(94.9, abs=0.1)
    assert run["mbu"] == pytest.approx(0.70, abs=0.01)
    assert run["theory"]["max_context_tokens"] > 100_000


def test_literature_comparison(tmp_path):
    cli.main(["run", "--backend", "fake", "--config", str(cli.ROOT / "configs" / "anchor_llama3.yaml"),
              "--out", str(tmp_path / "res")])
    d = next((tmp_path / "res").iterdir())
    cli.main(["compare", str(d), "--out", str(tmp_path / "cmp")])
    cmp = (tmp_path / "cmp" / "comparison.md").read_text()
    assert "## Literatura vs pomiar" in cmp
    assert "| LLM-Inference-Bench [12] | Meta-Llama-3-8B | batch | 1 | 128/128 | 1 | NVIDIA A100-SXM4-40GB | 140.2 |" in cmp


def test_compare_skips_empty_batch_plot(tmp_path):
    cli.main(["run", "--backend", "fake", "--config", str(cli.ROOT / "configs" / "anchor_qwen25.yaml"),
              "--out", str(tmp_path / "res")])
    cli.main(["compare", str(next((tmp_path / "res").iterdir())), "--out", str(tmp_path / "cmp")])
    assert not list((tmp_path / "cmp").glob("*.png"))


def test_vllm_engine_kwargs_passes_config_opts():
    kw = backends.vllm_engine_kwargs("m", "bf16", "auto", 1, None, None, {**CFG["vllm"], "seed": 0})
    assert kw["enable_prefix_caching"] is False   # inaczej powtórzone prompty trafiają w cache i psują TTFT/TPOT


def test_is_oom_error():
    assert backends.is_oom_error(RuntimeError("CUDA out of memory. Tried to allocate 2 GiB"))
    assert backends.is_oom_error(ValueError("larger than the available KV cache memory (1.2 GiB)"))
    assert not backends.is_oom_error(RuntimeError("Engine core initialization failed. NCCL error"))


def test_worker_crash_at_exit_keeps_results(tmp_path):
    _, data = run_cli(tmp_path, "--tp", "1", "--models", "x/crashexit")
    r = data["models"][0]
    assert r["status"] == "ok" and r["returncode"] == 4 and r["latency"]["decode_tok_s"] > 0


def test_worker_crash_midrun_keeps_partial(tmp_path):
    _, data = run_cli(tmp_path, "--tp", "1", "--models", "x/crashbatch")
    r = data["models"][0]
    assert r["status"] == "crashed" and r["returncode"] == 5 and r["latency"]["decode_tok_s"] > 0


def test_outdir_includes_job_id(tmp_path, monkeypatch):
    monkeypatch.setenv("SLURM_JOB_ID", "4242")
    d, _ = run_cli(tmp_path, "--tp", "1", "--models", "x/a")
    assert d.name.endswith("_4242")


def test_nvml_indices_mapping(monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "3,5")
    monkeypatch.setattr(gpu, "_nvml_detect", lambda i: gpu.GPUInfo(count=8))   # NVML widzi cały węzeł
    assert gpu.nvml_indices(0, 2) == [3, 5]
    monkeypatch.setattr(gpu, "_nvml_detect", lambda i: gpu.GPUInfo(count=2))   # cgroup: tylko nasze karty
    assert gpu.nvml_indices(0, 2) == [0, 1]


def test_gpu_bandwidth_exact_name_wins():
    t = {"NVIDIA H100 NVL": 3900, "NVIDIA H100": 3350}
    assert theory.gpu_bandwidth_gbs("NVIDIA H100", t) == 3350        # Lem: sama nazwa, bez sufiksu
    assert theory.gpu_bandwidth_gbs("NVIDIA H100 NVL", t) == 3900
    assert theory.gpu_bandwidth_gbs("NVIDIA H100 PCIe", t) is None   # brak dokładnej nazwy = brak wartości


class SlowPrefillBackend(FakeBackend):
    """Pierwsze wywołanie 1-tokenowe wolniejsze niż całość - jak jednorazowa rozgrzewka w vLLM przy TP=4."""
    def generate(self, prompts, new_tokens):
        time.sleep(0.05 if new_tokens == 1 else 0.001)


def test_measure_marks_invalid_decode():
    r = bench.measure(SlowPrefillBackend(), [[1] * 10], 8)
    assert r["invalid"] is True and r["decode_tok_s"] is None and r["tpot_ms"] is None
    assert r["throughput_tok_s"] > 0      # przepustowość e2e liczona z całego wywołania nadal ma sens


def test_report_renders_invalid_rows(tmp_path):
    res = bench.run_model(SlowPrefillBackend(), {"id": "x/slow", "params_b": 1},
                          cfg_with(scenarios=["batch", "context"], batch={"sizes": [1]},
                                   context={"lengths": [512], "max_model_len": 4096}),
                          random.Random(0), **QUIET)
    result = {"gpu": gpu.GPUInfo(name="X", memory_total_gb=1).to_dict(), "system": {"hostname": "h", "cpu_cores": 1,
              "ram_gb": 1, "packages": {}}, "meta": {"backend": "fake", "dtype": "bf16", "timestamp": "t"}, "models": [res]}
    rep = report.write_report(result, tmp_path).read_text()
    assert "| 512 |" in rep


class CountingBackend(FakeBackend):
    warmups = 0

    def generate(self, prompts, new_tokens):
        if new_tokens == 2:
            CountingBackend.warmups += 1
        super().generate(prompts, new_tokens)


def test_warmup_before_each_point():
    CountingBackend.warmups = 0
    cfg = cfg_with(scenarios=["batch", "context"], batch={"sizes": [1, 2, 4], "warmup": 1},
                   context={"lengths": [512, 1024], "warmup": 1, "max_model_len": 4096})
    bench.run_model(CountingBackend(), {"id": "x/c", "params_b": 1}, cfg, random.Random(0), **QUIET)
    assert CountingBackend.warmups == 3 + 2
