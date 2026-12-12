"""CLI:  python -m llmbench {info,run,report,compare}"""
from __future__ import annotations

import argparse
import json
import os
import random
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import yaml

from . import bench, gpu, theory
from .backends import make_backend, resolve_dtype
from .report import load_results, write_comparison, write_report

ROOT = Path(__file__).resolve().parent.parent


def deep_merge(base: dict, over: dict) -> dict:
    """Zwraca kopię `base` z nałożonym `over` (słowniki łączone rekurencyjnie, reszta nadpisywana)."""
    out = dict(base)
    for k, v in over.items():
        out[k] = deep_merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def load_config(path: str | None) -> dict:
    cfg = yaml.safe_load((ROOT / "configs" / "default.yaml").read_text())
    return deep_merge(cfg, yaml.safe_load(Path(path).read_text()) or {}) if path else cfg


def cmd_info(a):
    print(json.dumps({"gpu": gpu.detect_gpu(a.device).to_dict(), "system": gpu.system_info()}, indent=2))


def cmd_run(a):
    cfg = load_config(a.config)
    if a.quick:
        cfg = deep_merge(cfg, cfg["quick"])
    cfg["backend"] = backend = a.backend or cfg["backend"]
    cfg["dtype"] = a.dtype or cfg["dtype"]
    if a.tp:
        cfg["tensor_parallel"]["sizes"] = a.tp
    info = gpu.detect_gpu(a.device)
    n_gpus = gpu.visible_gpu_count()
    if backend == "fake":  # symulacja niezależna od sprzętu
        info.memory_total_gb = info.memory_total_gb or 24.0
        n_gpus = max([1] + [t for t in cfg["tensor_parallel"]["sizes"] if isinstance(t, int)])
    elif not info.memory_total_gb:
        sys.exit("Nie wykryto GPU. Użyj --backend fake do próbnego uruchomienia bez GPU.")
    if a.models:
        known = {m["id"]: m for m in cfg["models"]}
        models = [known.get(x, {"id": x, "params_b": 0.0}) for x in a.models]
    else:
        models = cfg["models"]
    runs, skipped = bench.plan_runs(models, cfg, info.memory_total_gb, n_gpus, explicit=bool(a.models))
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    run_id = os.environ.get("SLURM_JOB_ID") or str(os.getpid())  # joby startujące w tej samej sekundzie
    outdir = (Path(a.out) if a.out else ROOT / "results").resolve() / f"{info.slug}_{backend}_{stamp}_{run_id}"
    outdir.mkdir(parents=True, exist_ok=True)
    (outdir / "config.yaml").write_text(yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False))
    print(f"GPU: {info.name} x{n_gpus} ({info.memory_total_gb:.1f} GB, cc {info.compute_capability})")
    print(f"Backend: {backend} | przebiegi: {[(m['id'], tp) for m, tp in runs]}\nWyniki: {outdir}")

    result = {
        "gpu": info.to_dict(), "system": gpu.system_info(),
        "meta": {"backend": backend, "dtype": resolve_dtype(cfg["dtype"], info.supports_bf16),
                 "timestamp": datetime.now().isoformat(timespec="seconds"), "gpus_visible": n_gpus,
                 "config": cfg},
        "models": [], "skipped_models": skipped,
    }
    for m, tp in runs:
        print(f"[{m['id']} TP={tp}]", flush=True)
        result["models"].append(theory.annotate(run_worker(outdir, m, tp, a.device), info.name,
                                                info.memory_total_gb, cfg))
        (outdir / "results.json").write_text(json.dumps(result, indent=2))  # zapis po każdym przebiegu
    (outdir / "results.json").write_text(json.dumps(result, indent=2))
    print("Raport:", write_report(result, outdir))


def run_worker(outdir: Path, model: dict, tp: int, device: int) -> dict:
    """Jeden przebieg (model, TP) w osobnym procesie - vLLM nie sprząta pewnie po sobie, zwłaszcza przy TP > 1.
    Log procesu trafia do <outdir>/run_*.log."""
    name = f"run_{model['id'].replace('/', '_')}_tp{tp}"
    out, log = outdir / f"{name}.json", outdir / f"{name}.log"
    cmd = [sys.executable, "-m", "llmbench", "worker", "--config", str(outdir / "config.yaml"),
           "--model", model["id"], "--params-b", str(model["params_b"]), "--tp", str(tp),
           "--device", str(device), "--out", str(out)]
    with log.open("w") as f:
        rc = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, cwd=ROOT).returncode
    res = json.loads(out.read_text()) if out.exists() else \
        {"model": model["id"], "params_b": model["params_b"], "tp": tp, "status": "crashed", "incomplete": True}
    incomplete = res.pop("incomplete", False)
    if rc != 0:  # wyniki zapisane przed awarią zostają; awaria po wszystkich scenariuszach nie psuje przebiegu
        tail = log.read_text(errors="replace")[-2000:]
        print(f"  proces zakończony kodem {rc}, log: {log}\n{tail[-500:]}")
        res.update(returncode=rc, error=tail)
        if incomplete:
            res["status"] = "crashed"
    return res


def cmd_worker(a):
    cfg = load_config(a.config)
    be = make_backend(cfg["backend"], dtype=cfg["dtype"], device_index=a.device, seed=cfg["seed"],
                      **(cfg.get("vllm") or {}))
    save = lambda res, done: Path(a.out).write_text(json.dumps({**res, "incomplete": not done}, indent=2))
    res = bench.run_model(be, {"id": a.model, "params_b": a.params_b}, cfg, random.Random(cfg["seed"]), tp=a.tp,
                          on_progress=save)
    save(res, True)


def cmd_report(a):
    for r in load_results([a.path]):
        print(write_report(r, Path(a.path)))


def cmd_compare(a):
    res = load_results(a.paths)
    if not res:
        sys.exit("Brak wyników (results.json).")
    lit = yaml.safe_load(Path(a.literature).read_text())["literature"] if a.literature else []
    print(write_comparison(res, Path(a.out), lit, load_config(None)["gpu_bandwidth_gbs"]))


def main(argv=None):
    p = argparse.ArgumentParser(prog="llmbench")
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("info", help="wykryj GPU i środowisko"); s.add_argument("--device", type=int, default=0)
    s.set_defaults(f=cmd_info)
    s = sub.add_parser("run", help="uruchom benchmark i wygeneruj raport")
    s.add_argument("--config"); s.add_argument("--backend", choices=["hf", "vllm", "fake"])
    s.add_argument("--dtype", choices=["auto", "bf16", "fp16", "fp32"])
    s.add_argument("--models", nargs="+", help="nadpisz listę modeli (HF id)")
    s.add_argument("--device", type=int, default=0); s.add_argument("--out")
    s.add_argument("--quick", action="store_true", help="skrócony przebieg (sekcja quick z configu)")
    s.add_argument("--tp", type=int, nargs="+", help="nadpisz tensor_parallel.sizes, np. --tp 1 2 4")
    s.set_defaults(f=cmd_run)
    s = sub.add_parser("worker", help="(wewnętrzne) jeden przebieg model x TP")
    s.add_argument("--config", required=True); s.add_argument("--model", required=True)
    s.add_argument("--params-b", type=float, default=0.0); s.add_argument("--tp", type=int, default=1)
    s.add_argument("--device", type=int, default=0); s.add_argument("--out", required=True)
    s.set_defaults(f=cmd_worker)
    s = sub.add_parser("report", help="odtwórz raport z results.json"); s.add_argument("path")
    s.set_defaults(f=cmd_report)
    s = sub.add_parser("compare", help="porównaj wyniki z wielu GPU")
    s.add_argument("paths", nargs="+"); s.add_argument("--out", default=str(ROOT / "results" / "comparison"))
    s.add_argument("--literature", default=str(ROOT / "configs" / "literature.yaml"),
                   help="wyniki z literatury do porównania ('' = bez porównania)")
    s.set_defaults(f=cmd_compare)
    a = p.parse_args(argv)
    a.f(a)


if __name__ == "__main__":
    main()
