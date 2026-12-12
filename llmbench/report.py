"""Generowanie raportów: Markdown + wykresy PNG dla jednego GPU oraz porównanie wielu GPU."""
from __future__ import annotations

import json
from pathlib import Path


def _f(x, spec=".1f", dash="-"):
    return dash if x is None else format(x, spec)


def _label(m: dict, short: bool = True) -> str:
    name = m["model"].split("/")[-1] if short else m["model"]
    return f"{name} (TP={m.get('tp', 1)})"


def _plot_model_set(models, outdir: Path, title: str, tag: str) -> list[str]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    files = []

    def fig(kind, xkey, ylabel, ykey, fname, xlabel, logx=False):
        plt.figure(figsize=(6, 4))
        plotted = False
        for m in models:
            rows = [r for r in (m.get(kind) or []) if not r.get("oom") and r.get(ykey) is not None]
            groups: dict = {}
            for r in rows:
                groups.setdefault((r["prompt_len"], r["new_tokens"]) if kind == "batch" else None, []).append(r)
            for shape, g in groups.items():
                suffix = f" {shape[0]}/{shape[1]}" if shape and len(groups) > 1 else ""
                plt.plot([r[xkey] for r in g], [r[ykey] for r in g], marker="o", label=_label(m) + suffix)
                plotted = True
        if plotted:
            if logx:
                plt.xscale("log", base=2)
            plt.xlabel(xlabel); plt.ylabel(ylabel); plt.title(title); plt.grid(alpha=.3)
            plt.legend(fontsize=7); plt.tight_layout()
            plt.savefig(outdir / fname, dpi=130)
            files.append(fname)
        plt.close()

    fig("batch", "batch", "tok/s (łącznie)", "throughput_tok_s", f"{tag}batch_throughput.png",
        "rozmiar batcha", True)
    fig("context", "prompt_len", "TTFT [s]", "ttft_s", f"{tag}context_ttft.png", "długość kontekstu", True)
    fig("context", "prompt_len", "decode tok/s", "decode_tok_s", f"{tag}context_decode.png",
        "długość kontekstu", True)
    fig("context", "prompt_len", "szczytowa pamięć [GB]", "peak_mem_gb", f"{tag}context_mem.png",
        "długość kontekstu", True)
    return files


def write_report(result: dict, outdir: Path) -> Path:
    outdir = Path(outdir)
    g, s, meta = result["gpu"], result["system"], result["meta"]
    L = [f"# Raport wydajności inferencji LLM - {g['name']}", ""]
    L += ["## Środowisko", "",
          f"- **GPU:** {g['name']} x{g.get('count', 1)} (używane: #{g['index']}), "
          f"{g['memory_total_gb']:.1f} GB VRAM, compute capability {g['compute_capability']}",
          f"- **Sterownik / CUDA:** {g['driver']} / {g['cuda_runtime'] or '-'}",
          f"- **Backend:** {meta['backend']} ({meta['dtype']}), data: {meta['timestamp']}",
          f"- **Host:** {s['hostname']} | {s['cpu_cores']} rdzeni CPU | {s['ram_gb']} GB RAM",
          f"- **Pakiety:** " + ", ".join(f"{k} {v}" for k, v in s["packages"].items() if v), ""]
    models = result["models"]
    L += ["## Podsumowanie", "",
          "| Model | TP | Status | Wagi [GB] | Zajęte [GB] | KV [KB/tok] | KV [tok] | Granica kontekstu "
          "| Decode tok/s (b=1) | TTFT [s] | TPOT [ms] | Max batch | Max kontekst |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for m in models:
        lat = m.get("latency") or {}
        kv = m.get("kv_bytes_per_token")
        L.append(f"| {m['model'].split('/')[-1]} | {m.get('tp', 1)} | {m['status']} | {_f(m.get('weights_mem_gb'))} | "
                 f"{_f(m.get('reserved_mem_gb'))} | {_f(kv and kv / 1024)} | {m.get('kv_cache_tokens') or '-'} | "
                 f"{m.get('max_model_len') or '-'} | {_f(lat.get('decode_tok_s'))} | {_f(lat.get('ttft_s'), '.3f')} | "
                 f"{_f(lat.get('tpot_ms'))} | {m.get('max_batch_ok', '-')} | {m.get('max_context_ok', '-')} |")
    if result.get("skipped_models"):
        L += ["", "Pominięte (wagi nie mieszczą się w VRAM): " + ", ".join(result["skipped_models"])]
    th = [m for m in models if m.get("theory")]
    if th:
        L += ["", "## Teoria vs pomiar", "",
              "Teoria: wagi = parametry × bajty; KV-cache = (TP·util·VRAM − wagi) / KV na token (bez aktywacji); "
              "sufit decode = TP·przepustowość pamięci / wagi; MBU = decode(b=1) / sufit.", "",
              "| Model | TP | Wagi teoria [GiB] | KV teoria [tok] | KV vLLM [tok] | Decode b=1 [tok/s] | Sufit [tok/s] | MBU |",
              "|---|---|---|---|---|---|---|---|"]
        for m in th:
            t = m["theory"]
            L.append(f"| {m['model'].split('/')[-1]} | {m['tp']} | {t['weights_gib']:.1f} | "
                     f"{t['max_context_tokens'] or '-'} | {m.get('kv_cache_tokens') or '-'} | "
                     f"{_f((m.get('latency') or {}).get('decode_tok_s'))} | {_f(t['decode_roofline_tok_s'])} | "
                     f"{_f(m.get('mbu') and 100 * m['mbu'], '.0f')}{'%' if m.get('mbu') else ''} |")
    for m in models:
        L += ["", f"## {_label(m, short=False)}", ""]
        if m["status"] != "ok" or m.get("returncode"):
            L += [f"Status: **{m['status']}**, kod wyjścia {m.get('returncode', '-')}", "", "```",
                  str(m.get("error", ""))[-300:], "```", ""]
        if not any(m.get(k) for k in ("latency", "batch", "context")):
            continue
        if m.get("batch") is not None:
            L += ["### Skalowanie batcha", "",
                  "| prompt | wyjście | batch | tok/s | total tok/s | TPOT [ms] | TTFT [s] | peak mem [GB] |",
                  "|---|---|---|---|---|---|---|---|"]
            for r in m["batch"]:
                L.append(f"| {r['prompt_len']} | {r['new_tokens']} | {r['batch']} | OOM | | | | |" if r.get("oom") else
                         f"| {r['prompt_len']} | {r['new_tokens']} | {r['batch']} | {r['throughput_tok_s']:.1f} | "
                         f"{r['total_tok_s']:.1f} | {r['tpot_ms']:.1f} | {r['ttft_s']:.3f} | {_f(r['peak_mem_gb'], '.2f')} |")
        if m.get("context") is not None:
            L += ["", "### Skalowanie kontekstu (batch=1)", "",
                  "| kontekst | TTFT [s] | prefill tok/s | decode tok/s | tok/s (e2e) | peak mem [GB] |",
                  "|---|---|---|---|---|---|"]
            for r in m["context"]:
                L.append(f"| {r['prompt_len']} | OOM | | | | |" if r.get("oom") else
                         f"| {r['prompt_len']} | {r['ttft_s']:.3f} | {r['prefill_tok_s']:.0f} | "
                         f"{r['decode_tok_s']:.1f} | {r['throughput_tok_s']:.1f} | {_f(r['peak_mem_gb'], '.2f')} |")
        if m.get("errors"):
            L += ["", "Błędy: " + "; ".join(f"{k}: {v[:80]}" for k, v in m["errors"].items())]
    plots = _plot_model_set(models, outdir, g["name"], "")
    if plots:
        L += ["", "## Wykresy", ""] + [f"![{p}]({p})" for p in plots]
    path = outdir / "report.md"
    path.write_text("\n".join(L) + "\n", encoding="utf-8")
    return path


def load_results(paths) -> list[dict]:
    out = []
    for p in map(Path, paths):
        f = p / "results.json" if p.is_dir() else p
        if f.exists():
            out.append(json.loads(f.read_text()))
    return out


def literature_rows(results: list[dict], literature: list[dict], bw_table: dict) -> list[str]:
    """Tabela „literatura vs pomiar”: wpis z literatury zestawiony z naszym wierszem o tym samym modelu, TP,
    scenariuszu i kształcie (na dowolnym GPU). Przy batch=1 (decode ograniczony pamięcią) dodatkowo
    porównanie po przeskalowaniu wyniku z literatury przez stosunek przepustowości pamięci GPU."""
    from .theory import gpu_bandwidth_gbs

    L = ["## Literatura vs pomiar", "",
         "| Źródło | Model | Scenariusz | TP | prompt/wyjście | batch | GPU (lit.) | lit. | GPU (nasze) | nasze "
         "| nasze/lit. | nasze/lit. po skalowaniu |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for e in literature:
        for r in results:
            for m in r["models"]:
                if m["model"] != e["model"] or m.get("tp", 1) != e["tp"] or m["status"] != "ok":
                    continue
                for row in m.get(e["scenario"]) or []:
                    if row.get("oom") or (row["prompt_len"], row["new_tokens"], row["batch"]) != \
                            (e["prompt_len"], e["new_tokens"], e["batch"]):
                        continue
                    ours, gname = row[e["metric"]], r["gpu"]["name"]
                    bw_o, bw_l = gpu_bandwidth_gbs(gname, bw_table), gpu_bandwidth_gbs(e["gpu"], bw_table)
                    scaled = ours / (e["value"] * bw_o / bw_l) if e["batch"] == 1 and bw_o and bw_l else None
                    L.append(f"| {e['source']} | {e['model'].split('/')[-1]} | {e['scenario']} | {e['tp']} | "
                             f"{e['prompt_len']}/{e['new_tokens']} | {e['batch']} | {e['gpu']} | {e['value']} | "
                             f"{gname} | {ours:.1f} | {ours / e['value']:.2f} | {_f(scaled, '.2f')} |")
    return L + [""] if len(L) > 3 else []


def write_comparison(results: list[dict], outdir: Path, literature: list[dict] = (),
                     bw_table: dict | None = None) -> Path:
    """Porównanie wielu GPU: dla każdego modelu tabela GPU x metryki + wykresy; na końcu literatura vs pomiar."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    outdir = Path(outdir); outdir.mkdir(parents=True, exist_ok=True)
    by_run: dict[tuple, list] = {}
    for r in results:
        for m in r["models"]:
            if m["status"] == "ok":
                by_run.setdefault((m["model"], m.get("tp", 1)), []).append((r["gpu"], r["meta"]["backend"], m))
    L = ["# Porównanie GPU", "", "GPU: " + ", ".join(f"{r['gpu']['name']} ({r['meta']['backend']})" for r in results), ""]
    for (model, tp), entries in by_run.items():
        title = _label({"model": model, "tp": tp})
        L += [f"## {title}", "", "| GPU | backend | VRAM [GB] | decode tok/s (b=1) | TTFT [s] | max tok/s (batch) "
              "| KV [tok] | max kontekst |", "|---|---|---|---|---|---|---|---|"]
        for g, be, m in entries:
            lat = m.get("latency") or {}
            best = max([r["throughput_tok_s"] for r in m.get("batch") or [] if not r.get("oom")], default=None)
            L.append(f"| {g['name']} | {be} | {g['memory_total_gb']:.0f} | {_f(lat.get('decode_tok_s'))} | "
                     f"{_f(lat.get('ttft_s'), '.3f')} | {_f(best)} | {m.get('kv_cache_tokens') or '-'} | "
                     f"{m.get('max_context_ok')} |")
        L.append("")
        lines = []
        for g, be, m in entries:
            rows = [r for r in m.get("batch") or [] if not r.get("oom")]
            # tylko pierwszy kształt (prompt, wyjście), żeby linie były porównywalne
            rows = [r for r in rows if (r["prompt_len"], r["new_tokens"]) == (rows[0]["prompt_len"], rows[0]["new_tokens"])]
            if rows:
                lines.append((rows, f"{g['name']} ({be})"))
        if lines:
            plt.figure(figsize=(6, 4))
            for rows, label in lines:
                plt.plot([r["batch"] for r in rows], [r["throughput_tok_s"] for r in rows], marker="o", label=label)
            plt.xscale("log", base=2); plt.xlabel("batch"); plt.ylabel("tok/s"); plt.title(title)
            plt.grid(alpha=.3); plt.legend(fontsize=7); plt.tight_layout()
            fn = f"cmp_{model.split('/')[-1]}_tp{tp}.png"; plt.savefig(outdir / fn, dpi=130); plt.close()
            L.append(f"![{title}]({fn})\n")
    L += literature_rows(results, literature, bw_table or {})
    path = outdir / "comparison.md"
    path.write_text("\n".join(L) + "\n", encoding="utf-8")
    return path
