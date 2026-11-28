"""M5 charts from results/m5/<stage>/*.json (mean of runs per level). Needs the `plot` extra.
Usage: uv run --extra plot python scripts/plot_m5.py"""
import json
import statistics as st
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
RES, OUT = ROOT / "results" / "m5", ROOT / "results" / "plots" / "m5"
LEVELS = [1, 4, 16, 32]


def pct(vals, p):  # same convention as scripts/gap_summary.py: index round(p/100 * (n-1))
    s = sorted(vals)
    return s[min(len(s) - 1, int(round(p / 100 * (len(s) - 1))))]


def load(stage):
    """{concurrency: {"tps": mean tok/s, "p50": mean of run TTFT p50, "p90": ...}} (mean over runs)."""
    runs = {}
    for f in sorted((RES / stage).glob("*.json")):
        d = json.load(open(f))
        ttft = [r["t_first"] - r["t_send"] for r in d["requests"] if r.get("t_first") is not None]
        runs.setdefault(d["concurrency"], []).append(
            (d["summary"]["throughput_tok_s"], pct(ttft, 50) * 1000, pct(ttft, 90) * 1000))
    return {c: dict(zip(("tps", "p50", "p90"), (st.mean(x) for x in zip(*v)))) for c, v in runs.items()}


def series(stage, key):
    d = load(stage)
    cs = [c for c in LEVELS if c in d]
    return cs, [d[c][key] for c in cs]


def style(ax, ylabel, title, log=False):
    ax.set_xscale("log", base=2)
    ax.set_xticks(LEVELS)
    ax.set_xticklabels(LEVELS)
    if log:
        ax.set_yscale("log")
    ax.set_xlabel("concurrency")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(alpha=0.3, which="both")
    ax.legend()


OUT.mkdir(parents=True, exist_ok=True)

ENG = [("m2-naive-std", "piston M2 naive"), ("m3-cached-std", "piston M3 KV cache"),
       ("m4-batched-std", "piston M4 batching"), ("m5-std", "piston M5"),
       ("llamacpp-std", "llama.cpp b12823"), ("vllm-std", "vLLM 0.34.0")]
fig, ax = plt.subplots(figsize=(8, 5))
for stage, label in ENG:
    cs, ys = series(stage, "tps")
    ax.plot(cs, ys, marker="o", label=label)
style(ax, "throughput (tok/s, log)", "Standard workload, 128 output tokens (mean of 3 runs)", log=True)
fig.savefig(OUT / "throughput_log.png", dpi=130, bbox_inches="tight")

SP = [("m5-sp-on", "piston prefix cache on", "C0"), ("m5-sp-off", "piston prefix cache off", "C3"),
      ("llamacpp-sp", "llama.cpp", "C2"), ("vllm-sp", "vLLM", "C4")]
fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)
for ax, key, name in zip(axes, ("p50", "p90"), ("p50", "p90")):
    for stage, label, col in SP:
        cs, ys = series(stage, key)
        ax.plot(cs, ys, marker="o", color=col, label=label)
    style(ax, "TTFT (ms, log)", f"Shared-prefix workload: TTFT {name}", log=True)
fig.savefig(OUT / "shared_prefix_ttft.png", dpi=130, bbox_inches="tight")

fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
for stage, label, col in SP[:2]:
    cs, ys = series(stage, "tps")
    axes[0].plot(cs, ys, marker="o", color=col, label=label)
    for key, ls in (("p50", "-"), ("p90", "--")):
        cs, ys = series(stage, key)
        axes[1].plot(cs, ys, marker="o", color=col, ls=ls, label=f"{label} {key}")
style(axes[0], "throughput (tok/s)", "piston, shared prefix: throughput")
style(axes[1], "TTFT (ms, log)", "piston, shared prefix: TTFT p50 and p90", log=True)
fig.savefig(OUT / "prefix_on_off.png", dpi=130, bbox_inches="tight")
for f in sorted(OUT.glob("*.png")):
    print(f)
for stage in ("m5-sp-on", "m5-sp-off"):
    print(stage, {c: {k: round(v, 1) for k, v in x.items()} for c, x in load(stage).items()})
