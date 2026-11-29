"""The three README charts, from the recorded results. Needs the `plot` extra.
Usage: uv run --extra plot python scripts/plot_readme.py

1. engines.png: throughput against concurrency, four engines, standard workload (results/m6, one session).
2. milestones.png: throughput at 16 concurrent requests after each milestone. Milestones 2 to 5 are from the M5
   session (results/m5), Milestone 6 from the M6 session (results/m6); the M5 path measured 490.7 and 484.2 tok/s
   in the two sessions, so the two are comparable.
3. decode_step.png: time for one decode step at batch 1 under each approach, all timed offline with
   torch.cuda.synchronize (docs/measurements.md, "Decode step variants offline"). In the live server the Milestone 6
   step is 5.9 ms.
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from _stats import level_means

ROOT = Path(__file__).resolve().parent.parent
RES, OUT = ROOT / "results", ROOT / "results" / "plots" / "readme"
INK, MUTED, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"
BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"  # categorical slots 1 to 4, fixed order
LEVELS = [1, 4, 16, 32]

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "axes.edgecolor": GRID, "axes.labelcolor": MUTED,
                     "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK, "axes.titlesize": 13,
                     "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.titlepad": 14})


def clean(ax, grid_axis):
    for side in ("top", "right", "left" if grid_axis == "y" else "bottom"):
        ax.spines[side].set_visible(False)
    ax.grid(axis=grid_axis, color=GRID, linewidth=1)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)


OUT.mkdir(parents=True, exist_ok=True)

# 1. engines
fig, ax = plt.subplots(figsize=(8.6, 4.8))
series = [("vllm", "vLLM 0.34.0", YELLOW), ("piston-m6", "piston (Milestone 6)", BLUE),
          ("piston-m5", "piston (Milestone 5)", ORANGE), ("llamacpp", "llama.cpp b12823", AQUA)]
for engine, label, colour in series:
    means = level_means(RES / "m6" / "standard" / engine)
    ys = [means[c]["tps"] for c in LEVELS]
    ax.plot(LEVELS, ys, color=colour, linewidth=2.6 if engine == "piston-m6" else 2, marker="o", markersize=7,
            markeredgecolor="white", markeredgewidth=1.5, label=label)
    ax.annotate(f"{label}  {ys[-1]:,.0f}", (LEVELS[-1], ys[-1]), xytext=(10, 0), textcoords="offset points",
                va="center", color=INK, fontsize=10.5)
ax.set_xscale("log", base=2)
ax.set_yscale("log")
ax.set_xticks(LEVELS)
ax.set_xticklabels(LEVELS)
ax.set_yticks([50, 100, 200, 500, 1000, 2000, 5000])
ax.set_yticklabels(["50", "100", "200", "500", "1,000", "2,000", "5,000"])
ax.minorticks_off()
ax.set_xlim(0.9, 34)
ax.set_xlabel("concurrent requests")
ax.set_title("Throughput, tokens per second (log scale)")
clean(ax, "y")
fig.subplots_adjust(right=0.70)
fig.savefig(OUT / "engines.png", dpi=150, bbox_inches="tight", facecolor="white")

# 2. milestones at concurrency 16
bars = [("2  Naive loop", RES / "m5" / "m2-naive-std"), ("3  KV cache", RES / "m5" / "m3-cached-std"),
        ("4  Continuous batching", RES / "m5" / "m4-batched-std"), ("5  Prefix cache", RES / "m5" / "m5-std"),
        ("6  CUDA-graph replay", RES / "m6" / "standard" / "piston-m6")]
names = [n for n, _ in bars]
values = [level_means(d)[16]["tps"] for _, d in bars]
fig, ax = plt.subplots(figsize=(8.6, 3.4))
ax.barh(names[::-1], values[::-1], height=0.5, color=BLUE)
for y, v in zip(names[::-1], values[::-1]):
    ax.text(v + 25, y, f"{v:,.0f}", va="center", color=INK)
ax.set_xlim(0, max(values) * 1.12)
ax.set_xlabel("tokens per second")
ax.set_title("Throughput at 16 concurrent requests, after each milestone")
clean(ax, "x")
fig.savefig(OUT / "milestones.png", dpi=150, bbox_inches="tight", facecolor="white")

# 3. one decode step, batch 1 (ms). Sources: docs/measurements.md rows of 2026-11-28.
steps = [("Hugging Face forward (Milestone 5)", 24.0, "24 ms"),
         ("Hand-written forward, fewer operations", 19.0, "18 to 20 ms"),
         ("torch.compile", 7.1, "7.1 ms"),
         ("Hand-recorded CUDA graph (Milestone 6)", 4.7, "4.6 to 4.8 ms")]
fig, ax = plt.subplots(figsize=(8.6, 2.9))
labels = [s[0] for s in steps][::-1]
ax.barh(labels, [s[1] for s in steps][::-1], height=0.5, color=BLUE)
for (label, v, text) in steps:
    ax.text(v + 0.35, label, text, va="center", color=INK)
ax.set_xlim(0, 28.5)
ax.set_xlabel("milliseconds per decode step, one request, timed offline")
ax.set_title("What one decode step costs")
clean(ax, "x")
fig.savefig(OUT / "decode_step.png", dpi=150, bbox_inches="tight", facecolor="white")
for f in sorted(OUT.glob("*.png")):
    print(f)
