"""M6 chart from results/m6/<workload>/<engine>/*.json: throughput against concurrency for the four engines, both
workloads (mean of 3 runs per point). Needs the `plot` extra.
Usage: uv run --extra plot python scripts/plot_m6.py"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from _stats import level_means

ROOT = Path(__file__).resolve().parent.parent
RES, OUT = ROOT / "results" / "m6", ROOT / "results" / "plots" / "m6"
LEVELS = [1, 4, 16, 32]
ENGINES = [("piston-m6", "piston M6 (CUDA graphs)", "C0"), ("piston-m5", "piston M5 path", "C3"),
           ("llamacpp", "llama.cpp b12823", "C2"), ("vllm", "vLLM 0.34.0", "C4")]
TITLES = {"standard": "Standard workload (prompts about 50 tokens)",
          "shared_prefix": "Shared-prefix workload (prompts about 1073 tokens)"}

OUT.mkdir(parents=True, exist_ok=True)
fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), sharey=True)
for ax, workload in zip(axes, TITLES):
    for engine, label, colour in ENGINES:
        means = level_means(RES / workload / engine)
        ax.plot(LEVELS, [means[c]["tps"] for c in LEVELS], marker="o", color=colour, label=label)
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xticks(LEVELS)
    ax.set_xticklabels(LEVELS)
    ax.set_xlabel("concurrency")
    ax.set_title(TITLES[workload])
    ax.grid(alpha=0.3, which="both")
axes[0].set_ylabel("throughput (tok/s, log)")
axes[0].legend()
fig.suptitle("Qwen2.5-0.5B fp16, 128 output tokens, RTX 5060 (mean of 3 runs, engines interleaved)")
fig.savefig(OUT / "throughput_log.png", dpi=130, bbox_inches="tight")
print(OUT / "throughput_log.png")
