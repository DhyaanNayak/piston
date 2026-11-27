"""Charts from result JSON files."""
from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import fmean

CHARTS = (
    ("throughput_vs_concurrency.png", "Throughput (output tok/s)", lambda s: s["throughput_tok_s"]),
    ("ttft_p50_vs_concurrency.png", "TTFT p50 (s)", lambda s: s["ttft_s"]["p50"]),
)


def collect(paths: list[Path]) -> list[dict]:
    files: list[Path] = []
    for p in map(Path, paths):
        files.extend(sorted(p.glob("*.json")) if p.is_dir() else [p])
    return [json.loads(f.read_text()) for f in files]


def plot_runs(paths: list[Path], out_dir: Path) -> list[Path]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    runs = collect(paths)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for fname, ylabel, getter in CHARTS:
        series: dict[tuple[str, str], dict[int, list[float]]] = defaultdict(lambda: defaultdict(list))
        for r in runs:
            if r["summary"]["n_ok"] == 0:
                continue
            v = getter(r["summary"])
            if v is not None:
                series[(r["engine"], r["model"])][r["concurrency"]].append(v)
        models_per_engine = Counter(engine for engine, _ in series)
        fig, ax = plt.subplots(figsize=(7, 4.5))
        for (engine, model), by_c in sorted(series.items()):
            xs = sorted(by_c)
            label = f"{engine} ({model})" if models_per_engine[engine] > 1 else engine
            ax.plot(xs, [fmean(by_c[x]) for x in xs], marker="o", label=label)
        ax.set_xscale("log", base=2)
        ax.set_xlabel("Concurrency")
        ax.set_ylabel(ylabel)
        ax.grid(True, alpha=0.3)
        if series:
            ax.legend()
        fig.tight_layout()
        path = out_dir / fname
        fig.savefig(path, dpi=120)
        plt.close(fig)
        written.append(path)
    return written
