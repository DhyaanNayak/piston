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
    """Load result files. Each run gets `_source`: the path argument it came from (directory or file stem), so
    two result sets of the same engine (e.g. results/piston-m2 vs results/piston-m3) stay separate series."""
    runs = []
    for p in map(Path, paths):
        files = sorted(p.glob("*.json")) if p.is_dir() else [p]
        runs.extend({**json.loads(f.read_text()), "_source": p.name if p.is_dir() else p.stem} for f in files)
    return runs


def _label(r: dict, by_source: bool, models_per_engine: Counter) -> str:
    if by_source:
        return r["_source"]
    return f"{r['engine']} ({r['model']})" if models_per_engine[r["engine"]] > 1 else r["engine"]


def plot_runs(paths: list[Path], out_dir: Path) -> list[Path]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    runs = collect(paths)
    by_source = len(paths) > 1  # several result sets: one series per set, labelled by its directory
    models_per_engine = Counter(e for e, _ in {(r["engine"], r["model"]) for r in runs})
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for fname, ylabel, getter in CHARTS:
        series: dict[str, dict[int, list[float]]] = defaultdict(lambda: defaultdict(list))
        for r in runs:
            if r["summary"]["n_ok"] == 0:
                continue
            v = getter(r["summary"])
            if v is not None:
                series[_label(r, by_source, models_per_engine)][r["concurrency"]].append(v)
        fig, ax = plt.subplots(figsize=(7, 4.5))
        for label, by_c in sorted(series.items()):
            xs = sorted(by_c)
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
    written.append(_plot_rate_vs_position(plt, runs, out_dir, lambda r: _label(r, by_source, models_per_engine)))
    return written


POSITION_WINDOW = 8  # chunks per bin; smooths per-chunk jitter


def rate_by_position(chunk_times: list[float], window: int = POSITION_WINDOW) -> list[tuple[int, float]]:
    """Decode rate (chunks/s) per window of `window` chunks, keyed by the window's first position.

    Uses gaps between consecutive chunks, so time to first token is excluded. A chunk is usually one token;
    engines that merge tokens into one chunk make this an undercount.
    """
    out = []
    for start in range(1, len(chunk_times) - window + 1, window):
        span = chunk_times[start + window - 1] - chunk_times[start - 1]
        if span > 0:
            out.append((start, window / span))
    return out


def _plot_rate_vs_position(plt, runs: list[dict], out_dir: Path, label_of) -> Path:
    """Per-stream decode rate against position in the reply, concurrency-1 runs only."""
    series: dict[str, dict[int, list[float]]] = defaultdict(lambda: defaultdict(list))
    for r in runs:
        if r["concurrency"] != 1:
            continue
        for req in r["requests"]:
            if req.get("error") is None:
                for pos, rate in rate_by_position(req.get("chunk_times") or []):
                    series[label_of(r)][pos].append(rate)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for engine, by_pos in sorted(series.items()):
        xs = sorted(by_pos)
        ax.plot(xs, [fmean(by_pos[x]) for x in xs], marker=".", label=engine)
    ax.set_xlabel("Position in reply (chunk index)")
    ax.set_ylabel("Decode rate (chunks/s), concurrency 1")
    ax.set_ylim(bottom=0)
    ax.grid(True, alpha=0.3)
    if series:
        ax.legend()
    fig.tight_layout()
    path = out_dir / "rate_vs_position.png"
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path
