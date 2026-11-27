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
    written.append(_plot_rate_vs_position(plt, runs, out_dir))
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


def _plot_rate_vs_position(plt, runs: list[dict], out_dir: Path) -> Path:
    """Per-stream decode rate against position in the reply, concurrency-1 runs only."""
    series: dict[str, dict[int, list[float]]] = defaultdict(lambda: defaultdict(list))
    for r in runs:
        if r["concurrency"] != 1:
            continue
        for req in r["requests"]:
            if req.get("error") is None:
                for pos, rate in rate_by_position(req.get("chunk_times") or []):
                    series[r["engine"]][pos].append(rate)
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
