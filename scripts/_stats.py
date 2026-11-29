"""Shared by the summary and plot scripts: one percentile convention and one result loader.

Every percentile quoted in docs/ uses `pct` (nearest rank: the sorted value at index round(p/100 x (n-1))). dyno's own
JSON `summary` interpolates linearly instead (dyno.metrics.percentile), so the two can differ by a few ms; the docs
quote this one. Plain Python, so `python3 scripts/<name>.py` works without the venv.
"""
import glob
import json
import statistics as st


def pct(xs, p):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(round(p / 100 * (len(xs) - 1))))]


def load_runs(directory):
    """{concurrency: [run JSON, ...]} for every dyno result file in `directory`."""
    by = {}
    for f in sorted(glob.glob(f"{directory}/*.json")):
        j = json.load(open(f))
        by.setdefault(j["concurrency"], []).append(j)
    return dict(sorted(by.items()))


def ttfts(run):
    return [r["t_first"] - r["t_send"] for r in run["requests"] if not r["error"] and r.get("t_first") is not None]


def level_means(directory):
    """{concurrency: {"tps": mean tok/s, "p50": mean of each run's TTFT p50 in ms, "p90": ...}} (mean over runs)."""
    out = {}
    for c, runs in load_runs(directory).items():
        out[c] = {
            "tps": st.mean(j["summary"]["throughput_tok_s"] for j in runs),
            "p50": st.mean(pct(ttfts(j), 50) for j in runs) * 1000,
            "p90": st.mean(pct(ttfts(j), 90) for j in runs) * 1000,
        }
    return out
