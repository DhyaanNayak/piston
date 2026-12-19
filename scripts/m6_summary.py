"""Milestone 6 session summary: per workload, engine and concurrency, from results/m6/<workload>/<engine>/*.json.

Usage: python3 scripts/m6_summary.py [results/m6] [~/bench-logs/m6]

tok/s = mean over runs of dyno's summary throughput; spread = (max - min) / mean. TTFT pXX = mean over runs of each
run's percentile, with the scripts/_stats.py convention (sorted value at index round(p/100 x (n-1))). Also
checks what makes a run usable: 0 errors, clean tree, one commit, every request at its max_tokens. With a log dir,
adds the median of the server's own `decode_step_ms_mean` and `prefill_ms` (piston engines only).
"""
import glob
import math
import os
import re
import statistics as st
import sys

if __package__:
    from ._stats import load_runs, pct, ttfts
else:
    from _stats import load_runs, pct, ttfts



def validate_group(runs, concurrency, engine):
    if len(runs) != 3:
        raise ValueError(f"expected three repetitions, got {len(runs)}")
    revisions = {run["git_commit"] for run in runs}
    if len(revisions) != 1 or not all(revisions):
        raise ValueError("mixed or missing commit IDs")
    for run in runs:
        requests, summary = run["requests"], run["summary"]
        if run["git_dirty"] is not False or run["engine"] != engine:
            raise ValueError("dirty tree or unexpected engine")
        expected = max(40, 4 * concurrency)
        if len(requests) != expected or summary["n_ok"] != expected or summary["n_errors"]:
            raise ValueError("incomplete or failed run")
        if any(r["error"] or r["t_first"] is None or r["output_tokens"] != 128
               or r["max_tokens"] != 128 for r in requests):
            raise ValueError("failed request or unexpected token count")
        if run["wall_time_s"] <= 0 or not math.isclose(
            summary["throughput_tok_s"], expected * 128 / run["wall_time_s"]
        ):
            raise ValueError("inconsistent throughput")


def checked_groups(root):
    for workload in ("standard", "shared_prefix"):
        for engine in ("piston-m5", "piston-m6", "vllm", "llamacpp"):
            groups = load_runs(os.path.join(root, workload, engine))
            if set(groups) != {1, 4, 16, 32}:
                raise ValueError(f"{workload}/{engine}: expected concurrency 1, 4, 16 and 32")
            for c, runs in groups.items():
                try:
                    validate_group(runs, c, engine)
                except ValueError as exc:
                    raise ValueError(f"{workload}/{engine} c{c}: {exc}") from exc
                yield workload, engine, c, runs


def main():
    root = sys.argv[1] if len(sys.argv) > 1 else "results/m6"
    logs = os.path.expanduser(sys.argv[2]) if len(sys.argv) > 2 else None
    # Validate the entire session before printing even one partial result.
    groups = list(checked_groups(root))
    previous = None
    for workload, engine, c, runs in groups:
        if workload != previous:
            print(f"\n== {workload}")
            previous = workload
        tput = [j["summary"]["throughput_tok_s"] for j in runs]
        p50, p90 = [], []
        for j in runs:
            ttft = ttfts(j)
            p50.append(pct(ttft, 50))
            p90.append(pct(ttft, 90))
        commits = {j["git_commit"][:7] for j in runs}
        line = (
            f"{engine:10s} c{c:<2d} runs={len(runs)} tok/s {st.mean(tput):7.1f} ({100 * (max(tput) - min(tput)) / st.mean(tput):4.1f}% spread; "
            f"{' / '.join(f'{t:.1f}' for t in tput)})  TTFT p50 {1e3 * st.mean(p50):5.0f} ms  p90 {1e3 * st.mean(p90):5.0f} ms  commit {','.join(sorted(commits))}"
        )
        if logs:
            steps, prefills = [], []
            for f in glob.glob(f"{logs}/{workload}/{engine}/round*/server_c{c}_r*.log"):
                for m in re.finditer(r"request done: .*prefill_ms=([\d.]+) decode_step_ms_mean=([\d.]+)", open(f).read()):
                    prefills.append(float(m[1]))
                    steps.append(float(m[2]))
            if steps:
                line += f"  server: step {st.median(steps):.2f} ms, prefill {st.median(prefills):.2f} ms (n={len(steps)})"
        print(line)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, KeyError) as error:
        sys.exit(f"Invalid benchmark session: {error}")
