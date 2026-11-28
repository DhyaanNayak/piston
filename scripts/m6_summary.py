"""Milestone 6 session summary: per workload, engine and concurrency, from results/m6/<workload>/<engine>/*.json.

Usage: python3 scripts/m6_summary.py [results/m6] [~/bench-logs/m6]

tok/s = mean over runs of dyno's summary throughput; spread = (max - min) / mean. TTFT pXX = mean over runs of each
run's percentile, with the scripts/gap_summary.py convention (sorted value at index round(p/100 x (n-1))). Also
checks what makes a run usable: 0 errors, clean tree, one commit, every request at its max_tokens. With a log dir,
adds the median of the server's own `decode_step_ms_mean` and `prefill_ms` (piston engines only).
"""
import glob, json, os, re, statistics as st, sys


def pct(xs, p):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(round(p / 100 * (len(xs) - 1))))]


root = sys.argv[1] if len(sys.argv) > 1 else "results/m6"
logs = os.path.expanduser(sys.argv[2]) if len(sys.argv) > 2 else None
for workload in sorted(os.listdir(root)):
    print(f"\n== {workload}")
    for engine in sorted(os.listdir(f"{root}/{workload}")):
        by = {}
        for f in sorted(glob.glob(f"{root}/{workload}/{engine}/*.json")):
            j = json.load(open(f))
            by.setdefault(j["concurrency"], []).append(j)
        for c, runs in sorted(by.items()):
            tput = [j["summary"]["throughput_tok_s"] for j in runs]
            p50, p90, bad = [], [], []
            for j in runs:
                ok = [r for r in j["requests"] if not r["error"]]
                ttft = [r["t_first"] - r["t_send"] for r in ok]
                p50.append(pct(ttft, 50))
                p90.append(pct(ttft, 90))
                short = sum(r["output_tokens"] != r["max_tokens"] for r in ok)
                if j["summary"]["n_errors"] or j["git_dirty"] or short:
                    bad.append(f"errors={j['summary']['n_errors']} dirty={j['git_dirty']} not_at_max_tokens={short}")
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
            print(line + ("" if not bad else "  !! " + "; ".join(bad)))
