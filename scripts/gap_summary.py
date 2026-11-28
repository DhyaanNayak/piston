"""Per-level summary of dyno result dirs: throughput, TTFT p50, inter-chunk gap p50/p99/worst, median per-request worst.

Usage: python3 scripts/gap_summary.py results/<dir> [results/<dir> ...]
"""
import json, sys, glob, statistics as st
def pct(xs, p): xs = sorted(xs); return xs[min(len(xs)-1, int(round(p/100*(len(xs)-1))))]
for d in sys.argv[1:]:
    by = {}
    for f in sorted(glob.glob(f"{d}/*.json")):
        j = json.load(open(f)); by.setdefault(j["concurrency"], []).append(j)
    for c, runs in sorted(by.items()):
        gaps, worst, ttft, tput, commits, dirty, errs = [], [], [], [], set(), set(), 0
        for j in runs:
            commits.add(j["git_commit"][:7]); dirty.add(j["git_dirty"]); tput.append(j["summary"]["throughput_tok_s"])
            errs += j["summary"]["n_errors"]
            for r in j["requests"]:
                ct = r["chunk_times"]
                if r["error"] or not ct or len(ct) < 2: continue
                g = [b - a for a, b in zip(ct, ct[1:])]; gaps += g; worst.append(max(g)); ttft.append(r["t_first"] - r["t_send"])
        print(f"{d} c{c} runs={len(runs)} commit={commits} dirty={dirty} err={errs} tput_mean={st.mean(tput):.1f} "
              f"tput={[round(t,1) for t in tput]} ttft_p50={pct(ttft,50)*1e3:.0f}ms gap_p50={pct(gaps,50)*1e3:.1f} "
              f"p99={pct(gaps,99)*1e3:.1f} worst={max(gaps)*1e3:.1f} med_req_worst={st.median(worst)*1e3:.1f}")
