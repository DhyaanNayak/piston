"""Where one decode step of the continuous scheduler spends its time (Milestone 5 breakdown).

Run: PYTHONPATH=src .venv/bin/python scripts/profile_decode_step.py [--steps 30] [--warmup 10] [--out r.json]

WSL2 limits: torch.profiler has no CUPTI here, so GPU time and kernel launches read 0; only its CPU-side op times
are valid, and aten op count stands in for launches. GPU time comes from synchronize()+perf_counter (and cuda
Events, reported beside it as a cross-check). Profiler CPU times are inflated by profiling overhead (see `prof_ms`).

Same code path in every number: piston.batch.decode_batch + choose_tokens (what scheduler._step calls) on a batch
from prefill_batch/left_pad. Per scenario: (1) manual loop, timing decode_batch issue (call returns, GPU not
drained), forward wall (after sync), choose_tokens, event_ms; (2) the real scheduler._step on a twin batch, so
step_ms - (forward + choose) is the scheduler's own overhead (emit/post/evict, no HTTP); (3) one profiled step.
"""
import argparse, asyncio, json, statistics as st, time
import torch
from torch.profiler import ProfilerActivity, profile, record_function
from piston import scheduler
from piston.batch import choose_tokens, decode_batch, left_pad, prefill_batch
from piston.jobs import Job
from piston.runner import Runner
from piston.sequence import Sequence

CTX, SCENARIOS = 1100, (1, 16, 32)


def sync_now():
    torch.cuda.synchronize()
    return time.perf_counter()


def make_batch(runner, B):
    g = torch.Generator().manual_seed(0)
    prompts = [torch.randint(1000, 20000, (CTX,), generator=g).tolist() for _ in range(B)]
    ids, mask = left_pad(prompts, runner.tokenizer.pad_token_id, runner.device)
    with torch.inference_mode():
        logits, cache = prefill_batch(runner, ids, mask)
    seqs = [Sequence(prompt_ids=p, max_tokens=10**6) for p in prompts]
    first = choose_tokens(logits, seqs, [None] * B)
    for s, t in zip(seqs, first):
        s.output_ids.append(t)
    return seqs, mask, cache


def run_manual(runner, seqs, mask, cache, n, warm):
    rows, cache_ev = [], []
    for i in range(warm + n):
        toks = [s.output_ids[-1] for s in seqs]
        t0 = sync_now()
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        e0.record()
        logits, mask = decode_batch(runner, toks, mask, cache)
        t1 = time.perf_counter()  # call returned: CPU issue done, GPU maybe still working
        e1.record()
        t2 = sync_now()
        out = choose_tokens(logits, seqs, [None] * len(seqs))
        t3 = time.perf_counter()
        for s, t in zip(seqs, out):
            s.output_ids.append(t)
        if i >= warm:
            rows.append(dict(issue=t1 - t0, fwd_wall=t2 - t0, choose=t3 - t2, event=e0.elapsed_time(e1) / 1e3))
    return {k: st.mean(r[k] for r in rows) * 1e3 for k in rows[0]}


def run_scheduler_step(runner, seqs, mask, cache, n, warm):
    loop = asyncio.new_event_loop()  # never run: post() just queues callbacks
    rows = [scheduler._Row(Job(s.prompt_ids, s.max_tokens, loop, asyncio.Queue()), s, None) for s in seqs]
    batch = scheduler._Batch(rows, cache, mask)
    times = []
    for i in range(warm + n):
        t0 = sync_now()
        with torch.inference_mode():
            batch = scheduler._step(runner, batch)
        t1 = sync_now()
        if i >= warm:
            times.append(t1 - t0)
    loop.close()
    return st.mean(times) * 1e3


def profile_one_step(runner, seqs, mask, cache):
    model, handles, ctxs = runner.model, [], {}
    def pre(label):
        def f(m, a, kw=None):
            ctxs.setdefault(id(m), []).append(record_function(label).__enter__())
        return f
    def post(m, a, kw=None, out=None):
        ctxs[id(m)].pop().__exit__(None, None, None)
    for name, m in model.named_modules():
        leaf = name.split(".")[-1]
        label = {"embed_tokens": "embed", "rotary_emb": "rotary", "lm_head": "lm_head", "self_attn": "attn", "mlp": "mlp",
                 "q_proj": "attn_proj", "k_proj": "attn_proj", "v_proj": "attn_proj", "o_proj": "attn_proj",
                 "input_layernorm": "layer_norm", "post_attention_layernorm": "layer_norm"}.get(leaf)
        if name == "model.norm": label = "final_norm"
        elif name == "model.layers.0" or leaf.isdigit() and name.startswith("model.layers"): label = "layer"
        elif name == "model": label = "model_forward"
        if label:
            handles += [m.register_forward_pre_hook(pre(label)), m.register_forward_hook(post)]
    toks = [s.output_ids[-1] for s in seqs]
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CPU]) as p:
        t0 = time.perf_counter()
        with record_function("step"), record_function("decode_batch"):
            logits, mask = decode_batch(runner, toks, mask, cache)
        with record_function("sampling"):
            choose_tokens(logits, seqs, [None] * len(seqs))
        prof_ms = (time.perf_counter() - t0) * 1e3
    for h in handles:
        h.remove()  # else the next scenario nests duplicate labels
    ev = {e.key: e for e in p.key_averages()}
    ms = lambda k: ev[k].cpu_time_total / 1e3 if k in ev else 0.0
    step = ms("step")
    parts = {k: ms(k) for k in ("embed", "rotary", "layer", "final_norm", "lm_head", "sampling")}
    layer_in = {k: ms(k) for k in ("attn", "attn_proj", "mlp", "layer_norm")}
    parts["bookkeeping(mask/pos/ids in decode_batch)"] = ms("decode_batch") - ms("model_forward")
    parts["python/other (unlabelled)"] = step - sum(parts.values())
    inside = dict(layer_in, attn_other_rotary_cache_sdpa=layer_in["attn"] - layer_in["attn_proj"],
                  layer_residual=parts["layer"] - layer_in["attn"] - layer_in["mlp"] - layer_in["layer_norm"])
    aten = {k: e for k, e in ev.items() if k.startswith("aten::")}
    n_aten = sum(e.count for e in aten.values())
    n_launch = sum(e.count for k, e in ev.items() if "LaunchKernel" in k)
    top = sorted(aten.values(), key=lambda e: -e.self_cpu_time_total)[:8]
    return dict(prof_step_ms=step, prof_wall_ms=prof_ms, parts_ms=parts, inside_layers_ms=inside, aten_ops=n_aten,
                launch_events=n_launch, top_self_cpu=[(e.key, e.count, e.self_cpu_time_total / 1e3) for e in top])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--out")
    a = ap.parse_args()
    runner = Runner()
    runner.eos_ids = set()  # random prompts: never let a row finish mid-measurement
    res = {}
    with torch.inference_mode():
        for B in SCENARIOS:
            r = run_manual(runner, *make_batch(runner, B), a.steps, a.warmup)
            r["scheduler_step_ms"] = run_scheduler_step(runner, *make_batch(runner, B), a.steps, a.warmup)
            r["scheduler_overhead_ms"] = r["scheduler_step_ms"] - r["fwd_wall"] - r["choose"]
            r["profile"] = pr = profile_one_step(runner, *make_batch(runner, B))
            r["us_cpu_per_aten_op"] = r["issue"] * 1e3 / pr["aten_ops"]
            res[B] = r
            print(f"\n== B={B} ctx~{CTX} steps={a.steps} (ms) ==")
            print(f"decode_batch issue {r['issue']:.2f} | forward wall {r['fwd_wall']:.2f} | cuda-Event {r['event']:.2f} | "
                  f"choose_tokens {r['choose']:.2f} | scheduler._step {r['scheduler_step_ms']:.2f} "
                  f"(overhead beyond fwd+choose {r['scheduler_overhead_ms']:.2f})")
            print(f"profiled step {pr['prof_step_ms']:.2f} ms (profiler-inflated); aten ops {pr['aten_ops']}, "
                  f"launch events {pr['launch_events']} (0 = no CUPTI); {r['us_cpu_per_aten_op']:.1f} us issue-CPU/aten op")
            for k, v in {**pr["parts_ms"], **{"  in-layer " + k: v for k, v in pr["inside_layers_ms"].items()}}.items():
                print(f"  {k:48s}{v:8.2f} ms {100 * v / pr['prof_step_ms']:5.1f}%")
            print("  top self-CPU aten:", "; ".join(f"{k} x{c} {t:.2f}ms" for k, c, t in pr["top_self_cpu"]))
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)


main()
