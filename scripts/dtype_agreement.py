"""Do the decode paths agree with each other in fp32? (Build-plan check for Milestone 4: "re-run in 32-bit to separate
a numeric tie from a logic bug".)

For dyno's 20 prompts, greedy, 128 tokens, at one dtype: the naive loop is the reference; the KV-cache loop, HF
`generate`, static batches of 4 and 16, and the slot engine with and without CUDA graphs are compared with it token
by token. In fp16 several of these differ from the naive loop at near-ties. If those differences are rounding, they
disappear in fp32; if a path had a logic bug, it would still differ.

Usage: .venv/bin/python scripts/dtype_agreement.py [--dtype float32|float16] [--out result.json]
"""
import argparse
import json

import torch

from dyno.load import load_prompts
from piston.batch import generate_static
from piston.model import FastModel
from piston.runner import Runner
from piston.sequence import Sequence
from piston.slots import SlotEngine

ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument("--dtype", choices=("float32", "float16"), default="float32")
ap.add_argument("--out")
args = ap.parse_args()

runner = Runner(dtype=getattr(torch, args.dtype))
prompts = load_prompts(None)
ids = {p["id"]: runner.encode(p["messages"]) for p in prompts}
N = prompts[0]["max_tokens"]


def loop(mode):
    runner.mode = mode
    return {pid: list(runner.generate(Sequence(x, N))) for pid, x in ids.items()}


def hf_generate():
    out = {}
    for pid, x in ids.items():
        got = runner.model.generate(
            torch.tensor([x], device=runner.device), max_new_tokens=N, do_sample=False, repetition_penalty=1.0,
            use_cache=True, pad_token_id=runner.tokenizer.pad_token_id,
        )[0, len(x):].tolist()
        stop = next((i for i, t in enumerate(got) if t in runner.eos_ids), len(got))
        out[pid] = got[:stop]
    return out


def static(batch):
    out, order = {}, list(ids)
    for i in range(0, len(order), batch):
        group = order[i:i + batch]
        seqs = [Sequence(ids[pid], N) for pid in group]
        for _ in generate_static(runner, seqs):
            pass
        out.update({pid: s.output_ids for pid, s in zip(group, seqs)})
    return out


def slots(use_graphs):
    engine = SlotEngine(FastModel(runner.model, 1024), 4, 512, use_graphs=use_graphs)
    if use_graphs:
        engine.warm()
    out = {}
    for pid, x in ids.items():
        engine.reset()
        got = []
        _, summary, keys, values = engine.prefill([x])
        token, length = summary[0, 0].item(), len(x)
        engine.load(0, keys, values, 0, length)
        while token not in runner.eos_ids:
            got.append(token)
            if len(got) >= N:
                break
            _, summary = engine.step([token], [length])
            token, length = summary[0, 0].item(), length + 1
        out[pid] = got
    return out


with torch.inference_mode():
    paths = {
        "naive loop": loop("naive"),
        "kv cache": loop("kv"),
        "hf generate (use_cache=True)": hf_generate(),
        "static batch 4": static(4),
        "static batch 16": static(16),
        "slot engine, no graphs": slots(False),
        "slot engine, cuda graphs": slots(True),
    }

ref = paths["naive loop"]
report = {"dtype": args.dtype, "prompts": len(ids), "max_tokens": N, "reference": "naive loop", "paths": {}}
print(f"dtype {args.dtype}: {len(ids)} prompts, {N} tokens, compared with the naive loop")
for name, got in paths.items():
    diffs = {}
    for pid in ids:
        a, b = got[pid], ref[pid]
        d = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), None if len(a) == len(b) else min(len(a), len(b)))
        if d is not None:
            diffs[pid] = d
    report["paths"][name] = {"diverging_prompts": len(diffs), "first_difference_position": diffs}
    print(f"  {name:30s} {len(diffs):2d} of {len(ids)} prompts differ  {diffs if diffs else ''}")
if args.out:
    with open(args.out, "w") as f:
        json.dump(report, f, indent=1)
