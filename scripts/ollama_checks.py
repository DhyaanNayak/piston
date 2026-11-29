"""Two build-plan checks that need Ollama running the same model (qwen2.5:0.5b-instruct-fp16).

1. Milestone 2, step 2: "getting the chat template wrong gives plausible but degraded answers, so compare one reply
   against Ollama running the same model". For dyno's 20 prompts, greedy: are the prompt token counts equal (the
   template renders to the same number of tokens), and how far do the replies agree word for word? Replies need
   not be identical to the end: the two engines round differently and split at near-ties (docs/benchmarking.md).
2. Milestone 1, exit check: "tokens per second at concurrency 1 should roughly match what the engine prints in its
   own logs". With --dyno-result <file>, compares dyno's per-stream tok/s for an Ollama run with Ollama's own
   eval_count / eval_duration over the same prompts (native /api/chat, non-streaming).

Usage: .venv/bin/python scripts/ollama_checks.py [--piston http://127.0.0.1:8000/v1] [--dyno-result run.json] [--out f.json]
"""
import argparse
import json
import statistics as st

import httpx

from dyno.load import load_prompts

ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument("--piston", help="piston base URL; omit to skip the template check")
ap.add_argument("--ollama", default="http://127.0.0.1:11434")
ap.add_argument("--ollama-model", default="qwen2.5:0.5b-instruct-fp16")
ap.add_argument("--dyno-result", help="a dyno result JSON of a concurrency-1 run against Ollama")
ap.add_argument("--out")
args = ap.parse_args()
prompts = load_prompts(None)
report = {}


def chat(client, base, model, p):
    r = client.post(f"{base}/chat/completions", json={
        "model": model, "messages": p["messages"], "max_tokens": p["max_tokens"], "temperature": 0, "seed": 0})
    r.raise_for_status()
    j = r.json()
    return j["usage"]["prompt_tokens"], j["choices"][0]["message"]["content"]


with httpx.Client(timeout=600) as client:
    if args.piston:
        rows, same_count, same_text, shared_words = [], 0, 0, []
        for p in prompts:
            pn, pt = chat(client, args.piston, "qwen2.5-0.5b", p)
            on, ot = chat(client, f"{args.ollama}/v1", args.ollama_model, p)
            pw, ow = pt.split(), ot.split()
            common = next((i for i, (a, b) in enumerate(zip(pw, ow)) if a != b), min(len(pw), len(ow)))
            same_count += pn == on
            same_text += pt.strip() == ot.strip()
            shared_words.append(common)
            rows.append({"id": p["id"], "piston_prompt_tokens": pn, "ollama_prompt_tokens": on,
                         "identical_reply": pt.strip() == ot.strip(), "shared_leading_words": common,
                         "piston_words": len(pw), "ollama_words": len(ow)})
            print(f"{p['id']}: prompt tokens piston {pn} / ollama {on}; replies share the first {common} words "
                  f"(piston {len(pw)}, ollama {len(ow)})")
        report["template"] = {"prompts": len(prompts), "same_prompt_token_count": same_count,
                              "identical_replies": same_text, "median_shared_leading_words": st.median(shared_words),
                              "min_shared_leading_words": min(shared_words), "rows": rows}
        print(f"template check: {same_count} of {len(prompts)} prompts have equal prompt token counts; {same_text} "
              f"replies identical; shared leading words median {st.median(shared_words)}, min {min(shared_words)}")
    if args.dyno_result:
        run = json.load(open(args.dyno_result))
        dyno_rate = run["summary"]["stream_tok_s"]
        tokens = duration_ns = 0
        for p in prompts:
            j = client.post(f"{args.ollama}/api/chat", json={
                "model": args.ollama_model, "messages": p["messages"], "stream": False,
                "options": {"temperature": 0, "num_predict": p["max_tokens"]}}).json()
            tokens += j["eval_count"]
            duration_ns += j["eval_duration"]
        own = tokens / (duration_ns / 1e9)
        report["harness_cross_check"] = {"dyno_stream_tok_s": dyno_rate, "ollama_eval_tok_s": own,
                                         "dyno_git_commit": run["git_commit"], "dyno_git_dirty": run["git_dirty"]}
        print(f"harness cross-check: dyno per-stream tok/s {dyno_rate}; Ollama eval_count/eval_duration {own:.1f} tok/s")
if args.out:
    with open(args.out, "w") as f:
        json.dump(report, f, indent=1)
