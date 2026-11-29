"""Two build-plan checks against a running server, through HTTP.

1. Milestone 3: "time to first token scales with prompt length; test with a 50-token and a 1,500-token prompt".
   Sends each prompt alone, REPS times, and reports the median TTFT.
2. Milestone 4: "running streams stall briefly whenever a long prompt is prefilled; measure the worst gap between
   tokens". Starts STREAMS short-prompt streams, waits until all have produced tokens, then sends one long prompt.
   Reports the worst gap between consecutive tokens of the running streams before the long prompt arrived and
   while it was being prefilled (from its send to its first token).

Usage: .venv/bin/python scripts/stall_probe.py --base-url http://127.0.0.1:8000/v1 --model qwen2.5-0.5b [--out f.json]
The long prompt is filler text sized with the model's tokenizer count reported back by the server (usage).
"""
import argparse
import asyncio
import json
import statistics as st
import time

import httpx

from dyno import stream_chat

FILLER = "The quick brown fox jumps over the lazy dog near the river bank at dawn. "  # about 16 tokens
SHORT = "Write a long, detailed essay about the history of bridges. Do not stop early."

ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument("--base-url", required=True)
ap.add_argument("--model", required=True)
ap.add_argument("--streams", type=int, default=8)
ap.add_argument("--reps", type=int, default=5)
ap.add_argument("--long-repeats", type=int, default=92, help="copies of the filler sentence in the long prompt")
ap.add_argument("--out")
args = ap.parse_args()


def user(text):
    return [{"role": "user", "content": text}]


LONG = user(FILLER * args.long_repeats + "Summarise the text above in one sentence.")
T0 = time.perf_counter()


async def one(client, messages, max_tokens):
    return await stream_chat(client, args.base_url, args.model, messages, max_tokens=max_tokens, t0=T0)


def gaps_between(result, lo, hi):
    """Gaps between consecutive chunks of one stream where the later chunk falls in [lo, hi]."""
    ct = result.chunk_times
    return [b - a for a, b in zip(ct, ct[1:]) if lo <= b <= hi]


async def main():
    report = {}
    async with httpx.AsyncClient(timeout=600) as client:
        await one(client, user("Say hello."), 8)  # warm-up
        for name, messages in (("short", user("What is a KV cache?")), ("long", LONG)):
            runs = [await one(client, messages, 16) for _ in range(args.reps)]
            if any(r.error for r in runs):
                raise SystemExit(f"{name} prompt failed: {[r.error for r in runs if r.error]}")
            ttft = [r.t_first - r.t_send for r in runs]
            report[f"ttft_{name}"] = {"prompt_tokens": runs[0].prompt_tokens, "median_ms": st.median(ttft) * 1e3,
                                      "all_ms": [round(t * 1e3, 2) for t in ttft]}
            print(f"TTFT alone, {runs[0].prompt_tokens}-token prompt: median {st.median(ttft) * 1e3:.1f} ms "
                  f"({', '.join(f'{t * 1e3:.1f}' for t in ttft)})")
        before, during, long_ttft = [], [], []
        for rep in range(args.reps):
            streams = [asyncio.create_task(one(client, user(f"{SHORT} Essay number {rep * 100 + i}."), 400))
                       for i in range(args.streams)]
            await asyncio.sleep(1.5)  # every stream is decoding by now
            t_inject = time.perf_counter() - T0
            long = await one(client, LONG, 16)
            results = await asyncio.gather(*streams)
            if long.error or any(r.error for r in results):
                raise SystemExit(f"rep {rep} failed: {long.error} {[r.error for r in results if r.error]}")
            alive = [r for r in results if r.t_last > long.t_first]
            if len(alive) < len(results):
                print(f"  rep {rep}: {len(results) - len(alive)} stream(s) ended before the long prompt's first token")
            b = max(g for r in results for g in gaps_between(r, r.t_first, t_inject))
            d = max((g for r in alive for g in gaps_between(r, t_inject, long.t_first + 0.05)), default=float("nan"))
            before.append(b), during.append(d), long_ttft.append(long.t_first - long.t_send)
            print(f"  rep {rep}: worst gap before {b * 1e3:.1f} ms, while the {long.prompt_tokens}-token prompt "
                  f"prefilled {d * 1e3:.1f} ms; its TTFT {long_ttft[-1] * 1e3:.1f} ms")
        report["stall"] = {"streams": args.streams, "long_prompt_tokens": long.prompt_tokens,
                           "worst_gap_before_ms": [round(x * 1e3, 2) for x in before],
                           "worst_gap_during_ms": [round(x * 1e3, 2) for x in during],
                           "long_ttft_ms": [round(x * 1e3, 2) for x in long_ttft]}
        print(f"worst gap, {args.streams} running streams: before median {st.median(before) * 1e3:.1f} ms, "
              f"during median {st.median(during) * 1e3:.1f} ms, max {max(during) * 1e3:.1f} ms")
    if args.out:
        with open(args.out, "w") as f:
            json.dump(report, f, indent=1)


asyncio.run(main())
