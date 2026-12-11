# How much of a production engine's speed comes from each idea?

piston is an inference engine built in six measured steps on one RTX 5060. Each step adds one idea that production
engines use, and each was benchmarked against the step before it. This write-up says what each idea bought, where
the plan's predictions were wrong, and how far the result is from llama.cpp and vLLM.

## Setup

- **Hardware:** RTX 5060 Laptop GPU, 8 GB, Windows laptop, everything inside WSL2 Ubuntu.
- **Model:** Qwen2.5-0.5B-Instruct at fp16 in every engine (an f16 GGUF for llama.cpp).
- **Workloads:** *standard*, 20 short prompts of about 50 tokens; *shared prefix*, one 1037-token system prompt plus
  20 questions. Every request generates exactly 128 tokens at temperature 0.
- **Harness:** `dyno`, a closed-loop load generator: N clients, each sending its next request when the last one
  finishes. Token counts come from the server's usage chunk, not from counting stream chunks.
- **Metrics:** throughput is all output tokens divided by wall time. TTFT (time to first token) is first content
  chunk minus request sent.
- **Protocol:** engine restarted before every run, 3 runs per level, engines compared only within one session and
  interleaved, clean committed tree. The reasons are in [docs/benchmarking.md](docs/benchmarking.md).
- **Correctness gate:** greedy output must match a reference token for token, or differ only where the top two
  logits are within 0.0625 (an fp16 rounding tie).

Numbers for Milestones 2 to 5 below come from one session (`results/m5/`), and Milestone 6 from another
(`results/m6/`), so each table is internally comparable.

## Milestone 1: the harness, and a baseline that would not hold still

The first three identical sweeps against Ollama differed by up to 119%. Ollama's throughput at a concurrency level
depended on which levels had run before it: concurrency 2 gave about 221 tok/s on a fresh model and about 120 after
a level of 8 or more. Reloading before every level brought the spread under 5%, and that became the rule for every
engine. The mechanism was never found. A day later the same baseline would not reproduce at all (684 tok/s at
concurrency 16 became 499), which is why every later comparison re-runs its baselines in the same session.

## Milestone 2: the naive loop

One request at a time, no cache, the whole sequence re-run for every token: 35.6 tok/s at any concurrency, with TTFT
growing linearly with queue length (about 60 s at concurrency 16).

The plan predicted tokens per second would fall as the reply grows. It did not: 30.7 tok/s at position 1 and 29.7
at position 113. A forward pass took about 26 ms at 50 tokens and at 100, and only grew past about 800. The CPU
needed as long to *issue* the pass as the pass took, so the GPU was waiting on Python. That observation, the engine
is *launch-bound*, explains every later number.

![decode rate by position](results/plots/rate_vs_position.png)

## Milestone 3: KV cache

Prefill once, then decode one token at a time against cached keys and values. The plan called this the largest
speed-up of the project. On short prompts it was +12% (35.6 to 39.7 tok/s), because the per-pass launch cost was
already the whole step. The cache does what it should where length matters: at 3,200 tokens a decode step takes
24.5 ms against 151.8 ms for a naive pass. Measured cache size is 12,552 bytes per token against 12,288 by hand.

This is also where "token-identical" stopped being simple. 4 of 20 prompts diverged from the naive loop's output,
each at a position where the top two logits were 0 to 1 fp16 rounding steps apart. The KV path matches Hugging
Face's cached `generate` exactly, so the gate became two checks: strict identity against a reference doing the same
arithmetic, and a near-tie rule against the golden file.

## Milestone 4: continuous batching

Many requests share one forward pass, and new ones join when a row frees up. Because a step costs the same at batch
1 and batch 16, throughput scales almost linearly:

| Concurrency | 1 | 4 | 16 | 32 |
|---|---|---|---|---|
| M3, serial | 39.7 | 39.0 | 39.3 | n/a |
| M4, batched | 39.9 | 134.0 | 497.8 | 862.1 |

The first version prefilled each newcomer alone, which stalled every running stream: the worst gap between tokens
at concurrency 16 was 494 ms. Prefilling newcomers as one batch cut that to 86 ms and raised throughput 30%.

![M3 vs M4 throughput](results/plots/m3-vs-m4/throughput_vs_concurrency.png)

## Milestone 5: prefix caching, and the first comparison

The keys and values of a shared system prompt are stored once and copied into each request. On the shared-prefix
workload that gave +24% throughput at concurrency 16 and +30% at 32. The median TTFT got *worse* (205 ms against 134
at concurrency 32) while the tail got far better (p90 257 ms against 1535).

A control run later showed where that gain comes from. The cache with newcomers still admitted one per step gives
+4 to 5%; batching full-length prefills without the cache gives +1%; the two together give +20 to 34%. In a
launch-bound engine a forward pass costs about the same for 36 tokens as for 1,073, so shorter prefills save
little. The cache pays off because it makes prefills small enough to run many in one pass.

![prefix cache on and off](results/plots/m5/prefix_on_off.png)

Against the production engines, on the standard workload:

| Concurrency | 1 | 4 | 16 | 32 |
|---|---|---|---|---|
| piston M5 | 38.0 | 131.4 | 490.7 | 870.4 |
| llama.cpp | 136.8 | 294.2 | 439.1 | 494.7 |
| vLLM | 248.8 | 996.9 | 3492.0 | 6110.4 |

piston was 3.6x slower than llama.cpp for one user, level with it at 16, ahead at 32 only because llama.cpp batches
poorly, and 7x behind vLLM everywhere.

## Where the gap came from: one decode step, profiled

| Batch | CPU time to issue the step | Wall time including GPU sync | PyTorch operations |
|---|---|---|---|
| 1 | 23.96 ms | 24.68 ms | 4087 |
| 16 | 24.53 ms | 25.53 ms | 4087 |
| 32 | 23.41 ms | 24.17 ms | 4045 |

Issuing the step is 97% of the step, and the time does not change with batch size. By share of the profiled step:
attention 50% (projections 20%, rotary, cache concatenation and scaled-dot-product 30%), RMSNorm 22%, MLP 12%,
residual adds 8%, everything outside the decoder layers 8%. The arithmetic is nearly free; the cost is telling the
GPU to do it. Issuing one small GPU operation from PyTorch costs 10 to 15 microseconds of CPU on this machine, and
one that launches nothing about 0.6. How many of the 4,087 operations launch a kernel was not counted (the profiler
reports no launch events under WSL2), so the split of the 24 ms between Python, the dispatcher and the launches
themselves is not known.

## Milestone 6: stop paying per launch

This step is outside the original plan, which ruled out writing the forward pass by hand. It was added after
Milestone 5 because the profile pointed at one fix.

A CUDA graph records every kernel a forward pass launches and replays the recording with one launch. A recording is
only valid while every tensor keeps its shape and address, so three things changed together: the Qwen2 forward is
written by hand, the KV cache is preallocated as 32 slots of 2048 tokens, and one graph is recorded per batch size
and attention window (28 at start-up). The decode step fell from 24.7 ms to 5.9 ms.

Two expectations were wrong along the way. A leaner forward with fewer operations barely helped (18 to 20 ms),
because most operations launch nothing. And `torch.compile` reached only 7.1 ms against 4.6 to 4.8 for the
hand-recorded graph.

| Standard workload, tok/s | 1 | 4 | 16 | 32 |
|---|---|---|---|---|
| piston M6 | 163.0 | 609.4 | 2002.7 | 3382.2 |
| piston M5 path, same commit | 39.6 | 130.0 | 484.2 | 874.2 |
| llama.cpp | 130.1 | 278.9 | 425.4 | 489.8 |
| vLLM | 245.8 | 992.1 | 3473.8 | 6025.4 |

![four engines, two workloads](results/plots/m6/throughput_log.png)

- **Against Milestone 5:** 3.9x to 4.7x on the standard workload, 2.7x to 3.9x with the shared prefix.
- **Against llama.cpp:** 1.25x at one user and 6.9x at 32 on the standard workload. With the shared prefix, one user
  is a tie (138.9 against 138.0). llama.cpp ran with near-default flags (`-ngl 99 -np 32 -c 65536 --cache-ram 0`)
  and was not tuned; Ollama's build of it was 30% faster at 32 in the Milestone 5 session, so this is a lower bound
  for llama.cpp, and the one-user lead is close to run-to-run noise.
- **Against vLLM:** the gap went from 7x to 1.5x to 1.8x (standard) and 1.8x to 2.1x (shared prefix).
- **TTFT at one user:** 13 ms on short prompts, the lowest of the four. On the long shared-prefix prompts it is the
  highest (47 ms), because prefix hits and long prompts still prefill without a recording.

## The remaining gap

After the graph, most of the step is memory traffic: each step reads nearly all of the model's 1 GB of weights
once (24 MLPs 2.24 ms, attention projections 0.77 ms, vocabulary projection and argmax 0.9 ms), at about 280 GB/s
against a 448 GB/s peak. That is not a hard floor, as vLLM's faster step shows, but fusing operations no longer
helps. What is left, in measured terms:

- about 1 ms per token at one user between the bare replay (4.6 to 4.8 ms) and the live step (5.88 ms): read-back,
  the per-token hand-off to the HTTP thread, Python;
- about 3 ms per step at concurrency 32 outside the timed step: prefills of newcomers and the HTTP side;
- on long contexts, an attention window that reads all 2048 columns of every slot, about 40% of them unwritten.

vLLM runs at 4.1 ms per token for one user, below piston's bare replay. Which of its design choices buys that was
not measured.

## What is still unexplained

- Why the machine swings about 15% between slow and fast phases within half an hour.
- Why issuing one GPU operation costs 10 to 15 microseconds of CPU here, and how much of that is the launch
  itself. WSL2 is a guess; there is no native-Linux measurement.
- Why Ollama's first baseline does not reproduce, and why llama.cpp gains so little from batching.
- Why `torch.compile` stops at 7.1 ms.

## What I would build next

1. Pipeline the step: launch step N+1 before the host has handled step N.
2. Record the prefix-hit and small-group prefills, and add finer attention windows.
3. Chunked prefill, so a long prompt does not stall running streams.
4. A paged cache instead of fixed slots, which removes the 2048-token request limit.
5. An open-loop load generator in dyno, so latency under load is measured as a real service sees it.

## Checks on the result

Run after Milestone 6 ([docs/findings/plan-checks.md](docs/findings/plan-checks.md)): in fp32 six decode paths,
including Hugging Face `generate` and the hand-written forward with and without its graph replay, produce the same
tokens as the naive loop on all 20 prompts, so the fp16 differences are rounding. The continuous scheduler was not
in that run. Prompt token counts match Ollama on 20 of 20 prompts. A
1,500-token prompt arriving mid-stream stalls the running streams for about 70 ms, one prefill.

Full detail, including every wrong hypothesis and tooling mistake, is in [docs/findings/](docs/findings/); every
number with its command is in [docs/measurements.md](docs/measurements.md).
