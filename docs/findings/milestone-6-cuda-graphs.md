# Milestone 6 findings: a hand-written forward, a slot cache and CUDA-graph replay

Date: 2026-11-28 (research and build in the afternoon, recorded benchmark session 21:08 to 22:59). Model:
`Qwen/Qwen2.5-0.5B-Instruct`, float16 in every engine. RTX 5060 Laptop (8 GB), WSL2. Engine code: commit df75782
(branch `m6-cuda-graphs`). Numbers: `docs/measurements.md`; raw JSON in `results/m6/<workload>/<engine>/`; summary
from `python3 scripts/m6_summary.py results/m6 ~/bench-logs/m6`.

Each finding says what was expected, what happened, the cause, the fix, and the concept behind it. Sections marked
*hypothesis* were not tested.

## Goal

M5 ended with piston 3.5x slower than llama.cpp for a single user and about 7x slower than vLLM at every load. The
goal of M6 was to make piston faster at low concurrency (one to four users), where batching cannot hide the cost of
a decode step. A *decode step* is one pass through the model that produces one new token for every active request.

## Setup

- **Engines, all run from commit df75782.** *piston M6*: `piston` with its new default `--scheduler graph`.
  *piston M5*: the same commit with `--scheduler continuous`, which is the M5 code path unchanged (so the comparison
  is one commit, two schedulers, same session). llama.cpp b12823: `llama-server -ngl 99 -np 32 -c 65536
  --cache-ram 0`. vLLM 0.34.0: `vllm serve --dtype float16 --gpu-memory-utilization 0.35 --max-model-len 4096`.
- **Workloads.** *standard*: 20 short prompts (about 50 tokens). *shared_prefix*: one 1037-token system prompt plus
  20 questions (whole prompts about 1073 tokens). Same files as M5.
- **Protocol.** Closed-loop dyno, `max_tokens` 128, 3 warm-up requests, concurrency 1/4/16/32, engine restarted
  before every run, one engine on the GPU at a time. Three rounds per workload; inside a round the four engines run
  one after the other (piston M6, piston M5, llama.cpp, vLLM), so every engine sees the machine's slow and fast
  phases alike. 96 runs: all 0 errors, `git_dirty: false`, one commit, every request exactly 128 tokens.
- **Metrics.** As in M5. tok/s = dyno's summary throughput, mean of 3 runs. Spread = (max - min) / mean. TTFT (time
  to first token) pXX = mean over the 3 runs of each run's percentile (sorted value at index round(p/100 x (n-1))).

## Summary

Standard workload, tok/s (spread), with TTFT p50 / p90 in ms:

| Engine | c1 | c4 | c16 | c32 |
|---|---|---|---|---|
| piston M6 (graph) | 163.0 (4.1%), 13 / 15 | 609.4 (5.4%), 40 / 51 | 2002.7 (10.3%), 76 / 94 | 3382.2 (8.3%), 106 / 149 |
| piston M5 (continuous) | 39.6 (3.9%), 30 / 36 | 130.0 (14.7%), 72 / 95 | 484.2 (18.6%), 123 / 129 | 874.2 (10.3%), 165 / 197 |
| llama.cpp b12823 | 130.1 (11.3%), 21 / 25 | 278.9 (9.0%), 47 / 177 | 425.4 (6.2%), 115 / 682 | 489.8 (3.7%), 164 / 489 |
| vLLM 0.34.0 | 245.8 (2.5%), 16 / 19 | 992.1 (0.3%), 25 / 30 | 3473.8 (1.5%), 49 / 63 | 6025.4 (1.0%), 69 / 121 |

Shared-prefix workload, same layout:

| Engine | c1 | c4 | c16 | c32 |
|---|---|---|---|---|
| piston M6 (graph) | 138.9 (13.8%), 47 / 54 | 503.8 (13.4%), 68 / 77 | 1516.0 (3.0%), 113 / 147 | 2335.9 (4.2%), 136 / 201 |
| piston M5 (continuous) | 38.2 (5.9%), 41 / 48 | 130.3 (17.0%), 104 / 114 | 481.1 (10.6%), 149 / 161 | 866.0 (7.6%), 193 / 275 |
| llama.cpp b12823 | 138.0 (17.9%), 26 / 31 | 293.1 (9.3%), 93 / 243 | 454.1 (15.3%), 110 / 188 | 501.3 (14.6%), 176 / 394 |
| vLLM 0.34.0 | 245.7 (0.4%), 19 / 22 | 906.8 (14.6%), 32 / 38 | 2903.0 (8.3%), 61 / 81 | 4842.3 (5.7%), 77 / 149 |

- **M6 against M5 (same commit, same session):** 4.1x / 4.7x / 4.1x / 3.9x on the standard workload at c1/4/16/32,
  3.6x / 3.9x / 3.2x / 2.7x with the shared prefix. The server's own decode step fell from 24.7 ms to 5.9 ms at c1.
- **Against llama.cpp:** piston is now ahead at every level on the standard workload: 1.25x at c1, 2.2x at c4, 4.7x
  at c16, 6.9x at c32. With the shared prefix c1 is a tie (138.9 vs 138.0, inside both spreads); above that piston
  leads 1.7x to 4.7x.
- **Against vLLM:** the gap shrank from about 7x to 1.5x / 1.6x / 1.7x / 1.8x (standard) and 1.8x to 2.1x (shared
  prefix). vLLM is still faster everywhere.
- **TTFT:** 13 ms at c1 on short prompts, the lowest of the four engines (vLLM 16, llama.cpp 21, M5 30). On the
  long shared-prefix prompts M6 is the slowest at c1 (47 ms; M5 41, llama.cpp 26, vLLM 19): finding F.

## What was built

Three new files; the M5 path is untouched and still selectable.

- `src/piston/model.py`, `FastModel`: the Qwen2 forward pass written by hand over the Hugging Face weights (shared,
  not copied). `decode_step` reads and writes a preallocated key/value cache in place and attends over a fixed
  window of it, masking the columns a row has not reached yet. `prefill` runs a prompt and returns its keys and
  values.
- `src/piston/slots.py`, `SlotEngine`: the cache and the graphs. A **slot** is one row of a cache allocated once at
  start-up: `--max-batch` rows of `--max-cache-tokens / --max-batch` tokens (32 x 2048 by default, about 768 MiB
  at 12,288 bytes per token). A request owns one slot from prefill to its last token. This is llama.cpp's design
  (`-c 65536 -np 32`).
- `src/piston/graph_scheduler.py`: admission, the step loop and failure handling around the engine. Active rows
  are kept in slots 0..B-1; when a row finishes, the highest row is copied into its place.

A **CUDA graph** is a recording of every GPU kernel one forward pass launches. A *kernel* is one GPU function call
(one matrix multiply, one add). Replaying the recording costs the CPU one launch instead of about a thousand. A
recording is valid only while every tensor keeps its shape and its memory address, which is why the cache had to
become fixed-size, and why there is one recording per **bucket**:

- decode: batch size (1, 2, 4, 8, 16, 32) x attention window (256, 512, 1024, 2048 columns). The engine picks the
  smallest batch bucket that holds the active rows (spare rows decode a dummy token in a free slot) and the
  smallest window that covers the longest row.
- prefill: one prompt padded to 32, 64, 128 or 256 tokens. Longer prompts, groups of prompts and prefix-cache hits
  run without a recording.

All 28 recordings are made at start-up (about 6.5 s). The token choice (argmax) and the non-finite check are part
of the recording, so a greedy step reads back one small tensor.

**Golden checks** (new policy for M6, since the forward is no longer HF's): (1) strict: the graph path is
token-identical to the same hand-written forward run without graphs; (2) against `tests/golden/m2_greedy.json`, a
mismatch passes only at a near-tie (top-2 logit margin <= 0.0625). The hand-written forward orders the attention
arithmetic differently from HF, so fp16 rounding differs and bit-identity with HF is not expected. Both checks pass.

## Findings

### A. Wrong hypothesis: "fewer operations" does not make the step faster. Kernel launches do

**Expected.** M5 finding F measured 4045 PyTorch operations per step at "5.8 us each" and concluded the step is
*launch-bound* (the CPU issues work more slowly than the GPU finishes it). The obvious fix: write a lean forward
with far fewer operations than the HF model.

**Happened.** A lean hand-written forward took 18 to 20 ms, against 24 ms for HF. Barely faster.

**Cause.** The cost is not per operation. Measured one at a time (`scripts/kernel_launch_cost.py`): an operation
that launches no kernel (a view, a reshape) costs about 0.6 us; one that launches a kernel costs the CPU 10 to 15
us on this machine. M5's 5.8 us was an average over mostly-free operations. The lean forward removed the free ones
and kept the roughly one thousand launches the maths needs, so little changed.

**Fix.** Stop paying per launch: record the step as a CUDA graph and replay it. The replayed step takes 4.6 to
4.8 ms at batch 1.

**Concept.** A launch-bound workload is priced in launches, not in operations or in arithmetic. *Hypothesis,
untested:* WSL2's GPU passthrough makes a launch dearer here than on native Linux.

**Correction, 2026-12-11.** `scripts/kernel_launch_cost.py` times a whole PyTorch call (Python, dispatcher and
launch together), so 10 to 15 us is the CPU cost of issuing one small GPU operation, not of a raw CUDA launch, and
it cannot be compared with launch figures quoted for native Linux. The number of launches in a step was never
counted (`launch_events` is 0 in `results/m5/profile_decode_step.json`), so "about a thousand launches" is an
estimate and does not by itself account for the 24 ms.

### B. `torch.compile` was worse than a hand-recorded graph

**Expected.** `torch.compile` (PyTorch's compiler, which can also fuse operations and use CUDA graphs with
`mode="reduce-overhead"`) would do all of this automatically.

**Happened.** 7.1 ms per step in both the default and reduce-overhead modes, with about 20 s of warm-up, against
4.6 to 4.8 ms for the hand-recorded graph. It was not used.

**Cause.** Not investigated. The compiled step still carries per-call guard checks and its own cache handling.

### C. After the graph, the step is bound by memory bandwidth, so fusing things no longer helps

**Expected.** Once launches are free, the next gains come from fusing small operations (RMSNorm, the q/k/v
projections into one matrix, gate and up projections into one).

**Happened.** Fusing RMSNorm saved 0.25 ms. Fused q/k/v and gate/up weights gave no gain (and would have copied
about 470 MB of weights). Uploading the step's inputs through pinned memory was no faster than the plain copy
(66 us).

**Cause.** The replayed step's time is in reading the weights: the 24 MLPs take 2.24 ms, the attention
projections 0.77 ms, the vocabulary projection plus argmax 0.9 ms. Every step reads nearly all of the model's
roughly 1 GB of weights once, and the measured rate (about 280 GB/s) is what the GPU's memory delivers. Batch 32
costs 5.5 ms against 4.65 ms at batch 4 because the weights are read once whatever the batch size.

**Concept.** *Memory-bandwidth-bound*: the limit is how fast bytes move from GPU memory to the arithmetic units,
not how fast the arithmetic is. The lever is to read fewer bytes (quantised weights), which is out of scope here.
vLLM's implied 4.1 ms per token at c1 shows this "floor" is not exact: piston's step still has about 1 ms that is
not weight reading. 280 GB/s is also well under the 448 GB/s peak, so "mostly memory traffic" is the safer reading
than "bound by memory bandwidth".

### D. Predicted 190 tok/s at c1, measured 163

**Expected.** 4.6 to 4.8 ms per replayed step offline, plus a little server overhead: about 190 tok/s.

**Happened.** The first live run gave 153.5 tok/s. The live step was 5.85 ms against 5.15 ms for the same step
timed offline.

**Cause (part).** The server did the float cast, argmax and finite check from Python after each replay, several
launches and a large read-back. Moving them into the recording (`summarize`) gave 159.7; the recorded session
measured 163.0. The live step is still 5.88 ms at c1 while the bare replay is 4.6 to 4.8 ms: about 1 ms per token
is spent between replays (reading the result back, the per-token queue hand-off to the HTTP thread, Python).

**Check that the numbers agree.** c1: 128 tokens x 5.88 ms + 13 ms TTFT = 766 ms per request = 167 tok/s; dyno
measured 163.0. c32: 32 rows / 6.49 ms would be 4931 tok/s; dyno measured 3382, which is 9.5 ms per step. So about
3 ms per step at c32 is outside the timed step: prefills of newly admitted requests (median 44 ms each time a
group joins) and the HTTP side.

### E. Shared prefix: the attention window reads the whole slot

**Expected.** The same speed-up on the shared-prefix workload as on the standard one.

**Happened.** 2.7x to 3.9x instead of 3.9x to 4.7x. The server's decode step is 6.96 ms at c1 and 9.71 ms at c32
(standard: 5.88 and 6.49).

**Cause.** These requests are about 1073 + 128 = 1200 tokens long, so they use the 2048-column window, the only
bucket above 1024. Attention then reads all 2048 columns of every active row and masks the unused ones. At c32
that is 32 x 2048 tokens x 12,288 bytes = about 805 MB of cache per step, which at 280 GB/s is 2.9 ms; the
measured extra is 3.2 ms. About 40% of that reading is columns no row has written.

**Fix (not done).** Finer window buckets (for example 1280 and 1536) would cut the waste, at the cost of more
recordings at start-up. *Estimate, not measured.*

### F. Prefix hits and long prompts still prefill the slow way, and TTFT shows it

**Expected.** Faster first tokens everywhere.

**Happened.** Standard workload c1: prefill 6.6 ms (M5: 27.3), TTFT 13 ms (M5: 30). Shared prefix c1: prefill
33.6 ms, the same as M5's 33.7, and TTFT 47 ms against M5's 41, so 6 ms *worse*.

**Cause.** Only a single prompt of at most 256 tokens with no cached prefix has a recorded prefill. In the
shared-prefix workload every request is a prefix hit (1037 tokens reused, 33 to 41 prefilled), which runs the
hand-written prefill launch by launch, like M5. Groups of prompts that arrive together also run unrecorded (at c4
and above on the standard workload the median prefill is 26 to 44 ms). The extra 6 ms over M5 at c1 was not broken
down. *Hypothesis:* copying the 1037-token prefix into the prefill's cache and then the whole 1073 tokens into the
slot.

**Fix (not done).** Record the prefix-hit prefill (suffix buckets against a fixed prefix length) and small-group
prefills.

### G. Review: a NaN left in a slot poisons the next request (fixed before the benchmark)

**Expected.** A masked cache column cannot affect the result, so stale data in a reused slot is harmless.

**Happened (in review, with a test).** A masked column gets attention weight exactly 0, and 0 x NaN is NaN. A row
that went non-finite left NaNs in its slot; the next, shorter request in that slot multiplied them by zero and went
NaN too. A second path: a row that went non-finite in the same step in which its client disconnected was dropped by
the cancel check before the NaN check, so its slot was never cleaned.

**Fix.** The cache starts zeroed; a non-finite row's slot is zeroed (`clear`); the NaN check runs before the cancel
check; after a failed step every slot is zeroed (`reset`). Tests cover each path.

**Concept.** With a preallocated cache, "unused" memory is still an input to the arithmetic. M5 finding B was the
same class of bug (a NaN row stored a poisoned prefix).

### H. Review: a failed recording silently fell back to the slow path (fixed before the benchmark)

**Expected.** If recording a graph fails, carrying on without graphs is the friendly behaviour.

**Happened.** That makes a server labelled "graph" able to run at M5 speed with only a log line, which would
corrupt any benchmark that did not read the log.

**Fix.** A recording failure at start-up is fatal (the error names `--no-cuda-graphs` as the explicit way to run
without). The server also now waits for the engine before accepting requests, and answers 503 if the GPU thread has
died. Every M6 server log in the session has the `slot engine ready ... graphs=28` line (checked for all 24).

### I. Tooling mistake: a file written into the repo during the benchmark

While the session ran, a summary script was written into `scripts/`. dyno records `git_dirty` from `git status`, so
any run started in that window would have been recorded dirty and thrown away. It was moved out within seconds;
all 96 result files have `git_dirty: false`. Rule: while a recorded session runs, write nothing inside the repo.

## Predictions from earlier milestones, checked

| Prediction | Result |
|---|---|
| M5: CUDA graphs are the biggest lever; the step falls toward a GPU-bound floor the profile does not show | **Held.** 24.7 ms to 5.9 ms at c1; the floor is memory bandwidth (finding C). |
| M5: needs a static-shape cache with fixed batch slots | **Held.** That is the slot cache. |
| M5: `torch.compile` as an alternative | **Wrong** for this model: 7.1 ms, slower than the manual graph (finding B). |
| M5: RMSNorm and residual adds are the cheapest fusion targets | **Wrong once graphs exist:** fusing RMSNorm saves 0.25 ms (finding C). |
| M5 F: per-step Python in the scheduler is small (1.4 ms of 26) | Held then, **no longer small**: about 1 ms of a 5.9 ms step at c1, 3 ms of 9.5 at c32 (finding D). |
| M5 "still unexplained": about 9 ms of the live c32 step is missing from the offline profile (GIL hypothesis) | **Consistent with the hypothesis, not proven.** M5's live step again grew from 24.7 ms (c1) to 33.1 (c32); M6's grew from 5.88 to 6.49. A replay needs Python's lock once per step, a thousand launches need it a thousand times, so a busy HTTP thread can delay M5's step far more. |
| M5: piston's spread is structured (run 2 slowest) | **Did not recur.** Run 2 was the slowest in 2 of 8 M6 sets and 2 of 8 M5 sets. Rounds were interleaved across engines this time. |
| M4/M3: the machine swings about 15% between phases | Seen again: llama.cpp c1 120.4 / 135.0 / 134.9; piston M5 c16 428.6 / 518.8 / 505.1. |

## Limits of the M6 path

- A request's prompt plus `max_tokens` must fit one slot (2048 tokens by default). Longer requests are refused
  with an error that names the flags. Fewer slots give longer ones (`--max-batch 8` gives 8192). The M5 path
  (`--scheduler continuous`) has no such per-request limit.
- The cache is allocated up front (about 768 MiB at the defaults) whether or not it is used.
- Start-up takes about 6.5 s longer (28 recordings).
- Only Qwen2-style models (SiLU, default rotary embedding) are accepted by `FastModel`.

## Still unexplained

- **About 1 ms per token at c1** between the bare replay (4.6 to 4.8 ms) and the live step (5.88 ms), and **about
  3 ms per step at c32** outside the timed step. Not broken down into read-back, queue hand-off, HTTP and prefill.
- **Why a kernel launch costs 10 to 15 us here.** WSL2 is the guess; no native-Linux measurement on this machine.
- **Why `torch.compile` reaches only 7.1 ms.**
- **The 6 ms of extra TTFT against M5 on prefix hits** (finding F).
- **GPU memory held by the 28 recordings** was not measured.
- **vLLM is at 4.1 ms per token at c1**, below piston's bare replay. Which of its design choices buys that is not
  measured.
- **Spread:** piston M6 c1 and c4 on the shared-prefix workload spread 13 to 14%, against 4 to 5% on the standard
  workload. llama.cpp spread 15 to 18% on the same workload in the same session, so probably machine phase.
- Carried over from M5: why llama.cpp batches poorly; the machine's slow and fast phases.

## Implications and what to build next

Ordered by expected gain at low concurrency. All estimates, none measured.

- **Pipeline the step.** Launch step N+1 before the host has finished handling step N (greedy rows can feed the
  argmax straight back on the GPU). Aims at the 1 ms per token of finding D.
- **Record the prefix-hit prefill and small-group prefills** (finding F): TTFT on long prompts, and the 3 ms per
  step at c32.
- **Finer window buckets** (finding E): up to about 1.3 ms per step at c32 on 1200-token contexts.
- **Cheaper HTTP path:** uvloop/httptools, a simpler per-token hand-off. dyno times each token by its stream chunk
  (per-stream tok/s and gaps), so merging tokens into one chunk would need a harness change first.
- **Quantised weights** are the only way under the memory-bandwidth floor, and are out of scope (no custom
  kernels).
- Still open from M5: chunked prefill, an open-loop load generator in dyno.

## Appendix: reproduce

```
# one stage (one engine, one workload, four levels, one run each); the session ran this 3 times per engine,
# engines interleaved
ENGINE=piston LABEL=piston-m6 WORKLOAD=standard RUNS=1 scripts/bench_engine.sh <logs> results/m6/standard/piston-m6
ENGINE=piston EXTRA="--scheduler continuous" LABEL=piston-m5 WORKLOAD=standard RUNS=1 scripts/bench_engine.sh <logs> <results>
ENGINE=llamacpp WORKLOAD=standard RUNS=1 scripts/bench_engine.sh <logs> <results>
ENGINE=vllm WORKLOAD=standard RUNS=1 scripts/bench_engine.sh <logs> <results>

python3 scripts/m6_summary.py results/m6 ~/bench-logs/m6       # tables above, plus server step and prefill medians
.venv/bin/python scripts/kernel_launch_cost.py                 # finding A
.venv/bin/python scripts/graph_step_time.py                    # replayed step split at batch 1, 4, 32
```
