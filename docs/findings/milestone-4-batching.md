# Milestone 4 findings: static and continuous batching

Date: 2026-11-28. Model: `Qwen/Qwen2.5-0.5B-Instruct`, float16, transformers 5.24.1, torch 2.11.0+cu128, RTX 5060
Laptop (8 GB), WSL2. Code: commit cd82813 (engine). Comparison: M3 at d755783 benchmarked in the same session. Numbers:
`docs/measurements.md`; raw JSON in `results/piston-m4/` and `results/piston-m3-session/`; plots in
`results/plots/m3-vs-m4/`.

Each finding says what was expected, what happened, the cause, the fix, and the concept behind it. A to C came from
code review, D to F from writing tests, G to I from the benchmark.

## What was built

- **Stage A, static batching** (`piston/batch.py`). Prompts are left-padded to one length, so every row's newest
  token sits in the last column. An attention mask (1 = real token, 0 = padding) hides the padding, and explicit
  `position_ids` (`mask.cumsum(-1) - 1`) count each row's real tokens only. One batched prefill, then one batched
  decode step per token; a finished row keeps computing and its output is discarded. Every forward keeps only the
  last position's logits (M3 finding H). Greedy rows share one `argmax` and one host transfer per step.
- **Stage B, continuous batching** (`piston/scheduler.py`), now the server default (`--scheduler serial` keeps the
  M3 worker). Loop on the GPU thread: admit waiting jobs, prefill each newcomer alone, merge its cache into the batch,
  one decode step for all rows, emit tokens, evict finished and cancelled rows. Cache surgery happens only when
  membership changes.
  - *Merge*: zero-pad the shorter caches on the left of the sequence dimension (mask 0 there), concatenate on the
    batch dimension, per layer of the `DynamicCache`.
  - *Evict*: `index_select` the surviving rows, then cut leading columns that are padding for every remaining row,
    so the cache shrinks when the longest row leaves.
  - *Admission*: at most `--max-batch` rows (32) and `(rows + 1) * longest final length <= --max-cache-tokens`
    (65,536, about 768 MiB at 12 KiB/token for this model). That product is an upper bound on the padded cache. A
    request too large for the budget on its own gets HTTP 400 `cache_budget_exceeded` before it is queued.
  - Every job gets exactly one terminal event (done or error) on every path: forward error, per-row non-finite
    logits, cancel, shutdown, and a crash of the loop itself.
- `Job` and `post` moved to `piston/jobs.py`, so the scheduler does not import the HTTP layer.
- `scripts/static_batch_bench.py`: fixed batches of 1, 4, 8 and 16, EOS ignored so every row runs 128 tokens.

**Concepts.**
- *Static batching*: a fixed group of requests runs together from start to end. Simple, but a short reply waits
  for the longest one, and a new request waits for the whole batch.
- *Continuous batching* (also "in-flight" or "iteration-level" batching): membership changes between decode steps.
  A finished row leaves at once and a waiting request joins at the next step. This is what vLLM, TGI and SGLang do.
- *Why batching is nearly free here*: a decode step for one row is launch-bound (M2, M3). The GPU spends most of the
  step on fixed per-kernel overhead and reading the weights, and B rows reuse both.

## Summary

| # | Finding | Caught by | Status |
|---|---------|-----------|--------|
| A | A failure partway through a step could send "done" and then "error" to the same request | architecture and production review (both MAJOR) | Fixed, test mutation-checked |
| B | `--max-batch 0` spun the GPU thread at 100% CPU; an over-budget request came back as HTTP 500 | production review (MAJOR) | Fixed: limits validated, 400 before queueing |
| C | The scheduler imported private names from the server | architecture review (MAJOR) | Fixed: `piston/jobs.py` |
| D | NaN logits into `torch.multinomial` poison the whole CUDA context | Writing the per-row failure test | Fixed: screen non-finite rows before sampling |
| E | A seed does not reproduce across batch layouts in fp16 | Seeded-sampling test failed at token 18 | Documented; test runs in fp32 |
| F | Two test mistakes: a memory check broken by a one-off 9.1 MiB allocation, and a test that missed its own mutation | Running tests alone; mutation check | Fixed |
| G | Prefilling newcomers stalls running streams: worst gap 663 ms at c16 | Gaps computed from dyno chunk times | Fixed in b70bb2d by batched admission: c16 worst gap 494 to 86 ms, throughput +30% (same session). c32 not measured |
| H | c1 is 5% slower than M3 (30.3 against 32.0 tok/s) | Benchmark | Within noise; forward pass ruled out by A/B; rest unexplained |
| I | The machine stayed in its slow phase all session | M3's same-session numbers below its earlier baseline | Only same-session comparisons used |
| J | Review of the G fix: 3 MAJOR (burst passed the queue cap, disconnect lagged until GC, lost terminal event), a 2 MB cache leak, a per-token GPU sync | Review, a memory test, perf review | Fixed before commit; one test still weak |

## Predictions from Milestone 3, checked

1. **"Batching B sequences should cost close to one step at small B; c4 well above 100 tok/s, c16 several hundred."**
   c16 held: 355.4 tok/s, 11.6x M3's 30.6 in the same session. c4 only just held: 101.7 tok/s (3.2x), not "well
   above". The step-cost part held for static batches: in the slow phase, step median 30.8 to 35.1 ms at B=1 and
   29.7 to 40.3 ms at B=16 (three runs each; numbers in the static table below).
2. **"`DynamicCache` is per sequence; batching needs padding, mask and position ids, or a hand-managed cache."**
   Held. Both: padding, mask and `position_ids`, plus hand-written merge and evict on `layers[i].keys/values`. A
   `DynamicLayer` in 5.24 keeps only `keys`, `values`, `device` and `is_initialized`; `get_seq_length` reads
   `keys.shape[-2]`. So replacing its tensors leaves no stale length behind (checked by the architecture review).
3. **"fp16 batched results will not be bit-identical to batch 1; the near-tie rule is needed."** Held. Static
   batches are token-identical to HF batched `generate` on the same padded batch. But against the golden file
   (batch 1), and for continuous batches, several near-ties flip (see Correctness). Every flip had a margin of
   0.0156 or less.
4. **"Move `Sequence` to `piston/sequence.py`."** Done before M4 (9f8d90d).
5. **"KV memory is not the limit at this scale."** Held. At c16 the padded cache is about 16 x 183 tokens, about
   34 MiB. The 65,536-token budget never bound.
6. **"Measure against M3, one level per run, server restarted."** Done, with M3 re-run in the same session because
   of M3 finding I.

## Benchmark: M3 vs M4, same session

Mean of 3 runs per level, server restarted before every run, M4 at cd82813 then M3 at d755783, both `git_dirty`
false, 0 errors. 40 requests at c1 and c4, 64 at c16, `max_tokens` 128; every reply hit 128.

| c | M3 tok/s mean (runs) | M4 tok/s mean (runs) | M4 / M3 | M4 spread | M4 per-stream p50 | M4 TTFT p50 s | M3 TTFT p50 s | M4 e2e p50 s |
|---|---|---|---|---|---|---|---|---|
| 1 | 32.0 (32.0 / 32.4 / 31.5) | 30.3 (30.6 / 30.8 / 29.5) | 0.95x | 4.3% | 31.4 / 31.8 / 28.7 | 0.040 / 0.037 / 0.039 | 0.038 / 0.035 / 0.038 | 4.08 / 4.04 / 4.46 |
| 4 | 31.5 (30.5 / 32.0 / 32.1) | 101.7 (94.4 / 102.2 / 108.6) | 3.2x | 14.0% | 24.0 / 25.9 / 27.6 | 0.111 / 0.112 / 0.106 | 12.32 / 11.69 / 11.80 | 5.41 / 5.05 / 4.71 |
| 16 | 30.6 (30.5 / 30.6 / 30.8) | 355.4 (344.0 / 384.1 / 338.1) | 11.6x | 13.0% | 22.7 / 25.4 / 22.4 | 0.360 / 0.331 / 0.375 | 59.70 / 58.93 / 59.97 | 5.95 / 5.30 / 6.04 |

- **Throughput now rises with concurrency.** M3's stayed flat because it served one request at a time.
- **Per-stream rate falls slowly as the batch grows**: about 31 tok/s at c1, 26 at c4, 23 at c16. Each user's
  stream gets a little slower while the GPU serves 11 times as many tokens. That trade-off is the business model of
  every inference provider: cost per token falls with batch size, and speed per user is what you sell against it.
- **TTFT at c16 fell from about 59 s to about 0.35 s.** A request no longer waits behind every queued request, only
  for the current step and the prefills ahead of it (finding G).
- **Spread at c4 and c16 is 13 to 14%**, against 4% at c1. Above the 10.8% rule, so differences of that size
  between M4 runs are noise. The 3x and 11x gains are far outside it.
- In-engine decode step medians per run (from the server's `request done` lines): M4 c1 31.2 to 34.6 ms, c4 35.8 to
  41.0, c16 36.5 to 41.0, all at batch size mean 1.0, 4.0 and 16.0. M3: 30.7 to 33.9 ms at every level.

## Static batching

`uv run --extra engine python scripts/static_batch_bench.py`, 3 runs at cd82813 (committed tree), the same session
as the benchmark, warm-up batch discarded, 128 tokens per row.

| B | total tok/s (runs) | mean | per-row tok/s | step median ms |
|---|---|---|---|---|
| 1 | 29.8 / 29.4 / 32.3 | 30.5 | 29.4 to 32.3 | 30.8 to 35.1 |
| 4 | 111.5 / 103.8 / 114.2 | 109.8 | 26.0 to 28.5 | 34.3 to 40.2 |
| 8 | 215.1 / 218.3 / 222.3 | 218.6 | 26.9 to 27.8 | 35.9 to 38.7 |
| 16 | 408.9 / 504.9 / 509.9 | 474.6 | 25.6 to 31.9 | 29.7 to 40.3 |

A first single run earlier in the day, on the uncommitted tree with the machine faster, gave 560.2 tok/s at B=16
with a 28.25 ms step. Not recorded as a result; it shows the size of the machine swing (finding I).

The step costs the same at B=16 as at B=1, within run-to-run noise. So the GPU is still far from saturation at 16
rows. Throughput would keep rising past 16, and the plan's "then flattens" was not reached in this milestone.
Static B=16 (474.6) beats continuous c16 (355.4) by 34%: the static run has no prefills between decode steps and
no per-step Python bookkeeping for joins and leaves (finding G).

## Correctness

Policy (`docs/benchmarking.md`): two checks.

- **Strict.**
  - Static batches of 4 and 16 are token-identical to `generate(input_ids=<same left-padded batch>,
    attention_mask=<same mask>, do_sample=False, repetition_penalty=1.0, use_cache=True)`.
  - A request alone in the continuous scheduler is token-identical to serial KV mode (4 prompts, 128 tokens).
- **Golden file** (`m2_greedy.json`, batch 1, naive loop). Every divergence is a near-tie within `NEAR_TIE` (0.0625):

| Run | Divergent prompts (position, top-2 margin) |
|---|---|
| Static B=4 | p01 (82, 0.0000), p03 (117, 0.0000) |
| Static B=16 | p01 (82, 0.0000), p02 (35, 0.0156), p09 (109, 0.0078), p12 (74, 0.0156) |
| Continuous, 20 staggered requests, order 0 | p18 (115, 0.0000), p12 (74, 0.0156), p09 (109, 0.0078) |
| Continuous, order 1 | p12 (74, 0.0156), p18 (35, 0.0000), p20 (31, 0.0156), p02 (35, 0.0156), p09 (109, 0.0078), p19 (85, 0.0000) |

Which near-ties flip depends on the batch layout: padding width and row count change the shape of every matmul, so
the rounding differs. p09 at 109 and p12 at 74 are M2 finding 2's divergences again.

Tests: full suite at cd82813, 128 passed in 676.27 s.

## A. One request could get "done" and then "error" (reviewers, MAJOR)

**Expected.** Each request gets one terminal event.

**What happened.** Both reviewers found it independently. If a step raised after some rows had already posted
"done" (an `evict` that runs out of memory, or a failure in emitting a later row), the batch-wide handler sent
"error" to every row in the batch, including the finished ones. The HTTP side stops reading after "done", so it was
invisible today, but it broke the protocol's invariant.

**Fix.** Each row records that it ended, and the failure path skips rows that already ended or were cancelled. Test
`test_step_failing_after_a_row_finished_sends_one_terminal_event_per_job`: removing the check makes it fail with
`['done', 'error'] == ['done']`. Related fixes:
- `_admit` fills a list the caller owns, so a failure partway through admission still fails the newcomers it had
  already prefilled.
- An outer `try/finally` fails every job the loop still holds if the loop itself crashes.

**Concept.** The terminal event is a contract between two threads. Write it as an invariant ("exactly one") and
test it by draining the queue after the fact, not by stopping at the first terminal event.

## B. Bad limits and the wrong status code (production review, MAJOR)

- `--max-batch 0`: the admit loop never admitted anything, but the queue was non-empty, so the GPU thread drained
  it without blocking, forever. Result: 100% CPU and every request hung. Fix: `max_batch` and `max_cache_tokens` must
  be at least 1 (`create_app` raises, argparse refuses).
- A request that cannot fit the cache budget on its own was discovered on the GPU thread, after queueing. It
  returned HTTP 500 (non-stream) or a 200 stream with an in-band error. It is the client's fault, so now it gets 400
  `cache_budget_exceeded` before queueing, like `context_length_exceeded`. The scheduler keeps its own check as a
  backstop.

## C. The scheduler imported the HTTP layer (architecture review, MAJOR)

`scheduler.py` imported `Job` and the private `_post` from `server.py`, and `server.create_app` imported the
scheduler lazily to hide the cycle. Fix: `piston/jobs.py` (torch-free) holds both. The lazy import remains only so
the serial path does not load torch.

## D. NaN logits poison the CUDA context

**Expected.** A sampled row whose logits are NaN or inf makes `torch.multinomial` raise. Catch it, fail that row
only, and let the rest of the batch continue.

**What happened.** On CUDA, `multinomial` with NaN probabilities triggers a *device-side assert*
(`AcceleratorError: CUDA error: device-side assert triggered`), not a Python exception you can recover from. After a
device-side assert, every later CUDA call in the process fails. Catching the error leaves a dead GPU context.

**Fix.** `choose_tokens` checks `torch.isfinite` per row first. Non-finite rows return None, still within the one
host transfer. The scheduler fails only that row. Test `test_nonfinite_logits_fail_only_that_row` injects NaN into
one row: its batch-mates finish (within the near-tie rule) and a later request still works.

**Concept.** A GPU kernel cannot throw. When it detects a bad input, it aborts, and the CUDA context is left
unusable until the process restarts. Validate inputs *before* the kernel.

## E. A seed does not reproduce across batch layouts in fp16

**Expected.** One `torch.Generator` per sequence (M3) means a seed gives the same text whatever the batch-mates.

**What happened.** The same seeded request, alone and inside a busy batch, gave the same first 18 tokens, then a
different token. A diagnostic showed the batched logits differing from the alone run by up to 0.0586 at every step
(padding and batch shape change fp16 rounding). At step 18 that moved one draw from token 4157 (probability 0.096)
to 1513 (0.226). The RNG streams were identical; the distributions they drew from were not.

**Fix.** The test runs a float32 Runner, where alone and batched are identical, and proves no RNG state is shared.
In fp16 a seed reproduces only for the same batch layout. vLLM documents the same limit.

**Concept.** "Same seed, same output" needs the same random numbers and the same probabilities. Batching changes the
second.

## F. Two test mistakes

1. **Memory check broken by the first forward.** The first forward pass in a process allocates about 9.1 MiB of
   library workspace (9,568,256 bytes on the first run, 0 on the second). A memory-return test that ran first, alone
   with `-k`, failed. Fix: the module's Runner fixture runs one warm-up request.
2. **A test that missed its own mutation.** The first version of the terminal-event test stopped reading at the
   first terminal event, so a second one went unseen. The mutation check (removing the guard) still passed. Fix:
   drain each job's queue after shutdown. Same lesson as M3 finding B: break the code and watch the test fail.

## G. Prefilling newcomers stalls running streams

**Expected** (build plan). Running streams stall briefly when a long prompt is prefilled.

**What happened.** Gaps between tokens, from dyno's per-chunk timestamps, all 3 runs per level:

| c | M4 gap p50 | M4 gap p99 | M4 worst gap | M4 median of per-request worst | M3 worst gap |
|---|---|---|---|---|---|
| 1 | 34.4 ms | 39.5 ms | 49.9 ms | 39.2 ms | 47.6 ms |
| 4 | 40.2 ms | 47.7 ms | 171.0 ms | 104.6 ms | 52.1 ms |
| 16 | 42.0 ms | 64.4 ms | 663.5 ms | 340.5 ms | 48.7 ms |

At c16 a typical request sees one stall of about a third of a second, and the worst is two thirds.

**Cause.** The prompts here are short (40 to 55 tokens), so this is not one long prefill. dyno's 16 clients each
send the next request when their last one ends. All replies are 128 tokens, so requests finish, and new ones arrive,
in groups. `_admit` prefills every waiting request that fits, one at a time at 30 to 40 ms each, before the next
decode step. Running rows wait for all of them: about 16 x 35 ms = 560 ms in the worst case, close to the 663 ms
measured. The same queue explains TTFT p50 of 0.33 to 0.37 s at c16.

**Options considered** (history, written before the fix):
- cap prefills per turn (fairer gaps, slower admission);
- batch the newcomers' prefills together (one forward for several prompts; `prefill_batch` already takes a batch);
- *chunked prefill*, the plan's stretch goal: split prompts into chunks and run them in the same forward as the
  running rows' decode tokens.

The in-engine `decode_step_s` did not include this stall, so per-token latency from the server log understated it.
dyno's chunk times are the right measure.

**Fix (b70bb2d, 2026-11-28).** The second option. The continuous scheduler now prefills all admissible newcomers of
a turn in one left-padded forward, capped by `--max-prefill-tokens` (default 2048 padded tokens, counted as rows x
longest prompt). If the group forward fails, each prompt is retried alone with the RNG state restored, so one bad
prompt does not fail its neighbours. The same commit adds `Sequence.token_gap_s` and `token_gap_ms_max` in the
"request done" log, so the server log now shows the stall that `decode_step_s` hid. Also in the commit: the server
answers 503 with `Retry-After` when in-flight requests reach `max_batch + --max-queue` (default 64; serial engine:
1 + `max_queue`) (see J).

Same-session result: fix b70bb2d and M4 31c8b64 run back to back, `git_dirty` false, 0 errors, server restarted
before every run, mean of 3 runs per level. The machine was in its **fast** phase this time (finding I was the slow
one), so absolute numbers are higher than the tables above. Compare only within this table.

| c | Commit | Throughput tok/s (runs) | TTFT p50 | Gap p50 / p99 / worst | Median per-request worst gap |
|---|---|---|---|---|---|
| 1 | fix b70bb2d | 40.6 (41.3 / 41.5 / 38.9) | 29 ms | 24.0 / 41.8 / 51.6 ms | 40.0 ms |
| 1 | M4 31c8b64 | 39.7 (38.9 / 40.7 / 39.6) | 29 ms | 24.0 / 45.6 / 52.3 ms | 42.1 ms |
| 4 | fix b70bb2d | 151.5 (143.5 / 172.2 / 138.8) | 66 ms | 27.2 / 39.9 / 72.1 ms | 49.8 ms |
| 4 | M4 31c8b64 | 148.1 (156.4 / 143.3 / 144.7) | 83 ms | 27.3 / 35.2 / 124.3 ms | 67.3 ms |
| 16 | fix b70bb2d | 591.6 (555.2 / 610.5 / 609.1) | 99 ms | 25.1 / 34.1 / 86.1 ms | 50.3 ms |
| 16 | M4 31c8b64 | 456.0 (465.1 / 475.1 / 427.9) | 272 ms | 30.3 / 65.1 / 493.9 ms | 262.7 ms |

Commands: `scripts/bench_piston.sh <logs> results/piston-m4fix` at b70bb2d, then `... results/piston-m4-session2` at
31c8b64. Gaps: `python3 scripts/gap_summary.py results/piston-m4fix results/piston-m4-session2` (the same script
reproduces the original table above from `results/piston-m4`: c16 worst 663.5, median 340.5).

- **c16:** throughput +30% (591.6 against 456.0), well outside the 10.8% run-to-run rule. Worst gap 494 to 86 ms,
  TTFT p50 272 to 99 ms. Running rows no longer sit idle through 16 serial prefills: one group forward costs about
  one prefill.
- **c1, c4:** throughput within noise (40.6 against 39.7; 151.5 against 148.1). Expected: at c1 a group is one row.
  c4 worst gap 124 to 72 ms.
- **Prediction held.** The perf reviewer predicted a c16 worst gap of 70 to 110 ms; measured 86.1. The arithmetic
  above (stall is about newcomers x 35 ms) is confirmed in reverse: 16 prefills now cost about one.
- **What remains.** The worst gap is still about 2 to 3 decode steps: one group prefill plus the step, or a burst
  split over two turns because arrivals are spread over a few milliseconds. At cold start the first arrival wakes the
  idle scheduler and is prefilled alone (perf review, MINOR, not fixed).
- **Not covered.** c32 was not measured. The defaults admit 32 rows, and 32 x 55 = 1760 padded tokens fits one
  forward, but a forward that size may leave the launch-bound regime, so the stall there is unmeasured. Left for M5.
  The fp16 seed limit (E) is unchanged by design.

**Concept.** Continuous batching trades a little tail latency for a lot of throughput. A prefill is a different kind
of work from a decode step (many tokens at once against one), and scheduling the two together is the main design
problem in vLLM and SGLang schedulers.

## H. c1 is 5% slower than M3

**Expected.** At c1 the continuous scheduler runs one row, so it should match M3.

**What happened.** 30.3 against 32.0 tok/s, in-engine decode step 31.2 to 34.6 ms against 30.7 to 31.2. An
interleaved A/B in one process (40 alternating rounds, 30 steps each) timed a decode step three ways:

| Path | Step |
|---|---|
| M3 serial KV step | 28.09 ms |
| Batched step at B=1 (mask, `position_ids`, finite check) | 26.81 ms |
| Batched step at B=1 without the mask | 26.68 ms |

The batched forward is not slower at B=1.

**Status.** 5% is inside the 10.8% run-to-run rule, so it may be noise. If it is real, it lies outside the forward:
the scheduler's per-step Python work (queue drain, bookkeeping, posting events) competing for the GIL with the
event loop thread that writes the streams. Not measured. Unexplained.

## I. The slow phase lasted the whole session

M3 at c1, measured in this session: 32.0 tok/s, decode step about 31 ms. The same commit's baseline in M3 finding I
was 36.6 tok/s, from the same machine's fast phase. Every number in this doc is from the slow phase, so the absolute
values sit about 10 to 15% below what the machine can do. M4 and M3 were measured back to back, 16 and 38 minutes
long, so the ratios hold. The lesson from M3 finding I was applied: no cross-session comparison is claimed.

## J. Review of the G fix

Review of the first draft of b70bb2d found three MAJOR problems, plus two found by a memory test and a perf review.

1. **The queue cap let a whole burst through.** Stream requests incremented the in-flight counter only after the
   handler returned, so a burst of requests all saw a low count. *Concept:* a `StreamingResponse` body runs after the
   handler returns, so state must be reserved in the handler and released exactly once.
2. **Disconnect did not stop the job.** The inner generator was never closed, so cancel and the counter lagged until
   garbage collection. Fix: `run_job` is closed with `aclosing`. *Concept:* closing an async generator is what runs
   its cleanup; dropping the reference only does so whenever the GC gets to it.
3. **Lost terminal event.** Jobs already taken off the queue got no final event if building their batch rows raised,
   so the client waited forever. *Concept:* every job needs exactly one terminal event on every path (finding A).
4. **A logged exception leaked about 2 MB of KV caches.** A traceback pins the frames it passed through, so the
   `_admit` frame and its `newcomers` list stayed alive. Found by a memory test. Fix: keep caches out of that frame
   and clear the list in place.
5. **Per-token sync.** The draft timed token gaps with `runner._now()`, which calls `torch.cuda.synchronize` per token
   per row (perf review). Now `time.perf_counter`; the gap needs wall time, not GPU completion.

**Test weakness (follow-up).** `test_stream_disconnect_sets_cancelled_without_gc` still passes with `aclosing`
removed (mutation checked), so it does not prove fix 2. Same lesson as F.

## Still unexplained

- **The c1 gap to M3** (H): forward ruled out; the rest is a guess.
- **Machine slow and fast phases** (M3 finding I, here I): cause still unknown.
- **`nvidia-smi` memory under WSL2** (M3 finding G): dyno's peak VRAM column (1146 to 1214 MiB) is not used.

## Implications and predictions for Milestone 5

- The GPU is not saturated at 16 rows (static step cost flat from B=1 to B=16). Throughput would keep rising with
  concurrency. Prediction: c32 roughly doubles c16 in static batching; continuous batching gains less because of G.
- Prefix caching would help little with dyno's prompts: prefill is 30 to 40 ms and launch-bound, the same as one
  decode step. Speculative decoding attacks the launch-bound step directly. It needs a draft model, and the
  per-stream rate it improves is the number that fell with batching (31 to 23 tok/s).
- ~~Fix G before comparing against vLLM at c16.~~ Done (b70bb2d): c16 worst gap 86 ms. Caveat: c32 is unmeasured
  (32 rows x 55 tokens is one 1760-token forward, which may not be launch-bound); measure it first in M5.
- Run vLLM, llama.cpp and piston in the same session, one engine at a time (findings I here and in M3).
- Fairness for the comparison: same prompts, `max_tokens` 128, fp16, restart before every level.
