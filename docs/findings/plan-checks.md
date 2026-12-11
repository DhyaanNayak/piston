# Build-plan checks run after Milestone 6 (2026-11-29)

The build plan is the private planning document this project was built from; it is not in the repository.
Five checks the build plan asked for that were skipped during the milestones or replaced by an easier one. All were
run on 29 Nov on the final code. Raw output: `results/plan-checks/`. Scripts: `scripts/dtype_agreement.py`,
`scripts/stall_probe.py`, `scripts/ollama_checks.py`, and `scripts/bench_engine.sh` for the benchmark.

## Summary

| Check (plan) | Result | Changes an earlier claim? |
|---|---|---|
| Re-run in fp32 to separate a numeric tie from a logic bug (M4) | Six decode paths are token-identical to the naive loop on all 20 prompts in fp32 (the continuous scheduler was not run) | No. Confirms the near-tie rule |
| Compare a reply with Ollama to check the chat template (M2) | Prompt token counts equal on 20 of 20 prompts; 15 replies identical | No |
| Harness tok/s matches the engine's own figure (M1), on final code | dyno 127.5 tok/s per stream, Ollama 129.5 (1.5% apart) | No |
| TTFT for a 50-token and a 1,500-token prompt (M3), through the server | 13 ms and 72 ms on the default scheduler | No. The original timed a bare forward pass |
| Worst token gap when a long prompt is prefilled (M4) | Running streams stall about 70 ms (graph), 94 ms median and 156 ms worst (M5 path) | New number |
| Prefix cache without batched prefill (M5 control) | Cache alone +4 to 5%, batched prefill alone +1%, both together +20 to 34% | **Yes.** See section 5 |

## 1. fp32: the fp16 differences are rounding

**Why.** From Milestone 3 on, greedy output differs from the golden file on a few prompts, and the gate accepts a
difference only where the top two logits are within 0.0625 (`docs/benchmarking.md`). The plan asked for a stronger
test: run in fp32, where a rounding tie should not flip but a logic bug would remain.

**What was run.** `scripts/dtype_agreement.py`: dyno's 20 prompts, greedy, 128 tokens, through seven paths at one
dtype, each compared with the naive loop.

| Path | fp32: prompts that differ | fp16: prompts that differ (first position) |
|---|---|---|
| KV cache loop | 0 | 4 (p09 109, p12 74, p18 60, p19 115) |
| HF `generate(use_cache=True)` | 0 | 4 (the same four) |
| Static batch of 4 | 0 | 7 |
| Static batch of 16 | 0 | 6 |
| Slot engine, no graphs | 0 | 7 |
| Slot engine, CUDA graphs | 0 | 7 (the same seven as without graphs) |

**Reading.** In fp32 every path, including the hand-written forward and its graph replay, produces the same 2,560
tokens as the naive loop and as Hugging Face. So the fp16 divergences are *near-ties* (two candidate tokens whose
scores differ by less than fp16 can resolve) and not errors in the cache, the masks, the positions or the
hand-written forward. This also closes the gap noted in `docs/benchmarking.md`: for the M6 path the strict check
compares the engine with itself, but in fp32 the same code agrees with Hugging Face exactly.

**Limit.** One request at a time for the slot engine; the continuous and graph schedulers with staggered arrivals
were not re-run in fp32 (their fp16 tests pass under the near-tie rule).

## 2. Chat template against Ollama

`scripts/ollama_checks.py --piston ...`: the same 20 prompts to piston and to Ollama 0.40.18
(`qwen2.5:0.5b-instruct-fp16`), temperature 0, 128 tokens.

- **Prompt token count:** equal on 20 of 20 (40 to 55 tokens). Both render the same template, including Qwen's
  default system turn.
- **Replies:** 15 of 20 identical word for word. The other five share their first 14, 33, 40, 85 and 90 words and
  then diverge, which is what two fp16 engines do at a near-tie.

A wrong template would change the token count or the first words of every reply. Neither happened.

## 3. Harness against the engine's own rate, on final code

The Milestone 1 check (dyno 132.8 against Ollama 134.3 tok/s) was made on pre-review harness code against a server
with debug logging. Repeated on the final code with default logging: one fresh `ollama serve`, `dyno run
--concurrency 1` (40 requests), then the same 20 prompts through Ollama's native `/api/chat`.

- dyno per-stream rate: 127.5 tok/s (mean), 126.9 (p50).
- Ollama `eval_count / eval_duration`: 129.5 tok/s.

1.5% apart, the same direction and size as before: dyno times from the first to the last chunk it receives, which
includes transport that Ollama's own counter does not.

## 4. Prompt length, and what a long prompt does to running streams

`scripts/stall_probe.py` against a live server, both schedulers. Five repetitions each.

**TTFT alone (median):**

| Scheduler | 35-token prompt | 1,511-token prompt |
|---|---|---|
| graph (default) | 12.8 ms | 72.0 ms |
| continuous (M5 path) | 32.5 ms | 61.2 ms |

On long prompts the graph path is *slower* than the M5 path: prompts above 256 tokens prefill without a recording,
through the hand-written forward (M6 finding F). The M5 path's 32 ms floor is the launch-bound prefill.

**Stall.** Eight streams are decoding; one 1,511-token request arrives. Worst gap between consecutive tokens of
the running streams:

| Scheduler | Before the long prompt | While it prefilled (median of 5) | Worst of 5 |
|---|---|---|---|
| graph (default) | 33.8 ms | 69.5 ms | 71.0 ms |
| continuous (M5 path) | 69.0 ms | 94.3 ms | 156.0 ms |

**Reading.** Every running stream waits for one whole prefill, about 70 ms on the graph path, which is the long
prompt's own TTFT. That is the stall the plan predicted. It is one pause of about 12 token-times, not a queue.
Chunked prefill (splitting the long prompt across steps) is the known fix and is not built.

**Limits.** The "before" column includes the start of each repetition, when the eight streams were admitted
together, so it overstates the steady gap (the graph path's step is about 6 ms). One repetition on the M5 path
reported 36.5 ms during the prefill, below its own baseline; the measuring window probably closed before the stall
reached the client. Five repetitions, one prompt length.

## 5. Prefix caching needs batched prefill to pay off

**Why.** Milestone 5 reported +24% throughput at concurrency 16 and +30% at 32 from the prefix cache. But switching
the cache on changes two things. Each prefill gets shorter (about 36 tokens of question, not 1,073). And, because
admission is capped at 2,048 prefill tokens per step, newcomers go from one per step to many per step. The M5
audit proposed a control to separate the two; it was never run.

**What was run.** The M5 path (`--scheduler continuous`), shared-prefix workload, four configurations, three
rounds interleaved, engine restarted before every run, one commit, clean tree, 0 errors, every request 128 tokens.
tok/s is the mean of 3 (spread); TTFT p50 / p90 in ms.

| Configuration | Flags | c16 | c32 |
|---|---|---|---|
| Cache on, batched prefill (the default) | none | 477.0 (7.1%), 149 / 181 | 859.2 (7.5%), 207 / 245 |
| Cache off | `--prefix-cache-tokens 0` | 396.2 (8.5%), 132 / 785 | 639.9 (1.9%), 138 / 1552 |
| Cache off, batched prefill | `--prefix-cache-tokens 0 --max-prefill-tokens 40000` | 402.3 (10.8%), 912 / 925 | 643.9 (5.9%), 1619 / 1835 |
| Cache on, one newcomer per step | `--max-prefill-tokens 64` | 415.7 (9.9%), 119 / 694 | 664.9 (6.2%), 125 / 1406 |

**Reading.**

- The default against cache off reproduces Milestone 5: +20% at c16 and +34% at c32 (M5 measured +24% and +30%).
- **The cache alone gives +5% and +4%,** inside the run-to-run spread. Shorter prefills barely help while each
  newcomer still costs its own forward pass.
- **Batching alone gives +1.5% and +0.6%,** and it wrecks the median TTFT (912 and 1619 ms), because every waiting
  request sits behind one very large prefill.
- Together they give the whole gain. The cache makes a prefill small enough that many newcomers fit in one
  forward pass.

**Cause.** This is the launch-bound engine again (M2 finding 4, M5 finding F). On the M5 path a forward pass costs
about the same CPU time whether it carries 36 tokens or 1,073, so making prefills *shorter* saves little; making
them *fewer* is what frees time for decoding. An engine limited by arithmetic and not by launches would show the
opposite split.

**What this corrects.** "Prefix caching gave +24% / +30%" (M5 summary, the write-up) is true of the feature as
shipped, but the cache is the enabler and batched admission is where the throughput comes from. The tail-latency
improvement does belong to the cache: p90 TTFT falls only in the two rows where prefills are short and batched.

**Limits.** M5 path only; the graph scheduler was not put through this control. Two concurrency levels.
