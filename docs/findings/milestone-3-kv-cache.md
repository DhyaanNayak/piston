# Milestone 3 findings: KV cache and sampling

Date: 2026-11-28. Model: `Qwen/Qwen2.5-0.5B-Instruct`, float16, transformers 5.24.1, torch 2.11.0+cu128, RTX 5060
Laptop (8 GB), WSL2. Code: commits 83f831e (engine) and f939a81 (benchmark results, logging fix, `out.cache`, dyno
plot fix). Numbers: `docs/measurements.md`, raw JSON in `results/piston-m3/`, plots in `results/plots/m2-vs-m3/`.

Each finding says what was expected, what happened, the cause, the fix, and the concept behind it. Findings A and B
came from code review, C to E from reading logs and plots, F is a tooling mistake, G is a measurement that cannot be
trusted.

## What was built

- **Runner, two modes.** `Runner(mode="kv"|"naive")`, default `kv`. Prefill runs the whole prompt once
  (`use_cache=True`) and leaves a `DynamicCache` on `seq.cache`. Each decode step feeds only the newest token with
  `cache=seq.cache`. The cache is cleared in a `finally`, so it is freed on normal end, error and cancel. The naive
  loop stays (`--mode naive`) as the reference.
- **transformers 5.24 names.** The forward kwarg is `cache=` (`past_key_values=` is deprecated) and the output field
  is `out.cache`. Cache layout: `DynamicCache.layers[i].keys` / `.values`, shape `[batch, kv_heads, seq, head_dim]`.
  `cache.crop` takes a negative count in 5.x.
- **Sampling** (`sampling.py`). Temperature, top-p, and `torch.multinomial` with a per-sequence seeded
  `torch.Generator` on the GPU. Temperature 0 or `None` is argmax. Top-p: softmax, sort descending, cumulative sum,
  keep tokens whose cumulative mass *before* them is below `top_p` (so the top token always survives), renormalise,
  map back to original ids. Limits are defined once: `TEMPERATURE_MAX` 2, `TOP_P_MAX` 1, `SEED_LIMIT` 2**63.
- **Server.** Honours `temperature`, `top_p`, `seed`; 422 on bad values; 400 `context_length_exceeded` when
  prompt plus `max_tokens` exceeds `max_position_embeddings` (checked before queuing; encoding moved off the worker
  with `asyncio.to_thread`); 400 when encoding raises. `usage` carries `piston_prefill_ms` and
  `piston_decode_ms_mean`. One INFO `request done` line per request.
- **Scripts.** `scripts/kv_cache_inspect.py`, `scripts/prefill_vs_len.py`.
- The golden file is still `tests/golden/m2_greedy.json`, produced by the naive loop.

**Concepts.**
- *KV cache*: the keys and values every layer computed for past tokens, kept so a new token needs compute for one
  position only. Cost of generating n tokens falls from the sum of all prefix lengths to roughly n.
- *Prefill vs decode*: prefill processes the whole prompt in one pass and sets time to first token (TTFT). Decode
  produces one token per pass and sets tokens per second.
- *GQA (grouped-query attention)*: many query heads share few key/value heads. Qwen 0.5B has 14 query heads and 2 KV
  heads, so the cache is 7x smaller than with one KV head per query head.

## Summary

| # | Finding | Caught by | Status |
|---|---------|-----------|--------|
| A | Tokenizer used from several threads ("Already borrowed" risk); encode errors were 500 | architecture-reviewer (MAJOR) | Fixed with a lock; race not reproduced |
| B | Server cleanup tests were tautological | Review | Fixed with real-Runner tests, mutation-checked |
| C | Per-request timing log never printed in the real server | Grepping benchmark logs | Fixed (`logging.basicConfig`) |
| D | `out.past_key_values` deprecated, warning in server log | Server log | Fixed (`out.cache`) |
| E | dyno plot merged piston-m2 and piston-m3 into one line | First comparison plot | Fixed, test added |
| F | Bench script: `pgrep -f` matched itself, then two loops on one port | Live | Fixed (flock, port checks); results quarantined |
| G | `nvidia-smi` memory is unreliable under WSL2 | Peak VRAM below idle + weights | Not used for memory claims; cause unknown |
| H | Prefill computed logits for every prompt position (972 MiB at 3,200 tokens) | Pre-M4 review against HF `generate` | Fixed (`logits_to_keep=1`), test added, c1 re-benchmarked |
| I | Same code benchmarked 31.8 then 36.6 tok/s within 30 minutes | Re-bench after H | Baseline taken from a consistent set beside an old-commit recheck; cause unknown |

## Predictions from Milestone 2, checked

1. **"Per-step cost roughly unchanged at 40 to 170 tokens; tok/s about 30, not a large jump."** Held. tok/s rose
   from about 29.8 to about 34.9 (+15 to +19%). The spec's "largest single speed-up of the project" did not hold for
   short prompts and replies on this machine.
2. **"The win shows above about 800 tokens."** Held. At 3200 tokens a KV decode step is 24.49 ms against 151.78 ms
   for a naive pass.
3. **"Cutting fixed overhead (fewer launches, CUDA graphs) is a separate optimisation."** Stands. The 25 to 33 ms
   floor is now nearly the whole decode step.
4. **"The golden rule needs a near-tie tolerance."** Applied (policy in `docs/benchmarking.md`). The 4 near-tie divergences are
   exactly the 4 from M2 finding 2.
5. **"Measure against `results/piston-m2/`, restarting per level."** Done.

## Benchmark: M2 vs M3

Mean of 3 runs per level, server restarted before every run, 9 runs on commit 83f831e, `git_dirty` false, 0 errors.
40 requests at c1 and c4, 64 at c16, `max_tokens` 128; every reply hit 128. Runs listed in order 1/2/3.

| c | M2 tok/s mean (runs) | M3 tok/s mean (runs) | change | M3 spread | M3 per-stream p50 | M3 TTFT p50 s | M3 e2e p50 s | M2 TTFT p50 s |
|---|---|---|---|---|---|---|---|---|
| 1 | 29.8 (28.1 / 31.3 / 29.8) | 34.9 (35.7 / 34.6 / 34.3) | +17% | 4.1% | 34.8 / 35.2 / 34.8 | 0.033 / 0.034 / 0.034 | 3.68 / 3.64 / 3.69 | 0.041 / 0.031 / 0.037 |
| 4 | 29.5 (28.5 / 29.2 / 30.8) | 33.8 (33.8 / 32.6 / 34.9) | +15% | 6.6% | 34.4 / 32.7 / 35.4 | 11.36 / 11.67 / 10.91 | 15.19 / 15.56 / 14.48 | 13.58 / 12.46 / 12.05 |
| 16 | 28.7 (28.8 / 28.1 / 29.3) | 34.1 (32.6 / 34.6 / 35.2) | +19% | 7.8% | 32.5 / 35.5 / 35.7 | 55.76 / 52.64 / 54.98 | 59.42 / 56.11 / 58.58 | 61.38 / 64.63 / 64.38 |

- M2's run-to-run spread at c1 was 10.8%, so the +17% at c1 is larger than that noise. The +15 to +19% at
  the three levels are not meaningfully different from each other.
- Decode rate by position at c1 (`results/plots/m2-vs-m3/rate_vs_position.png`): M2 fell slightly, 30.7 to 29.7
  chunks/s over 113 positions. M3 stays flat at about 35.0 to 35.9.
- Throughput is still flat across concurrency: one request at a time. TTFT still grows with queue position. That is
  Milestone 4. Other plots in `results/plots/m2-vs-m3/`.

## Prefill and decode timing

`uv run --extra engine python scripts/prefill_vs_len.py`, `torch.cuda.synchronize` timing, ms.

| Tokens | Prefill | KV decode step at that cache length | Naive full pass |
|---|---|---|---|
| 50 | 43.07 | 29.31 | 33.69 |
| 100 | 32.98 | 32.59 | 32.58 |
| 200 | 32.47 | 26.92 | 33.25 |
| 400 | 36.28 | 27.96 | 34.78 |
| 800 | 39.62 | 28.77 | 39.72 |
| 1500 | 70.18 | 23.22 | 70.43 |
| 1600 | 74.59 | 25.52 | 74.88 |
| 3200 | 152.96 | 24.49 | 151.78 |

- These Prefill and Naive full pass columns were measured before finding H: both include projecting every
  position onto the vocabulary. See H for the corrected numbers.
- Below about 800 tokens every pass sits on a 25 to 33 ms floor. It is launch/CPU-bound, as M2 found.
- Prefill grows roughly linearly above 800 (70 ms at 1500, 153 ms at 3200). So TTFT scales with prompt length.
- The KV decode step stays flat out to 3200 tokens while the naive pass reaches 152 ms. At long contexts the cache is
  about a 6x per-token win.
- Prefill at 3200 (152.96) matches the naive pass (151.78): prefill is the same computation as one naive pass.

**In-engine check during a live run** (c1, 20 requests plus 3 warm-up plus priming, prompts of 40 to 55 tokens, 128
output tokens, commit f939a81): decode step median 28.81 ms (range 27.52 to 33.03), which is 34.7 tok/s. dyno's
per-stream p50 was 34.9 tok/s. The two methods agree; M2 taught us to reconcile timings. Prefill median 32.3 ms. The
first request after start took 398.4 ms (cold start: CUDA and cuBLAS initialisation); dyno's warm-up excludes it.
dyno reported 34.0 tok/s, 0 errors.

## Cache size: by hand vs measured

Config: 24 layers, 2 KV heads, head_dim 64, fp16 (2 bytes).

- By hand: 2 (K and V) x 24 x 2 x 64 x 2 B = **12,288 B/token** (12 KiB).
- Measured (`uv run --extra engine python scripts/kv_cache_inspect.py`): `torch.cuda.memory_allocated` delta over a
  1,199-token generation was 15,050,240 B, which is **12,552 B/token**, 2% above the hand number (leftover
  activations).
- Layer 0 sequence dimension during decode: 39, 40, 41, 42, 43, so +1 per step as expected.
- A 4,096-token sequence needs about 48 MiB of cache. GQA (2 KV heads against 14 query heads) is why it is this small.

## Correctness

Policy (`docs/benchmarking.md`): two checks.

- **Strict.** KV greedy output is token-identical to `generate(use_cache=True, do_sample=False,
  repetition_penalty=1.0)` on all 20 prompts.
- **Golden file** (`m2_greedy.json`, made by the naive loop). 4 of 20 prompts differ. All are near-ties within
  `NEAR_TIE` (0.0625):

| Prompt | Position | Our top-2 margin |
|---|---|---|
| p09 | 109 | 0.0078 |
| p12 | 74 | 0.0156 |
| p18 | 60 | 0.0156 |
| p19 | 115 | 0.0000 |

These are the same 4 prompts at the same positions where M2's naive loop diverged from cached `generate` (M2 finding
2). So the KV path reproduces HF's cached arithmetic exactly. The divergence is fp16 cached-vs-uncached arithmetic,
not a bug.

Tests: full suite at 83f831e, 96 passed in 492.92 s. After the f939a81 fixes, targeted engine tests 60 passed in
473.86 s, and `tests/test_load.py` 17 passed.

## A. Tokenizer shared across threads (reviewer MAJOR)

**Expected.** Moving encoding off the worker was a pure latency win.

**What happened.** The tokenizer was now called from several threads: `encode` in the `asyncio.to_thread` pool, one per
request, and `detok.feed` on the event loop. HF fast tokenizers can raise `RuntimeError: Already borrowed` when two
threads use one instance. Encode errors also escaped as HTTP 500.

**Fix.** One `threading.Lock` on the Runner around every tokenizer call. Encode errors now return 400.

**Caveat.** The error could not be reproduced on this version (16 encode threads plus 1 decode thread, 0 errors). The
regression test is therefore not a true race detector; the lock is defensive.

**Concept.** A library object that is safe in one thread is not safe in many until its docs say so.

## B. Tautological cleanup tests (reviewer MAJOR)

**Expected.** Tests showed the server frees the cache on error and cancel.

**What happened.** The fake runner cleared `seq.cache` in its own `finally`, so the tests passed even with the
server's cleanup removed.

**Fix.** Tests with the real Runner: an error injected on forward pass 3, and a cancel mid-stream. Both assert
`seq.cache is None` and `memory_allocated` back within 1 MiB. Mutation check: replacing `seq.cache = None` with `pass`
made 3 tests fail; restored.

**Concept.** A test that cannot fail proves nothing. Break the code on purpose and see the test fail.

## C. The timing log line never printed

**Expected.** One `request done` INFO line per request in the server log.

**What happened.** None appeared. The logger `piston.server` was never configured (uvicorn configures only its own
loggers). The test used pytest `caplog`, which captures regardless of configuration, so it passed. Found by grepping
the benchmark server logs.

**Fix.** `logging.basicConfig` in `main()` (f939a81).

**Concept.** A test that captures logs proves the call happens, not that a human will see the output.

## D. Deprecated `out.past_key_values`

**What happened.** We first read the cache from `out.past_key_values`, a deprecated property in transformers 5.24 that
logs a warning. The warning showed in the benchmark server log.

**Fix.** `out.cache` (f939a81). Lesson: read the server log after a benchmark, not only the JSON.

## E. dyno plot merged two runs into one line

**What happened.** dyno grouped plot series by engine name. `piston-m2` and `piston-m3` are both `piston`, so the
first comparison plot averaged them into a single line.

**Fix.** Label by result directory when several paths are given (f939a81, test added).

## F. Benchmark tooling mistakes, twice

Cost about 10 minutes, no bad data kept.

1. The bench script's between-level wait used `pgrep -f "piston --port 8000"`. That also matched the parent
   `bash -c`, whose command text contained the same string, so the wait would loop forever. Same class as M1 finding
   11 (`pkill -f` killed its own shell).
2. To stop it, the parent shell was killed, but `bench.sh` itself survived. A second, fixed `bench.sh` then ran
   alongside it: two loops on one port. The second server failed to bind (`Errno 98`, address already in use), and
   both loops' dyno runs hit the surviving server at once. c1 run 1 showed 29/40 errors and 16 s TTFT. All those
   results were quarantined outside the repo.

**Fix.** Final script: `flock` so only one loop can run; abort if the port is busy before a level or the server dies
during startup; run `.venv/bin/piston` directly (no `uv run` wrapper PID); wait for the port to close between levels.

**Lesson.** Identify processes by a PID you started or by the port, never by matching command text. After killing,
confirm with the port and `pgrep -x` that nothing is left.

## G. `nvidia-smi` memory is unreliable under WSL2

**Expected.** dyno's peak VRAM (whole-GPU `memory.used`) would be at least idle desktop plus weights.

**What happened.** M3 recorded 1160 MiB in 7 of 9 runs and 1894 MiB in 2 of 9. That is below the idle desktop (735 MiB
earlier) plus the model weights (950 MiB allocated, 992 reserved by torch). After the runs, with nothing on the GPU,
`nvidia-smi` printed "0 MiB used, 7810 MiB free, 8151 MiB total" (used plus free is not total), while
`torch.cuda.mem_get_info` reported 1204 MiB used (includes the probe's own CUDA context). M2 recorded 2586 MiB.

**Cause.** Unknown.

**Consequence.** Treat dyno's `peak_vram_mib` under WSL2 as unreliable. Use `torch.cuda.memory_allocated` and
`mem_get_info` inside the engine for memory claims.

## H. Prefill computed logits for every prompt position

**Expected.** Prefill costs one forward pass over the prompt, and its memory is weights plus KV cache plus a little
activation memory.

**What happened.** Reading the runner against HF `generate` before Milestone 4: our prefill called
`model(ids, use_cache=True)` with no `logits_to_keep`. The model then multiplies the final hidden state of *every*
prompt position by the output matrix (the "LM head", hidden size 896 to vocabulary 151,936). That gives a
`[1, prompt_len, 151936]` fp16 tensor, about 297 KiB per prompt token, of which we read only the last row. HF
`generate` passes `logits_to_keep=1` itself (`transformers/generation/utils.py:2952`), so our strict check was
comparing against a cheaper computation. The naive loop had the same overhead on every pass.

Measured on 2026-11-28 (random token ids, median of 5, `torch.cuda.synchronize` timing, peak
`max_memory_allocated` above the weights):

| Prompt tokens | All logits | `logits_to_keep=1` |
|---|---|---|
| 50 | 50.1 ms, +16 MiB | 40.7 ms, +3 MiB |
| 1,500 | 98.9 ms, +456 MiB | 78.8 ms, +74 MiB |
| 3,200 | 218.8 ms, +972 MiB | 125.3 ms, +150 MiB |

These absolute times are higher than the "Prefill and decode timing" table above (153 ms at 3,200), a different
script and run; compare within this table only.

**Why it matters.** At 3,200 tokens the logits are 6.5 times the peak of the fixed pass, and they would use 20
times the memory of that prompt's KV cache (38 MiB). Milestone 4's admission control caps cached tokens to prevent
out-of-memory crashes, but the logits were the larger term: 16 long prompts prefilled together, or one prompt near
the 32k limit the server accepts (about 9.3 GB of logits), would not fit in 8 GB.

**Fix.** `LOGITS_TO_KEEP = 1` in `runner.py`, passed on every forward in both modes. Greedy outputs did not change:
the naive loop still matches the golden file exactly, both strict checks pass, and KV against golden shows the same 4
near-ties. Test `test_every_forward_keeps_only_last_position_logits` records the logits shape of every pass;
setting the constant to 0 (keep all) makes both cases fail. Re-benchmark at c1 (3089143): 36.6 tok/s, TTFT p50 0.031 to 0.033 s, the same within noise as the pre-fix commit. At 40 to 55-token prompts the saving is about 1 ms of prefill, so the fix is about memory and long prompts, not this benchmark. See finding I for how that baseline was obtained.

**Concept.** The *LM head* turns the final hidden state into one score per vocabulary token. It is one of the
largest matrices in a small model (136M of Qwen 0.5B's 494M parameters, tied with the input embedding), and only the
position that predicts the next token needs it. Prefill needs every position's keys and values, not every
position's logits.

## I. The machine drifted 15% within half an hour

**Expected.** The c1 re-bench after H would match M3 (34.9 tok/s) or beat it slightly.

**What happened.** First three runs on 3089143: 32.6 / 30.7 / 32.1 tok/s, and the in-engine decode step median rose
to 31 to 33 ms (28.8 in the M3 live check). The decode path's only change is a no-op slice, so this looked wrong. An
interleaved A/B in one process (alternating with and without `logits_to_keep`, 60 rounds) put the code's effect on
decode at +0.19 ms, under 1%. The pre-fix commit c8d0959, benchmarked straight after, gave 31.4, then 36.7, 36.9:
slow, then fast. 3089143 again: 36.0 / 36.6 / 37.3. Decode step medians tracked tok/s in every run (32.7 ms at
31.4 tok/s, 25.6 ms at 37.3).

**Cause.** Not identified. The same code moved 15% with nothing changed in the repo. Candidates: laptop power or
thermal state, GPU clock policy under WSL2, other Windows load. Afterwards the GPU sat at P8 idle, 63 C, on AC power.

**What we did.** The M4 baseline at c1 is the last set (36.6 tok/s, 3.6% spread), measured minutes after c8d0959's
matching fast-phase runs. The slow-phase runs are kept in `results/m3-drift/`, not in the baseline directory.

**Lesson.** A between-commit comparison is only fair if the machine is in the same state for both. When a change
should not affect a number but does, A/B it interleaved in one process before believing the benchmark, and re-run
the old commit back-to-back. For M4: log the in-engine decode step (it tracks tok/s), and benchmark the old and new
commits in the same session.

## Still unexplained

- **15% machine drift at c1 within 30 minutes** (I).

- **`nvidia-smi` memory readings under WSL2** (G).
- **50-token prefill 43 ms against 33 ms at 100.** It is the first row of the script, so probably warm-up, but not
  verified. Same pattern as M2's "seq 1 slower than seq 50".
- **"Already borrowed" not reproduced** (A). The lock is defensive.

## Implications and predictions for Milestone 4

- The decode step is 23 to 33 ms almost regardless of length: launch-bound. Batching B sequences into one forward
  should cost close to one step at small B, so throughput should rise nearly linearly with concurrency until compute
  or memory bandwidth binds. Prediction: c4 well above 100 tok/s, c16 several hundred. Check with dyno.
- `DynamicCache` is per sequence (batch 1). Batching needs per-sequence lengths: padding, attention mask and position
  ids, or a hand-managed cache. Read the transformers 5.24 cache docs first (`cache=` kwarg, `layers[i].keys/values`,
  `crop` with a negative count).
- fp16 batched results will not be bit-identical to batch 1, so the golden policy's near-tie rule is needed for the
  batched path too.
- Follow-up from review: move `Sequence` out of `server.py` into `piston/sequence.py`; `seq.cache` is typed `object`.
- KV memory is about 12 KiB/token, so 16 sequences of 256 tokens is about 48 MiB. Memory is not the limit at this
  scale.
- Measure against `results/piston-m3h/` at c1 (36.6 tok/s, after finding H) and `results/piston-m3/` at c4/c16, one
  `dyno run --concurrency <c>` per level, server restarted every run. Given finding I, re-run the M3 commit in the same
  session as M4 before claiming a speed-up.
- Done before M4 (3089143): `Sequence` lives in `piston/sequence.py` with `cache: DynamicCache | None`; every forward
  passes `logits_to_keep=1` (finding H). Batched prefill must keep doing so.
