# Milestone 2 findings: the naive generation loop behind a streaming endpoint

Date: 2026-11-27. Model: `Qwen/Qwen2.5-0.5B-Instruct`, float16, transformers 5.24.1, sdpa attention, RTX 5060 Laptop
(8 GB), WSL2. Code: commit c6a76af. Numbers: `docs/measurements.md`, raw JSON in `results/piston-m2/`, plot
`results/plots/rate_vs_position.png`.

Each finding says what was expected, what happened, the cause, the fix, and the concept behind it. Findings 1 to 3
are about correctness, 4 to 6 about speed and load, 7 to 9 came from code review, 10 is a tooling mistake.

## What was built

- **Runner.** A hand-written loop: tokenise, run the full model on the whole sequence, take the argmax of the last
  position's logits, append, repeat. No KV cache: every new token recomputes every earlier token. Runs under
  `torch.inference_mode`. Per-request state (output ids, finish reason, cancelled flag) lives in a `Sequence`
  dataclass, not on the runner, so Milestone 4 can hold many at once.
- **Incremental detokenizer.** Turns token ids into text deltas for streaming (finding 7).
- **Server.** FastAPI, OpenAI-style streaming: a role chunk, content deltas, a finish chunk, a usage chunk (empty
  `choices`), then `[DONE]`. One GPU worker thread takes jobs from a `queue.Queue` and hands tokens back to the
  asyncio event loop with `loop.call_soon_threadsafe`. Chat-template encoding runs in the worker, off the event loop.
- Start with `uv run piston --port 8000`. Load-test with `dyno` exactly as for Ollama.

**Concepts.**
- *Greedy / argmax decoding*: always pick the single highest-scoring next token. No randomness, so the output is a
  deterministic function of the weights and the arithmetic.
- *KV cache*: the per-layer keys and values of past tokens, kept so a new token only needs one position of compute.
  Not built yet (Milestone 3). Without it, generating n tokens costs the sum of all prefix lengths.
- *SSE (server-sent events)*: HTTP response that stays open and sends `data: ...` lines as they are produced. This is
  how tokens reach the client one by one.

## Summary

| # | Finding | Caught by | Status |
|---|---------|-----------|--------|
| 1 | First divergence from `generate` was `repetition_penalty`, not fp16 | Golden test | Fixed (`repetition_penalty=1.0`) |
| 2 | 4 of 20 prompts diverge from cached `generate` at near-ties | Golden test | Gate changed to `use_cache=False` |
| 3 | Golden file is a regression pin, not proof | Reasoning | Documented |
| 4 | Decode rate does not fall as the reply grows | Benchmark | Explained: CPU/launch-bound |
| 5 | Throughput flat across concurrency, TTFT linear in queue | Benchmark | Expected, confirmed |
| 6 | Dirty-tree runs and the 5% pre/post-fix gap | Re-run on clean commit | Noise |
| 7 | Detokenizer was O(n^2) and fragile | Design review | Replaced with offset window |
| 8 | Worker thread died with the event loop (BLOCKER) and 3 MAJORs | architecture-reviewer | Fixed |
| 9 | Disconnect polling starved by a fast producer | Review, then test | Fixed |
| 10 | `torch.profiler` reported 0 CUDA time under WSL2 | Live | Used CPU-issue vs wall timing |

## 1. The first divergence blamed on fp16 was `repetition_penalty`

**Expected.** Greedy output of our loop token-identical to `transformers.generate(do_sample=False)`.

**What happened.** The first attempt diverged at position 1, the second generated token.

**Wrong hypothesis.** fp16 rounding. Rounding noise should show up late and rarely, not at the second token on the
first prompt, and the hypothesis was written down before it was checked.

**Cause.** Qwen's `generation_config` sets a `repetition_penalty` of 1.1 (plus `do_sample: true`, temperature 0.7, top_p 0.8, top_k 20), and `generate` applies it even with
`do_sample=False`. Our loop did not.

**Fix.** Pass `repetition_penalty=1.0` to the reference.

**Concept.** `generate` is not "the model's argmax". It is the model plus the checkpoint's default sampling config.
A reference must have every default pinned. Also: an early divergence points at a logic difference, a late one at
numerics.

## 2. Four of 20 prompts diverge from cached `generate`, all at near-ties

**Expected.** After finding 1, all 20 prompts identical.

**What happened.** Against default (KV-cached) `generate`: 16 identical, 4 diverge. Each divergence is where our
top-2 logits are almost equal:

| Prompt | Position | Our top-2 margin |
|---|---|---|
| p09 | 109 | 0.0078 |
| p12 | 74 | 0.0156 |
| p18 | 60 | 0.0156 |
| p19 | 115 | 0.0000 (exact tie) |

**Cause.** fp16 has about 3 decimal digits. For logits between 16 and 32 the spacing between adjacent fp16 values
(one *ulp*, unit in the last place) is 0.0156, so these margins are 0 to 1 ulp. The cached path runs different
matmul shapes (one row instead of the whole sequence), which changes the summation order and so the last bit. A
*near-tie* plus a last-bit change flips the argmax, and after one different token the rest of the text differs.
Both engines are "right".

**Fix.** The correctness gate is `generate(use_cache=False)`, which does the same computation as ours: token-identical
on all 20 (passes). A second test compares to cached `generate` and accepts a flip only where the margin is at most
0.0625 (passes).

**Implication for Milestone 3.** Our own KV cache is a different matmul shape again and will flip at near-ties
against the M2 golden. Decide then between a near-tie tolerance (as above) and an fp32 reference.

## 3. The golden file is a pin, not a proof

`tests/golden/m2_greedy.json` was produced by our loop. It catches later regressions. It does not show the loop is
correct; the comparison with `generate(use_cache=False)` does.

## 4. Decode rate does not fall with position

**Expected.** The spec says tokens per second fall as the reply grows, because every step recomputes a longer
sequence (quadratic total cost).

**What happened.** c1 decode rate in 8-chunk windows was nearly flat. Pre-fix run: 31.8 tok/s at position 1 to 30.9
at position 113. Post-fix: 30.0 to 29.9. Final three clean runs pooled: 30.7 (pos 1), 30.3 (pos 57), 29.7 (pos 113).
See `results/plots/rate_vs_position.png`.

**Check.** Time for one forward pass on random ids, `torch.cuda.synchronize`, p50 of 15:

| Sequence length | 1 | 50 | 100 | 200 | 400 | 800 | 1600 | 3200 |
|---|---|---|---|---|---|---|---|---|
| ms per pass | 32.2 | 26.2 | 26.7 | 32.9 | 34.9 | 41.9 | 76.6 | 156.7 |

Our sequences are about 40 to 170 tokens, inside the flat part. The quadratic growth only shows above about 800.

**Cause.** At this length the pass is not limited by compute or memory bandwidth. At sequence 100, CPU time to
*issue* one pass was 38.06 ms against 38.11 ms wall time including the sync: the GPU finishes as soon as the CPU
stops submitting. The weights are about 1 GB; at about 448 GB/s that is 2 to 3 ms of memory traffic. The rest is
Python plus *kernel launch overhead* (each of 24 layers launches many small GPU kernels, each costing microseconds
of CPU time). A pass that waits on the CPU is *CPU-bound* (or launch-bound); one that waits on reading weights is
*memory-bound*.

**Consequence.** The recompute waste is real but hidden under a fixed per-pass cost. The same cost will also limit
Milestone 3 (see Implications).

## 5. Queueing: throughput flat, time to first token linear

One worker, one request at a time, so extra clients just wait. Final results, mean of 3 runs, server restarted
before every run, commit c6a76af, `git_dirty` false:

| Concurrency | piston tok/s (runs, spread) | Ollama tok/s | Ratio | piston TTFT p50 per run | piston e2e p50 |
|---|---|---|---|---|---|
| 1 | 29.8 (28.1 / 31.3 / 29.8, 10.8%) | 140.0 | 4.7x slower | 41 / 31 / 37 ms | 4.35 s |
| 4 | 29.5 (28.5 / 29.2 / 30.8, 7.9%) | 352.9 | 12.0x | 13.58 / 12.46 / 12.05 s | 16.94 s |
| 16 | 28.7 (28.8 / 28.1 / 29.3, 4.3%) | 684.3 | 23.8x slower | 61.4 / 64.6 / 64.4 s | 67.94 s |

Per-stream tok/s: 30.0, 29.7, 29.0. 0 errors in all 9 runs; every request produced 128 tokens and ended on `length`.
Ollama's baseline TTFT p50 was 44 / 75 / 111 ms at the same levels.

c16 TTFT of about 61 s is about 15 requests ahead times about 4 s each. Throughput does not scale with concurrency
because nothing is batched; that is Milestone 4.

## 6. Dirty-tree runs and the 5% gap

Early runs were made on a dirty tree, one run each, before the review fixes: c1 30.9, c4 29.5, c16 29.1 tok/s. After
the fixes, still dirty: 29.3, 28.9, 27.9. Same work both times (5120 tokens, 5120 chunks). The 5% difference is
inside the 10.8% run-to-run spread at c1, so it is noise, not the fixes. The recorded numbers are the clean-commit
mean of 3 in finding 5.

## 7. The detokenizer

**Expected.** Decode the full output each token and send the new suffix.

**What happened (design review).** That is O(n^2) in reply length, and slicing by length breaks if
`clean_up_tokenization_spaces` rewrites earlier text.

**Fix.** `IncrementalDetokenizer` uses a `prefix_offset` / `read_offset` window (the vLLM and TGI approach): decode
only the last few tokens twice, with and without the newest ones, and emit the difference. If the text ends in an
incomplete character (the replacement character U+FFFD), hold it back until later tokens complete it. Settings:
`skip_special_tokens=True`, `clean_up_tokenization_spaces=False`.

**Test.** The concatenated stream equals the full decode on all 20 golden sequences, punctuation and multibyte text.
No emoji in the Qwen vocabulary splits across tokens (one token for the smiling face), so the hold-back test uses a
cuneiform sign with ids [151268, 222].

**Concept.** One token is not one character: UTF-8 characters can span several byte-level tokens, so a token's
decoded text can be a partial character.

## 8. Review findings fixed

The architecture-reviewer found:

- **BLOCKER: the worker thread dies when the event loop closes.** `call_soon_threadsafe` raises `RuntimeError` on a
  closed loop, and it was re-raised inside an `except`, killing the single worker, so every later job hung. Fixed
  with a `_post` helper that swallows that error.
- **MAJOR: non-streaming requests never noticed a disconnect.** Starlette does not cancel plain handlers when the
  client leaves, so the GPU kept generating. Fixed by polling `request.is_disconnected()` every 0.25 s.
- **MAJOR: a mid-stream error left a truncated stream with no error event.** Fixed with an in-band error chunk and
  `[DONE]`.
- **MAJOR: `finish_reason` was mutable state on the shared runner.** Breaks as soon as two requests exist. Moved into
  `Sequence`.

**Concept.** *Event loop blocking*: asyncio runs all coroutines on one thread, so any blocking call stalls every
connection. Model work therefore lives in a separate thread, and crossing back must use thread-safe calls.

## 9. Tooling mistake: the first disconnect poll was starved

The first version polled for disconnect only when the token queue timed out. A fast producer never lets the queue
time out, so the poll never ran. The fix polls on a timer (0.25 s) regardless of queue traffic. Lesson: a check that
runs only on the idle path does not run under load.

## 10. Tooling mistake: `torch.profiler` shows no GPU

`torch.profiler` reported 0 CUDA time and 0 kernel launches under WSL2 (CUPTI is probably unavailable). The finding 4
diagnosis therefore uses plain timing: CPU time to issue a pass against wall time with a sync.

## Still unexplained

- **Sequence length 1 (32.2 ms) is slower than 50 (26.2 ms) and 100 (26.7 ms).** Not investigated.
- **Two peak-VRAM outliers.** Peak VRAM is whole-GPU `memory.used`, including the desktop. It was 2586 MiB in 7 of 9
  runs, 3214 MiB (c1 run 2) and 3322 MiB (c16 run 1) in the others. Likely desktop or other usage; not verified.
- **Microbench versus profile.** The microbench gives 26.7 ms at seq 100 but the issue-vs-wall check gave about 38 ms
  at seq 100. Different harnesses; not reconciled.

## Implications and predictions for Milestone 3

- Per-step cost with a KV cache should be roughly unchanged at 40 to 170 tokens, because the step is launch-bound,
  not compute-bound. Predict tok/s of the same order (about 30), not a large jump. The win shows on long prompts and
  replies (above about 800 tokens, where the naive pass grows to 76.6 ms at 1600 and 156.7 ms at 3200).
- Cutting the fixed overhead (fewer launches, CUDA graphs) is a separate, later optimisation.
- Measure with `dyno` against `results/piston-m2/`, restarting the server before every level.
- The golden rule needs a near-tie tolerance or an fp32 reference (finding 2).
