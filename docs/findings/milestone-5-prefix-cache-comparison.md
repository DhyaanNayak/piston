# Milestone 5 findings: prefix caching, and piston against llama.cpp and vLLM

Date: 2026-11-28 (one session, 11:13 to 14:02; baseline rerun and audit corrections 15:42 to 16:14, see
"Addendum"). Model: `Qwen/Qwen2.5-0.5B-Instruct`, float16 in every engine. RTX 5060
Laptop (8 GB), WSL2. Engine code: commit 27df557. Numbers: `docs/measurements.md`; raw JSON in `results/m5/<stage>/`
and `results/m5/profile_decode_step.json`; charts from `scripts/plot_m5.py` in `results/plots/m5/`, plus dyno's own
plots in `results/plots/m5/{standard,shared_prefix}/`.

Each finding says what was expected, what happened, the cause, the fix, and the concept behind it. Sections marked
*hypothesis* were not tested.

## Setup

- **Engines.** piston M2 naive (67fdab1), M3 KV cache (d755783), M4 batching (7b31442), M5 prefix cache (27df557,
  `--prefix-cache-tokens` default 16384, 0 = off). Old piston commits ran from detached worktrees via `PISTON_SRC`;
  dyno's `git_commit` field is 27df557 for all runs, the engine commit is in the engine label.
  llama.cpp b12823 (official CUDA 12.8 build): `llama-server -ngl 99 -np 32 -c 65536 --cache-ram 0`.
  vLLM 0.34.0 (torch 2.14 cu130, FLASH_ATTN on sm_120): `vllm serve --dtype float16 --gpu-memory-utilization 0.35
  --max-model-len 4096` (prefix caching, chunked prefill and CUDA graphs are on by default).
- **Workloads.** *standard*: `src/dyno/prompts.jsonl`, 20 short user prompts, no system message. *shared_prefix*:
  `src/dyno/workloads/shared_prefix.jsonl`, one support-policy system prompt (rendered system turn 1037 tokens, whole
  prompts about 1073 tokens) plus 20 questions that demand long answers. Its warm-up file shares the system prompt but
  not the questions; this fixes the M1 known limit "warm-up reuses measured prompts".
- **Protocol.** Closed-loop dyno, `max_tokens` 128, 3 warm-up requests (from separate warm-up files), 3 runs per
  level at concurrency 1/4/16/32, engine restarted before every run (`scripts/bench_engine.sh`), one engine on the GPU
  at a time. Every run: 0 errors, `git_dirty: false`, and every request produced exactly 128 tokens (checked per
  request). M2 and M3 are serial, so only c1/4/16 were run for them.
- **Metrics.** tok/s = dyno's summary throughput (server-reported token counts), mean of 3 runs. Spread =
  (max - min) / mean. TTFT pXX = mean over the 3 runs of each run's percentile (sorted value at index round(p/100 x (n-1)), the scripts/gap_summary.py convention) of `t_first - t_send`.
  *TTFT* is time to first token, what the user feels as "it started answering". p50 is the median request, p90 the
  request that is slower than 90% of the others.
- **Deviations from the plan.** llama.cpp uses 32 slots (plan: 16) so c32 is a real 32-way run; vLLM uses
  `--gpu-memory-utilization 0.35` (plan: 0.7), which is enough (1.37 GiB of KV cache for a 0.5B model).

## Summary

Standard workload, tok/s (mean of 3; run-to-run spread is in `docs/measurements.md`):

| Engine | c1 | c4 | c16 | c32 |
|---|---|---|---|---|
| piston M2 naive | 35.6 | 34.7 | 34.7 | n/a |
| piston M3 KV cache | 39.7 | 39.0 | 39.3 | n/a |
| piston M4 batching | 39.9 | 134.0 | 497.8 | 862.1 |
| piston M5 | 38.0 | 131.4 | 490.7 | 870.4 |
| llama.cpp b12823 | 136.8 | 294.2 | 439.1 | 494.7 |
| vLLM 0.34.0 | 248.8 | 996.9 | 3492.0 | 6110.4 |

Shared-prefix workload, tok/s, with TTFT p50 / p90 in ms:

| Engine | c1 | c4 | c16 | c32 |
|---|---|---|---|---|
| piston cache on | 37.8 (40 / 45) | 131.7 (101 / 115) | 501.6 (145 / 155) | 852.8 (205 / 257) |
| piston cache off | 38.6 (47 / 49) | 127.9 (121 / 132) | 405.1 (130 / 766) | 657.2 (134 / 1535) |
| llama.cpp | 138.8 (26 / 29) | 317.7 (60 / 71) | 475.5 (116 / 179) | 523.9 (182 / 399) |
| vLLM | 246.9 (18 / 22) | 953.2 (29 / 34) | 2713.9 (60 / 86) | 4922.6 (80 / 142) |

- Prefix cache: +24% tok/s at c16 and +30% at c32, no change at c1/c4. Median TTFT gets *worse* (145 vs 130 ms at
  c16, 205 vs 134 at c32), the tail gets far better (p90 155 vs 766, 257 vs 1535).
- On the standard workload M5 equals M4 within noise (diffs -4.8% to +1.0%, spread up to 14.4%); the cache never hits.
- vLLM is 6.5x / 7.6x / 7.1x / 7.0x piston M5 at c1/4/16/32. llama.cpp is 3.6x piston at c1 but 0.57x at c32
  (confirmed by a same-session rerun with Ollama alongside, see Addendum).
- The gap is mostly launch-bound decode: the CPU needs 24 ms to issue the step's about 4045 aten ops, the GPU
  finishes as soon as issuing stops, and the time does not change with batch size. In the live server the c32 step
  is 32 to 33 ms, so about 9 ms there has another cause (finding F).

Per-level tables with all runs: `docs/measurements.md` and `results/m5/`.

![throughput, all engines](../../results/plots/m5/throughput_log.png)

Log y-axis. The two piston M2/M3 lines are flat (serial); M4/M5 climb with concurrency; llama.cpp flattens after c4;
vLLM stays about 7x above piston at every level.

## What was built: the prefix cache

- **Prefix caching** reuses work between requests that start with the same tokens. The **KV cache** (M3) stores each
  token's attention keys and values so a decode step does not recompute the past; a prefix cache keeps the KV of a
  shared prompt start (here the system prompt) so a new request prefills only the tokens after it.
- Key = the rendered system turn only (not arbitrary token prefixes). One entry for this workload: 1037 tokens, 12
  KiB per token, about 12 MiB. A hit copies the stored KV into the request's cache and prefills the suffix (about
  33 to 35 tokens per request instead of 1073).
- Limits: requests without a system message get Qwen's default system turn but `prefix_len` 0, so they are not
  cached; no multi-turn history reuse; a cold burst is all misses (first group).
- Cache stats at c16, run 1: hits=82, misses=1, reused_tokens=85034, 1 entry of 1037 tokens.

## Findings

### A. Admission counted the full prompt (review, MAJOR)

**Expected.** A cache hit makes prefill cheap, so many hit requests should share one prefill forward.
**Happened.** Admission budgeted the full prompt length (about 1073 padded tokens against `--max-prefill-tokens`
2048), so even a hit counted as 1073 tokens and only one request was admitted per scheduler turn: 1 row per forward.
**Fix.** Admission counts only the suffix of hit rows. **Concept.** A budget must charge what the work really costs;
budgeting the pre-optimisation cost silently cancels the optimisation. This is the fix that produced the c16/c32 gain
(finding D).

### B. A NaN row stored a poisoned prefix (review, MAJOR)

**Happened.** A request whose prefill produced non-finite values could still insert its KV into the prefix cache,
so every later request that hit that entry would inherit the poison. **Fix.** Only rows with finite logits
store their prefix (`_prefill_group` in `scheduler.py`). **Concept.** A cache turns one bad result into many; validate before you store, as with the NaN
logits of M4 finding D.

### C. A failing cache entry was retried forever (review, MAJOR)

**Happened.** If using an entry raised, the entry stayed in the cache and the next request tried it again and failed
again. **Fix.** A failing entry is discarded (`PrefixStore.discard`), so a retry cannot hit it again. **Concept.** A cache
must be able to evict what is broken, not only what is old. Failure-path tests are required for every engine change
(`docs/benchmarking.md`); M2 had the same lesson.

### Workload fix: answers stopped early

First draft of the shared-prefix questions: answers ended at 11 to 66 tokens, so `max_tokens` 128 was not reached
and tok/s would have mixed unequal work. Questions were rewritten to demand long answers; now every request emits
exactly 128 tokens (checked per request, all runs). **Concept.** Equal output length is part of a fair benchmark,
and "all requests hit the limit" is a check you can script.

### D. Cache on vs off: median worse, tail better

*Added 2026-11-29:* a control separating the cache from batched prefill shows the throughput gain needs both
(cache alone +4 to 5%, batching alone +1%). See `docs/findings/plan-checks.md`, section 5.

**Expected (perf reviewer).** c16 TTFT p50 on about 120 to 200 ms vs off 450 to 550 ms; c1 on 40 to 50 vs off 45 to
55 ms.
**Happened.** c1: 40 vs 47 ms (held). c16 off p50 was 130 ms, not 450 to 550 (wrong); p90 766 ms (the tail matched).
On: p50 145, p90 155. c32: off 134 / 1535, on 205 / 257.

![cache on vs off](../../results/plots/m5/prefix_on_off.png)
![TTFT, shared prefix, all engines](../../results/plots/m5/shared_prefix_ttft.png)

**Cause, from server logs.**
- *Off*: every prefill forward has rows=1 and about 1073 tokens, median `prefill_ms` 41.2. The admission budget fits
  one prompt per turn. **Closed-loop desync**: in a closed-loop generator each client sends its next request when its
  last one finishes, so after the first burst clients drift apart (about 73 ms apart here). Rounds 1 to 3 (75% of
  requests) therefore arrive one at a time and see a flat TTFT of about 125 to 130 ms. The p90 is the start burst
  (round 0): 16 or 32 requests arrive within 7 to 17 ms and are prefilled serially at 41 ms each. c16 round-0 TTFT
  78 to 1112 ms; c32 135 to 2252 ms (max 2474).
- *On*: admission counts suffixes, so many hits share a forward. c16 histogram of rows per forward {1: 5, 15: 5},
  about 290 tokens per forward; c32 1 to 31 rows, about 400 tokens per forward on average, max 1136. Median
  `prefill_ms` 46 (c16) and 66 to 83 (c32). Clients stay near lockstep, and each group member waits for the group's
  forward plus the first decode step at batch 16 to 32. TTFT is uniform: c16 134 to 152 ms, c32 195 to 240 ms. So the
  median is higher than off (everyone waits for the group) and the tail much lower (nobody waits behind 30 serial
  prefills).
- *Throughput*: suffix-only prefill is about 33 to 35 tokens per request instead of 1073, hence +24% and +30%.
- *c1 saving is small*: a live c4 check showed a steady-state hit prefill of median 33.4 ms (min 31.6) vs about 41 ms
  for a full 1073-token prefill. A 35-token forward still pays the roughly 30 ms launch floor (M3/M4).

**Concept.** A median hides a start-up burst: closed-loop load generators desynchronise, so the median measures the
steady state and the p90 the first wave. Report both. The prediction failed because it assumed all requests queue
like the first burst. An open-loop generator (fixed arrival rate) would not desynchronise; see Implications.

### E. Comparison with llama.cpp and vLLM

**Expected (M4).** piston at c16/c32 would be well below vLLM.
**Happened.** vLLM is 7.0x to 7.6x piston at c4 and above (6.5x at c1). llama.cpp beats piston by 3.6x at c1 and 2.2x
at c4, then falls behind: 0.89x at c16, 0.57x at c32.
- llama.cpp scaling is almost linear in slots: per-slot ms/token median 7.2 (c1), 11.8 to 14.3 (c4), 35.1 to 35.9
  (c16), 63.1 to 64.1 (c32). c x 1000 / ms predicts 138, 446 to 455, 499 to 507 tok/s at c1/c16/c32, equal to
  measured. About 1.8 ms marginal per extra slot: batching amortises little. The first hypothesis, per-sequence
  attention with `kv_unified=false`, was **tested and is wrong**: `-kvu` gave 491.6 tok/s at c32 against 477.8 for a
  control run minutes earlier (Addendum). Cause still unknown; f16 small-batch matmul is an untested guess.
- llama.cpp c4 spread 19.3% (269.2 / 326.0 / 287.2) while c1/c16/c32 spread 1 to 2%. Logs: run 1 was a cold start (38-token
  prompts prefilled in about 1255 ms, early slots 26 ms/token vs about 10, total prefill 5959 ms vs about 1600 in runs
  2 and 3). Per-token medians 14.3 / 11.8 / 13.8 ms predict 279 / 340 / 290, measured 269 / 326 / 287. This is not an
  Ollama-style level-order effect (engines restart every run); 3 warm-up requests look insufficient for llama.cpp
  at c4, *hypothesis, unproven*.
- vLLM prefix cache works: in a separate short c4 shared-prefix run (not timed), `/metrics` showed
  `prefix_cache_queries_total` 28973, `hits_total` 26624 (91.9% of prompt tokens).
- vLLM drops 22% at c16 and 19% at c32 from standard to shared-prefix, c1 equal. *Hypothesis:* KV reads per decode
  step, 12,288 B/token x 32 x 1100 = about 430 MB per step, about 1.1 ms at about 400 GB/s; the implied step is 5.2 ms
  (32 / 6110) vs 6.5 ms (32 / 4923). Not excluded: suffix prefills interleaved with decode.
- piston's decode step does not depend on context length: median per-request `decode_step_ms_mean` at c32 is 33.0
  (standard, 47-token prompts), 32.9 (cache on) and 31.8 ms (cache off, 1073-token prompts); at c1 24.9 / 25.3 /
  24.9. Confirms M3/M4.

### F. Where the gap comes from: the decode step is launch-bound

Measured with `scripts/profile_decode_step.py --steps 30` (text `~/bench-logs/m5/profile.txt`, JSON
`results/m5/profile_decode_step.json`), context about 1100 tokens:

| B | decode_batch issue | forward wall | cuda-Event | choose_tokens | scheduler._step | aten ops | issue CPU per op |
|---|---|---|---|---|---|---|---|
| 1 | 23.96 ms | 24.68 | 24.61 | 0.35 | 24.34 | 4087 | 5.9 us |
| 16 | 24.53 | 25.53 | 25.46 | 0.33 | 25.85 | 4087 | 6.0 us |
| 32 | 23.41 | 24.17 | 24.11 | 0.40 | 25.95 | 4045 | 5.8 us |

The step costs the same at B=1, 16 and 32. **Launch-bound** means the GPU finishes each small kernel faster than the
CPU (Python plus PyTorch dispatch) can issue the next one, so the GPU waits and the step time is the CPU issue time.
The evidence is two measurements: issue time is almost all of the synchronised wall time (23.41 of 24.17 ms at
B=32), and neither changes with batch size. The "5.8 us per op" column is the issue time divided by the op count
(about 4045), so it describes the step and is not separate evidence. That is why batching is nearly free (M4) and why
a bigger batch buys throughput.

**The live server is slower than this profile at high concurrency** (audit correction). The profile runs the
scheduler without the HTTP server and shows 24 to 26 ms at every batch size. In the benchmark runs the server's own
`decode_step_ms_mean` is 24.9 ms at c1 but 33.0 ms at c32, and throughput implies about 36.8 ms per step at c32
(32 rows / 870.4 tok/s) once prefills and bookkeeping are included. So about 9 ms of the c32 step, roughly a quarter,
is not in the profile. *Hypothesis, untested:* the event-loop thread that encodes and writes 32 streams holds the GIL
(Python's one-thread-at-a-time interpreter lock) while the GPU thread is trying to issue launches (M4 finding H made
the same guess at c1).

Breakdown at B=32 (the profiled step takes 62.23 ms because the profiler itself slows issue; use the shares, not the
milliseconds): decoder layers 91.6% (inside: attention 49.8% = q/k/v/o projections 20.3% + rotary/cache cat/sdpa
29.5%; RMSNorm 21.8%; MLP 12.1%; residual adds 7.9%), sampling 2.2%, mask/position bookkeeping 3.2%, embedding 0.5%,
rotary 0.9%, lm_head 0.1%, python/other 1.2%. Top ops by count: `addmm` x72, `mul` x222, `mm` x97, `copy_` x108,
`add` x145, `cat` x99.

**The plan's four candidate causes, ranked by evidence:**
1. **Compiled or fused kernels / graph replay (main cause).** 4045 launches per step is the number. vLLM's implied
   step is about 5.2 ms at B=32 against piston's 24 to 33. Its design (not measured here): CUDA graphs replay the whole
   step from one launch, fused kernels (RMSNorm plus residual, fused rotary, FlashAttention over paged KV), and no
   per-step Python. llama.cpp's 7.2 ms/token at c1 comes from a compiled C++ graph with far fewer launches (its design,
   not measured). RMSNorm (21.8%) and residual adds (7.9%) are unfused elementwise chains and are the cheapest targets.
2. **Per-step Python in the scheduler.** Small: `scheduler._step` minus forward wall minus sampling is 25.95 - 24.17 -
   0.40 = 1.38 ms at B=32 (about 5%).
3. **Cache copies on membership change.** Cannot be ranked from this profile; the profile is steady-state. `aten::cat`
   runs 99 times per step; 48 are probably the per-layer K/V appends (24 layers x K and V), *not verified in the
   JSON*, so do not claim it.
4. **Prefill blocking decode streams (M4 G).** Not part of the decode step; it affects the tail, which finding D shows
   moving with the admission policy.

**Concept.** *CUDA graphs* record a sequence of GPU launches once and replay it with a single launch, removing the
per-kernel CPU cost. *Paged attention* (vLLM) stores KV in fixed-size blocks so memory is not reserved per
max-length sequence and prefixes can be shared by block. Both are vLLM's known designs; we did not run them in
isolation.

### G. The 26.7 vs 38 ms decode step is probably profiler inflation

M2/M3 never reconciled a 26.7 ms step with a 38 ms figure. The profile now shows B=1 issue 24.13 ms, wall 24.91,
cuda-Event 24.84 (sanity run), while the profiled step at B=1 is 78.57 ms. The 38 ms was likely profiler or harness
inflation. Strength: consistent with these numbers, not re-run with the old script.

## Predictions from M1 to M4, checked

| Prediction | Result |
|---|---|
| M4: prefix caching helps little with dyno's prompts (prefill 30 to 40 ms, launch-bound) | **Held** for c1 (TTFT 47 to 40 ms, -15%) and for the standard workload (M5 = M4 within noise, cache hits 0). The gain at c16/c32 came from admission batching, which it did not anticipate. |
| M4: c32 about doubles c16 in static; continuous gains less | **Held.** 862.1 / 497.8 = 1.73x. |
| M4: the 1760-token c32 group forward may not be launch-bound | Decode step 33.0 ms at c32 vs 24.9 at c1 (m5-std logs): mostly still launch-bound; c32 p50 TTFT 168 ms. |
| Perf reviewer (this run): c16 off p50 450 to 550 ms | **Wrong:** 130 ms (closed-loop desync, finding D). p90 766 ms matched the idea. c1 on 40 to 50 vs off 45 to 55: held (40 vs 47). |
| M1: check whether plain llama-server shows Ollama's level-order effect | No: restarts every run; the c4 spread has a cold-start cause (finding E). |
| M1: warm-up reusing measured prompts will favour prefix-caching engines | Fixed by `dyno --warmup-prompts` (df0b2a5); priming requests also use warm-up prompts. |
| M2/M3: 26.7 vs 38 ms step never reconciled | Probably profiler inflation (finding G). |

## Tooling notes

- vLLM's compile cache cut a restart to about 9 s; the first start is far slower. `bench_engine.sh` waits up to 600 s.
- A vLLM server started under `setsid` during install was left running as a ghost and held the GPU. `bench_engine.sh`
  tracks the PID it started and its children (`pgrep -P`), never command text, and aborts if the port stays busy.
- llama.cpp `-c` is the total context shared by all slots: `-c 65536 -np 32` = 32 slots x 2048. `--cache-ram 0`
  disables the host prompt cache so slots only reuse their own (`cache_prompt` is on by default).
- `torch.cuda.Event` timing works under WSL2 and agrees with synchronised wall time within 0.1 ms; only
  `torch.profiler`'s GPU side is blind (no CUPTI, so "launch events 0").
- `nvidia-smi` memory is still unreliable here (M3 finding G); no VRAM claims are made from dyno's `peak_vram_mib`.

## Still unexplained

- **Why llama.cpp batches so poorly** (1.8 ms per extra slot): `kv_unified` ruled out (Addendum); no cause known.
- **About 9 ms of piston's live c32 decode step** that the offline profile does not show (finding F).
- **Why Ollama on 27 Nov was 37 to 43% faster at c16/c32 than Ollama today**, and why Ollama and its own bundled
  `llama-server` differ from plain `llama-server` (Addendum).
- **Piston's spread is structured, not random.** At c16 and c32, run 2 of 3 was the slowest in 7 of 8 piston sets of
  the main session and again at c16 in the rerun; llama.cpp and vLLM in the same session spread under 4% at every
  level except llama.cpp c4 (19.3% standard, 6.0% shared-prefix). Piston is the only CPU-bound engine, so the cause is probably on the CPU side. Not tested.
- **vLLM's 19 to 22% drop with shared prefix at c16/c32**: KV-read hypothesis, interleaved prefill not excluded.
- **llama.cpp c4 run 1 slowness**: cold start in the logs; whether more warm-up removes it is untested.
- **Where cat calls come from** (finding F, candidate 3).
- **Machine slow/fast phases** (M3 finding I, M4 finding I): not measured this session, cause still unknown.

## Implications and what to build next

**Next step (decided 2026-11-28): make piston faster at every concurrency level**, not only where batching hides the
per-step cost. Per stream piston is 3.5x behind llama.cpp at c1 and about 7x behind vLLM everywhere; the levers are
below, CUDA graphs or `torch.compile` first.

- **CUDA graphs or `torch.compile` for the decode step.** The single biggest lever: 4045 launches per step is the
  whole step. Needs a static-shape cache (fixed batch slots) because graphs need fixed shapes; that pairs with a
  paged or preallocated cache. Prediction: step time falls toward the GPU-bound floor, which this profile does not show.
- **Chunked prefill** so a long prefill does not stall decoding streams (M4 G), and so admission budgets stop
  mattering for tails.
- **Paged cache.** Removes cat/evict surgery and enables block-level prefix sharing.
- **Wider prefix caching:** the default system prompt (requests without a system message), multi-turn history reuse
  (key on token prefixes, not only the rendered system turn).
- **Open-loop load generator** in dyno (fixed arrival rate), so the median does not hide the start burst and TTFT
  under load is measured as a real service would see it.

## Addendum: baseline rerun and audit (2026-11-28, 15:42 to 16:14)

An audit of all five milestones recomputed every number above from the raw JSON (all matched) and found one
conflict: the M1 Ollama baseline of 27 Nov (684 / 912 tok/s at c16 / c32) was far above this doc's `llama-server`
numbers (439 / 495), although Ollama runs llama.cpp underneath. That put "piston beats llama.cpp at c32" in doubt.

**Rerun.** llama.cpp, Ollama 0.40.18 and piston M5, standard workload, interleaved per round (round = all four
levels of each engine in turn), 3 rounds, every engine fully restarted before every run, commit be20f1e (engine code
as 27df557), `git_dirty` false, 0 errors, 128 tokens per request. Ollama was started as
`OLLAMA_NUM_PARALLEL=32 ollama serve` and killed after each run (stricter than M1's `ollama stop` per level). Raw
JSON: `results/m5-baseline-rerun/`. tok/s, mean of 3 (spread), TTFT p50 / p90 in ms:

| Engine | c1 | c4 | c16 | c32 |
|---|---|---|---|---|
| llama.cpp b12823 | 137.6 (1.3%), 20 / 24 | 295.5 (3.4%), 47 / 57 | 438.7 (0.7%), 108 / 240 | 489.4 (1.6%), 145 / 394 |
| Ollama 0.40.18 | 126.6 (2.8%), 53 / 67 | 301.0 (1.0%), 113 / 152 | 498.9 (2.3%), 177 / 269 | 637.8 (3.4%), 274 / 481 |
| piston M5 | 39.4 (5.1%), 30 / 34 | 130.0 (13.4%), 80 / 88 | 488.2 (15.3%), 117 / 124 | 917.6 (5.2%), 162 / 189 |

- **The llama.cpp baseline stands**: within 1.1% of the main session at every level.
- **piston against the two llama.cpp servers**: 3.5x and 3.2x slower at c1, 2.3x slower at c4, level at c16 (1.11x
  and 0.98x, inside piston's 15.3% spread), 1.9x and 1.4x faster at c32. This is total throughput; per stream piston
  is still about 28 tok/s at c32.
- **The 27 Nov Ollama numbers do not reproduce**: 126.6 against 140.0 at c1, 498.9 against 684.3 at c16, 637.8
  against 912.0 at c32. No server logs from 27 Nov exist, so the settings cannot be compared. A single run with the
  M1 protocol (`ollama stop` on a long-lived server) gave 257.2 at c16 and 504.9 at c32 with TTFT p50 above 1 s, so
  the protocol does not explain it either (`results/m5-baseline-rerun/diag-ollama-old-protocol/`, one run each, not
  a recorded number). Use this table, not the M1 baseline, when comparing engines.
- **Ollama differs from plain `llama-server`** (8% slower at c1, 30% faster at c32). It starts its bundled
  `llama-server` with `-c 131072 -np 32 -b 2048 -ub 2048 --flash-attn auto`; which flag or build difference matters
  was not tested.
- **`kv_unified` is not why llama.cpp batches poorly.** One run each, `-kvu` against a control minutes earlier:
  c32 491.6 against 477.8 tok/s (c4 308.6, c16 462.4 with `-kvu`). `results/m5-baseline-rerun/diag-llamacpp-kvu/`.

**Concept.** A baseline from another day is a different experiment (M3 finding I said this about commits; it holds
for reference engines too). Interleaving the engines per round puts any machine drift into every engine's numbers
equally.

**Definition-of-done gaps found by the audit** (build plan checklist): no version tag per milestone, no README with
one command per engine, and the write-up itself. Everything else on the checklist is done and tested (179 tests
pass).

## Appendix: reproduce

```
ENGINE=piston WORKLOAD=standard scripts/bench_engine.sh <logs> <results>
ENGINE=vllm WORKLOAD=shared_prefix scripts/bench_engine.sh <logs> <results>
ENGINE=llamacpp WORKLOAD=standard scripts/bench_engine.sh <logs> <results>
uv run --extra plot python scripts/plot_m5.py
```
vLLM: `uv venv ~/.local/vllm-venv`, install vllm 0.34.0. llama.cpp: official b12823 CUDA 12.8 build, weights via
`convert_hf_to_gguf.py --outtype f16`. The repo has no README, so this appendix is the reproduction reference.
