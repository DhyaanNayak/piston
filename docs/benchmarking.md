# Benchmark protocol and correctness policy

The rules every recorded number in this repo follows. Each one exists because breaking it produced a wrong or
unusable result at least once; the finding that taught it is named in brackets.

## Correctness (the golden policy)

Every optimisation must leave greedy output unchanged. In fp16 that cannot mean bit-identical to one fixed file,
because a different matmul shape changes the last bit and flips the argmax where the top two logits are almost equal
(M2 findings 1-2). So each milestone passes two checks:

1. **Strict:** token-identical to a reference that does the same arithmetic.
   - naive loop: `transformers.generate(use_cache=False)`
   - KV cache: `generate(use_cache=True)`
   - static batch: `generate` on the same left-padded batch and mask
   - continuous scheduler, one request alone: the serial KV path
   - graph scheduler (M6, hand-written forward): the same forward run without CUDA graphs (`--no-cuda-graphs`)
2. **Golden file:** against `tests/golden/m2_greedy.json` (20 prompts, 128 tokens, made by the naive loop with
   `python -m piston.golden`), a mismatch passes only if our top-2 logit margin at the first differing token is at
   most `NEAR_TIE` = 0.0625 (a few fp16 ulps at logit magnitude 16 to 32). A larger gap is a bug.

Any comparison with `generate` passes `do_sample=False, repetition_penalty=1.0`: Qwen's `generation_config` turns on
sampling and a 1.1 repetition penalty.

The fp32 check: from M6 on, the strict check compares the engine with itself, and in fp16 the golden file matches
on 13 of 20 prompts with 7 near-ties. `scripts/dtype_agreement.py` settles what those near-ties are: in fp32 every
path, including the hand-written forward and its graph replay, is token-identical to the naive loop and to Hugging
Face on all 20 prompts (`docs/findings/plan-checks.md`). Re-run it after any change to a forward pass or a cache.

## Benchmark protocol

- **Same work for every engine:** same model, precision (fp16), prompts, `max_tokens` (128), concurrency and
  machine. A run counts only if every request produced exactly `max_tokens` tokens and there were 0 errors.
- **Clean, committed tree.** dyno records `git_commit` and `git_dirty` in each result file; a dirty run is thrown
  away. Benchmark after review fixes are in, and write nothing into the repo while a session runs (M2 finding 6,
  M6 finding I).
- **Restart the engine before every run, one concurrency level per run.** Ollama's throughput at a level depended
  on which levels ran before it, by up to 119% (M1 finding 1). `scripts/bench_engine.sh` does this for piston, vLLM
  and llama.cpp, and tracks the server by PID and port, never by matching command text (M1 finding 11, M3 finding F).
- **Mean of 3 runs per level,** warm-up discarded (3 requests from a separate warm-up file). Spread is
  (max - min) / mean. piston's spread reached 18.6%, so smaller differences are noise.
- **Compare only within one session, engines interleaved per round.** The machine swings about 15% between slow and
  fast phases within half an hour, cause unknown (M3 finding I). A number from another day is a different
  experiment (M5 addendum).
- **One GPU engine at a time,** default logging (Ollama debug logging cost about 9%, M1 finding 3).
- **Memory claims** use `torch.cuda.mem_get_info` / `memory_allocated` inside the process. Under WSL2 `nvidia-smi`
  memory, and so dyno's `peak_vram_mib`, is unreliable (M3 finding G).
- **Timing inside the engine** uses `torch.cuda.synchronize()`; `torch.profiler` reports 0 GPU time under WSL2
  (M2 finding 10).
- **Percentiles in the docs** are nearest rank (`scripts/_stats.py`). dyno's JSON `summary` interpolates, so the two
  can differ by a few milliseconds.

## Known limits of the numbers

- **Closed loop.** Each client sends its next request when the last one finishes, so a slow server also slows the
  arrivals and latency percentiles are optimistic (coordinated omission). An open-loop generator is not built.
- **One model, one GPU, one OS layer.** Qwen2.5-0.5B on an RTX 5060 Laptop GPU under WSL2. Issuing one small GPU
  operation from PyTorch costs 10 to 15 us of CPU here (M6 finding A); nothing was measured on native Linux.
- **Greedy only, baselines untuned.** Every request is temperature 0. llama.cpp and vLLM ran with the flags in
  `scripts/bench_engine.sh` and were not tuned further.
- **Short runs.** 40 to 128 requests per run.

## Commit hashes in the result files

The history was rewritten on 2026-11-29, after all the runs below (commit messages were edited; no code or
result changed), and again on 2026-12-13 (a home-directory path in superseded scripts and one commit's
author email were replaced; no code or result changed). Each result file records the hash its run was made from, in `git_commit` and sometimes in the
engine label (`piston-m5@f55bd1c`). Those are the old hashes. The docs use the new ones, so where a doc says a result file records a commit, the file
holds the hash in the left column.

| In the result files | Now | Result files | Commit |
|---|---|---|---|
| `08bb50d` | `40d0bf5` | 18 | dyno: result files under results/ do not mark a run as dirty |
| `f7386ed` | `c6a76af` | 9 | Add piston Milestone 2: naive generation loop behind a streaming endpoint |
| `a28975a` | `83f831e` | 9 | Add piston Milestone 3: KV cache decode and sampling |
| `be9119b` | `c8d0959` | 3 | Add Milestone 3 findings, measurements and the benchmark script |
| `683d755` | `3089143` | 6 | Keep only last-position logits; move Sequence to piston/sequence.py |
| `43f33cd` | `c542f55` | 9 | Record c1 re-bench after finding H and the machine-drift finding |
| `2531cb1` | `8d92ae4` | 9 | Add piston Milestone 4: static and continuous batching |
| `d726906` | `aa74554` | 9 | Record Milestone 4 benchmark and findings |
| `56bcba7` | `2a4ffa1` | 9 | Fix M4 follow-ups: batched admission, token gaps, queue backpressure |
| `f55bd1c` | `8452c1f` | 114 | Add piston Milestone 5: prefix caching, and a bench script for all engines |
| `3399b55` | `405999f` | 42 | Record Milestone 5 benchmark, comparison with llama.cpp and vLLM, and findings |
| `b9086f3` | `5a1bca2` | 96 | Add piston Milestone 6: hand-written forward, slot cache and CUDA-graph replay |
| `8fd947e` | `e649b0b` | 25 | Add scripts for the build-plan checks that were never run |
