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
- **One model, one GPU, one OS layer.** Qwen2.5-0.5B on an RTX 5060 under WSL2. A kernel launch costs 10 to 15 us
  here (M6 finding A); nothing was measured on native Linux.
- **Short runs.** 40 to 128 requests per run.
