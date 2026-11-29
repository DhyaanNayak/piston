# piston

A small LLM inference engine written by hand to learn how serving engines work, plus `dyno`, the load-test harness
that measured every step. One model (Qwen2.5-0.5B-Instruct, fp16), one GPU (RTX 5060, 8 GB, under WSL2).

`transformers` supplies the weights and the tokenizer. The generation loop, KV cache, sampling, batching scheduler,
prefix cache and (from Milestone 6) the forward pass itself are written here.

**Result.** Throughput in tokens per second, 128 output tokens per request, mean of 3 runs, all four engines run
interleaved in one session from one commit (`results/m6/standard/`):

| Concurrent requests | 1 | 4 | 16 | 32 |
|---|---|---|---|---|
| piston, Milestone 6 (CUDA graphs) | 163 | 609 | 2003 | 3382 |
| piston, Milestone 5 path | 40 | 130 | 484 | 874 |
| llama.cpp b12823 | 130 | 279 | 425 | 490 |
| vLLM 0.34.0 | 246 | 992 | 3474 | 6025 |

![throughput, four engines, two workloads](results/plots/m6/throughput_log.png)

The story of how it got there, one measured step at a time, is in [WRITEUP.md](WRITEUP.md).

## What is in the repo

| Path | What |
|---|---|
| `src/dyno/` | Load-test harness for any OpenAI-compatible endpoint. Depends only on `httpx`; never imports `piston` or `torch`. |
| `src/piston/` | The engine: OpenAI-style `POST /v1/chat/completions` with streaming, `max_tokens`, `temperature`, `top_p`, `seed`. |
| `tests/` | 270 tests, including the golden-output checks and failure paths (worker error, client disconnect, shutdown). |
| `scripts/` | The benchmark runner and the small measurement scripts behind individual numbers. |
| `results/` | Raw JSON for every recorded run, and the plots. |
| `docs/findings/` | One document per milestone: what was expected, what happened, the cause, the fix, what is still unexplained. |
| `docs/measurements.md` | Every number with its date, command and model. |
| `docs/benchmarking.md` | The benchmark protocol and the correctness policy. |

The engine has three decode paths, kept side by side so each can be measured against the last from one commit:

| `--scheduler` | Milestone | What it is |
|---|---|---|
| `graph` (default) | 6 | Hand-written Qwen2 forward, a preallocated slot cache, the decode step replayed as a CUDA graph. A request's prompt plus `max_tokens` must fit one slot (2048 tokens by default). |
| `continuous` | 4-5 | Continuous batching over the Hugging Face forward, with prefix caching. |
| `serial` | 3 | One request at a time with a KV cache (`--mode naive` is Milestone 2's cache-free loop). |

## Run it

Needs Linux or WSL2, an NVIDIA GPU and [uv](https://docs.astral.sh/uv/). Torch is pinned to the CUDA 12.8 wheels.

```bash
uv sync --extra engine --extra plot
uv run pytest -q                      # about 13 to 25 minutes; downloads the model on first use
uv run piston --port 8000             # start the engine (records 28 CUDA graphs first, about 6.5 s)
curl -N localhost:8000/v1/chat/completions -H 'content-type: application/json' \
  -d '{"model":"qwen2.5-0.5b","stream":true,"max_tokens":64,"messages":[{"role":"user","content":"What is a KV cache?"}]}'
```

Measure any OpenAI-compatible endpoint (only `httpx` needed: `uv sync` is enough):

```bash
uv run dyno run --base-url http://127.0.0.1:8000/v1 --model qwen2.5-0.5b --engine piston \
  --concurrency 4 --warmup 3 --out results/scratch
uv run --extra plot dyno plot results/scratch -o results/scratch/plots
```

## Reproduce the benchmarks

One command per engine. Each runs 3 rounds of concurrency 1, 4, 16 and 32, restarting the engine before every run:

```bash
ENGINE=piston   scripts/bench_engine.sh ~/bench-logs/piston results/scratch/piston
ENGINE=piston   EXTRA="--scheduler continuous" LABEL=piston-m5 scripts/bench_engine.sh ~/bench-logs/m5 results/scratch/piston-m5
ENGINE=llamacpp scripts/bench_engine.sh ~/bench-logs/llamacpp results/scratch/llamacpp
ENGINE=vllm     scripts/bench_engine.sh ~/bench-logs/vllm results/scratch/vllm
```

- `WORKLOAD=shared_prefix` switches to the 1037-token shared system prompt; `LEVELS="1 4"` and `RUNS=1` shorten a run.
- llama.cpp and vLLM are not installed by this repo. The script expects them under `~/.local`; point it elsewhere
  with `LLAMA_SERVER`, `LLAMA_GGUF` (an f16 GGUF of the same model) and `VLLM_BIN` (vLLM in its own venv).
- To compare engines fairly, run them interleaved (`RUNS=1`, three rounds), not three runs of one engine in a row.
  The reasons are in [docs/benchmarking.md](docs/benchmarking.md).
- Commit first: dyno marks a run from a dirty tree and such runs are not recorded.
- Summaries and charts: `python3 scripts/m6_summary.py results/m6`, `uv run --extra plot python scripts/plot_m6.py`.

**Earlier milestones** are tagged `milestone-1` to `milestone-6`. To benchmark an old engine with the current
harness, check its tag out as a worktree and point `PISTON_SRC` at it (absolute path):

```bash
git worktree add ../piston-m3 milestone-3
ENGINE=piston PISTON_SRC=$(realpath ../piston-m3/src) LABEL=piston-m3 LEVELS="1 4 16" \
  scripts/bench_engine.sh ~/bench-logs/m3 results/scratch/piston-m3
```

The recorded Milestone 6 numbers come from the `milestone-6` tag. Commits after it changed documentation, scripts
and one small non-performance fix; they were tested but not re-benchmarked.

## Limits

- Built for one model family (Qwen2-style) at fp16. No quantisation, no multi-GPU, no custom kernels.
- The graph path refuses requests longer than one slot and holds about 768 MiB of cache from start-up.
- All latency numbers are closed-loop, so percentiles are optimistic.
- vLLM is still 1.5x to 2.1x faster at every load.
