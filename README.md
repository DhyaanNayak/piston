# Piston

[![tests](https://github.com/DhyaanNayak/piston/actions/workflows/tests.yml/badge.svg)](https://github.com/DhyaanNayak/piston/actions/workflows/tests.yml)

**An LLM inference engine in PyTorch, from token-by-token generation to CUDA graph replay.**

Piston serves Qwen2.5-0.5B-Instruct with continuous batching, prefix caching, a preallocated KV cache
and a custom Qwen2 forward pass. [Dyno](#dyno) is the independent load tester used to compare it with
vLLM and llama.cpp.

On an RTX 5060 Laptop GPU with 8 GB of VRAM, Piston averaged **3,382 output tokens/s** at 32 concurrent
requests on short prompts. Across both workloads, vLLM was **1.5x to 2.1x faster**.

[Benchmarks](#benchmarks) | [Investigation](#performance-investigation) | [Architecture](#architecture) |
[Quick start](#quick-start) | [Reproduce](#reproduce-the-benchmarks) | [Development process](#development-process)

## Benchmarks

| Measurement | Result |
|---|---|
| Continuous batching vs serial decoding at 16 concurrent requests | 12.7x throughput |
| Custom forward pass and CUDA graph replay vs Milestone 5 | 3.9x to 4.7x throughput on short prompts |
| Milestone 6 comparison | 96 runs across four engine configurations and two workloads |

All comparisons used greedy decoding on one laptop under WSL2. Piston ran in FP16. The gains above
compare different stages of the project. The measurements below compare engines in the same session.
On short prompts vLLM was 1.5x to 1.8x faster than Piston. With a shared system prompt the gap was 1.8x to 2.1x.

![Throughput against concurrency for piston, llama.cpp and vLLM](results/plots/readme/engines.png)

| Tokens per second at N concurrent requests | 1 | 4 | 16 | 32 |
|---|---|---|---|---|
| vLLM 0.34.0 | 246 | 992 | 3,474 | 6,025 |
| **piston, Milestone 6** | **163** | **609** | **2,003** | **3,382** |
| llama.cpp b12823 | 130 | 279 | 425 | 490 |
| piston, Milestone 5 | 40 | 130 | 484 | 874 |

128 output tokens per request, short prompts, mean of 3 runs. All four engines ran interleaved in one session from
one commit; raw results are in `results/m6/standard/`. On a second workload with a 1,037-token shared system prompt
the order is the same, except that piston and llama.cpp tie at one request (139 against 138).

llama.cpp ran as `llama-server -ngl 99 -np 32 -c 65536 --cache-ram 0` and was not tuned further. In an earlier
session Ollama, which wraps llama.cpp with different batch and attention flags, was 30% faster than this at 32
concurrent requests, so read the llama.cpp row as a lower bound for that engine. The one-request lead on short
prompts (1.25x here, 1.19x against llama.cpp's other sessions) is close to the run-to-run spread of 4 to 11%.

## Performance investigation

### Why was the GPU waiting?

A decode step on this model took about 24 ms whether it served 1 request or 32. The GPU was idle most of that time.
The evidence pointed to CPU dispatch overhead across about 4,000 PyTorch operations, each paying Python and dispatcher cost,
and the ones that launch a GPU kernel paying 10 to 15 microseconds of CPU apiece. The engine was bound by the CPU
issuing work, not by compute. The notes call this **launch-bound**. How the 24 ms splits between Python, the
dispatcher and the launches themselves was not measured: the profiler reports no launch events under WSL2.

That explains why the KV cache barely helped on short prompts, why batching was nearly free, and why the fix in
Milestone 6 worked: a CUDA graph records the launches once and replays them with a single call.

![Time for one decode step under each approach](results/plots/readme/decode_step.png)

Writing a leaner forward pass with fewer operations hardly moved the step, because most operations launch nothing.
`torch.compile` got part of the way. Explicit CUDA graph capture got the rest, and left a step that mostly reads
the model's 1 GB of weights once, at about 280 GB/s against the GPU's 448 GB/s peak. In the live server that step
is 5.9 ms.

The four bars in the chart are one-off timings of prototypes outside the server (`docs/measurements.md`), not
recorded dyno runs. The 5.9 ms figure comes from the benchmarked server's own step log.

## How it got there

The engine was built in six steps. Each adds one idea that production engines use, and each was benchmarked against
the step before it.

![Throughput at 16 concurrent requests after each milestone](results/plots/readme/milestones.png)

| Milestone | Idea | What it bought |
|---|---|---|
| 1 | `dyno`, the harness, built first | A baseline, and the rule that every engine restarts before every run: identical sweeps against Ollama differed by up to 119% |
| 2 | Naive loop: re-run the whole sequence for every token | 35 tok/s at any load; requests queue |
| 3 | KV cache | +12% on short prompts, 6x per step at 3,200 tokens |
| 4 | Continuous batching | 12.7x at 16 concurrent requests, because a step costs the same at batch 1 and batch 16 |
| 5 | Prefix cache, with batched prefill | +20 to 34% throughput on a shared system prompt (the cache alone gives +4 to 5%), and p90 time to first token from 1,535 ms to 257 ms |
| 6 | Custom forward, replayed as a CUDA graph | 3.9x to 4.7x at every load |

Milestones 2 to 5 in the chart come from one benchmark session and Milestone 6 from another; the Milestone 5 engine
measured 491 and 484 tok/s in the two.

## Architecture

Hugging Face supplies weights, tokenization and the chat template. The default scheduler runs the Qwen2
forward pass directly in PyTorch. The earlier schedulers use the Hugging Face forward pass.

```mermaid
flowchart TD
    D[Dyno or chat client] -->|HTTP| A[Validate and tokenize]
    A --> Q[Request queue]
    subgraph GPU worker
        Q --> B[Continuous batch scheduler]
        B -->|New requests| C[Check system prefix cache]
        C --> P[Prefill uncached tokens]
        P --> K[Preallocated KV slots]
        B -->|Active requests| F[Qwen2 decode via CUDA graph]
        K <--> F
        F --> T[Select next tokens]
        T -->|Unfinished| B
        T -->|Finished or cancelled| E[Release slots]
    end
    T --> S[Stream tokens]
    S --> D
```

Two threads, with queues between them. The HTTP layer accepts requests and streams tokens back. The GPU thread owns
the model and the cache, and repeats one loop:

1. **Admit** waiting requests while there are free cache slots.
2. **Prefill** the newcomers' prompts.
3. **Step:** one forward pass produces the next token for every active request.
4. **Emit** each token to its request's stream.
5. **Evict** finished and cancelled requests, freeing their slots.

Only one forward pass runs at a time, and nothing outside the GPU thread touches the cache.

Three decode paths are kept side by side, so each can be measured against the last from the same commit:

| `--scheduler` | Milestone | What it is |
|---|---|---|
| `graph` (default) | 6 | Custom Qwen2 forward over a cache preallocated as 32 slots of 2,048 tokens; one CUDA graph per batch size and attention window, 28 in all, recorded at start-up |
| `continuous` | 4 and 5 | Continuous batching over the Hugging Face forward: caches are padded, merged and evicted as requests join and leave; shared system prompts are cached |
| `serial` | 3 | One request at a time with a KV cache (`--mode naive` is Milestone 2's cache-free loop) |

## How correctness is checked

An optimisation that changes the output is a bug, and most cache and batching bugs produce fluent text that is
subtly wrong. Two gates run in the test suite ([docs/benchmarking.md](docs/benchmarking.md)):

- **Strict:** greedy output is token-identical to a reference that does the same arithmetic (Hugging Face
  `generate` for the first five milestones; the same forward without graphs for the sixth).
- **Golden file:** against tokens saved from the naive loop, a difference passes only where the top two logits are
  within 0.0625, which is an fp16 rounding tie.

In fp32, where rounding ties do not flip, six decode paths produce the same tokens as the naive loop on all 20
test prompts: the KV-cache loop, Hugging Face `generate`, static batches of 4 and 16, and the custom forward
with and without graphs ([docs/findings/plan-checks.md](docs/findings/plan-checks.md)). The continuous scheduler
was not part of that check; it is covered by the strict gate. The suite also covers failure paths including
a worker error, a client disconnect, NaN logits and shutdown mid-request.

## Quick start

Needs Linux or WSL2, an NVIDIA GPU and [uv](https://docs.astral.sh/uv/). Torch is pinned to the CUDA 12.8 wheels.

```bash
uv sync --extra engine --extra plot
uv run --extra engine piston --port 8000        # records 28 CUDA graphs first, about 6.5 s
```

```bash
curl -N localhost:8000/v1/chat/completions -H 'content-type: application/json' \
  -d '{"model":"qwen2.5-0.5b","stream":true,"max_tokens":64,"messages":[{"role":"user","content":"What is a KV cache?"}]}'
```

The endpoint takes `stream`, `max_tokens`, `temperature`, `top_p` and `seed`, so any OpenAI client works.

Run the tests (13 to 25 minutes on this GPU; the model downloads on first use):

```bash
uv run --extra engine python -m pytest -q
```

CI runs the base suite and Ruff, checks the saved benchmark session and exercises the launcher with
a failing test double. A separate CPU PyTorch job checks the server and simulated startup failures.
The CUDA correctness checks require a GPU. To run just the base checks locally, use
`uv sync --frozen`, `uv run --frozen ruff check` and `uv run --frozen python -m pytest -q`.

## Dyno

`dyno` is the part of this repo that is useful on its own. It load-tests any server that speaks the OpenAI
streaming chat API, and every throughput and latency number in this README came from it. The same command, with a
different URL, measured piston, Ollama, llama.cpp and vLLM.

```bash
uv sync      # dyno needs only httpx; no torch, no GPU
uv run dyno run --base-url http://localhost:11434/v1 --model qwen2.5:0.5b-instruct-fp16 \
  --engine ollama-crosscheck --concurrency 1 --warmup 3 \
  --warmup-prompts src/dyno/workloads/standard_warmup.jsonl --out results/scratch
```

```
engine       conc   ok  err     tok/s  ttft p50  ttft p99   e2e p50  vram MiB
ollama-crosscheck    1   40    0     115.1     0.052     1.543      1.05      2796
```

That is the real output of the Ollama run recorded in `results/plan-checks/ollama-crosscheck/`. `--concurrency
1,4,16` runs several levels in one go.

What it measures, per concurrency level:

| Metric | How |
|---|---|
| Time to first token | First content chunk received minus request sent. Each client sends one priming request first, so connection setup is not counted |
| Tokens per second, per stream | (Output tokens minus 1) over the time from first to last chunk |
| Total throughput | All output tokens from all clients over the wall time of the run |
| End-to-end latency | Last chunk minus request sent, at p50, p90 and p99 |

What makes its numbers trustworthy:

- **Token counts come from the server.** It asks for the usage chunk and uses that, because one stream chunk can
  hold several tokens. Each result records which source was used.
- **Equal work is checkable.** Every request's output token count and finish reason is saved, so a run where one
  engine stopped early at end-of-sequence is visible, not hidden in an average.
- **Warm-up is separate.** Warm-up requests are discarded and can come from their own prompt file, so a prefix
  cache is not handed the measured prompts in advance.
- **Every run is traceable.** One JSON file per run holds the raw timestamp of every chunk, a hash of the prompt
  files, the git commit and whether the tree was clean.
- **Failures are loud.** A dead endpoint or a run where every request failed exits non-zero.
- **It was checked against an engine's own counter:** 127.5 tok/s per stream against Ollama's 129.5.

`uv run --extra plot dyno plot <result dirs>` draws throughput and time to first token against concurrency, and
the decode rate by position in the reply. The package also imports cleanly as a library (`from dyno import
run_load, stream_chat, summarize`) and never imports `torch`.

Its limit: the load is closed-loop (each client sends its next request when the last one finishes), so latency
percentiles are optimistic compared with traffic that arrives at a fixed rate.

## Reproduce the benchmarks

To check the saved results without a GPU, run `python scripts/m6_summary.py` from the repository root.
It validates all 96 runs before reporting group means.

New Piston runs use [Qwen revision `7ae5576`](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/tree/7ae557604adf67be50417f59c2c2f167def9a775)
for both weights and tokenizer. The launcher reads that revision from `/v1/models` and Dyno saves it
as `model_revision`. The historical runs did not record a model revision.

To collect new data, start with one command per engine. Each runs concurrency 1, 4, 16 and 32 three times and restarts the engine before every run.

```bash
uv sync --frozen --extra engine
ENGINE=piston   LABEL=piston-m6 scripts/bench_engine.sh ~/bench-logs/piston results/scratch/standard/piston-m6
ENGINE=piston   EXTRA="--scheduler continuous" LABEL=piston-m5 scripts/bench_engine.sh ~/bench-logs/m5 results/scratch/standard/piston-m5
ENGINE=llamacpp scripts/bench_engine.sh ~/bench-logs/llamacpp results/scratch/standard/llamacpp
ENGINE=vllm     scripts/bench_engine.sh ~/bench-logs/vllm results/scratch/standard/vllm
```

- `WORKLOAD=shared_prefix` switches to the shared system prompt. Change the output directory from `standard` to `shared_prefix` too. `LEVELS="1 4"` and `RUNS=1` shorten a run.
- llama.cpp and vLLM are not installed by this repo. The script looks under `~/.local`; point it elsewhere with
  `LLAMA_SERVER`, `LLAMA_GGUF` (an f16 GGUF of the same model) and `VLLM_BIN` (vLLM in its own environment).
- Commit before benchmarking. dyno marks a run made from a dirty tree, and such runs are not recorded.
- To compare engines, run them interleaved (`RUNS=1`, three rounds). This machine drifts about 15% within half an
  hour, so numbers from different sessions are not comparable.
- After both complete sweeps, run `python scripts/m6_summary.py results/scratch`.
- Charts and summaries: `scripts/plot_readme.py`, `scripts/plot_m6.py`, `scripts/m6_summary.py`.

Every milestone is tagged, `milestone-1` to `milestone-6`. To benchmark an older engine with the current harness,
check its tag out as a worktree and point `PISTON_SRC` at it:

```bash
git worktree add ../piston-m3 milestone-3
ENGINE=piston PISTON_SRC=$(realpath ../piston-m3/src) LABEL=piston-m3 LEVELS="1 4 16" \
  scripts/bench_engine.sh ~/bench-logs/m3 results/scratch/piston-m3
```

The recorded Milestone 6 numbers come from the `milestone-6` tag. Later commits changed documentation, scripts and
one small non-performance fix; they were tested but not re-benchmarked.

## Limits

- One model family (Qwen2-style) at fp16. No quantisation, no multi-GPU, no custom kernels.
- The default scheduler refuses a request longer than one slot (2,048 tokens) and holds about 768 MiB of cache
  from start-up.
- Long prompts are not chunked: a 1,500-token prompt arriving mid-stream pauses the running streams for about
  70 ms.
- Latency is measured closed-loop, so percentiles are optimistic compared with real traffic.
- Everything was measured under WSL2 on one laptop GPU. Issuing one small GPU operation from PyTorch costs 10 to
  15 microseconds of CPU here. Nothing was measured on native Linux, so how much of the Milestone 6 gain carries
  over to it is unknown.
- Every benchmark is greedy. A sampled request leaves the in-graph argmax path and costs a sort over the
  vocabulary per token; that was not benchmarked.
- llama.cpp and vLLM ran with the flags in `scripts/bench_engine.sh` and were not tuned.
- A benchmark run is 40 to 128 requests, 3 runs per level, and the clients start together, so load arrives in
  waves. The numbers are for bursts, not for steady traffic.
- vLLM is still 1.5x to 2.1x faster at every load. Where the rest of the gap comes from is in the write-up.

## Development process

I chose the project, defined six milestones and their acceptance checks, reviewed the code and results,
and decided which experiments to keep. Claude Code agents wrote the original implementation, tests
and documentation drafts. The reviewer notes in `docs/findings/` came from agent reviews.
I ran the benchmarks on my laptop. The original six milestones were built on 27 and 28 November 2026.

Codex assisted with the publication pass, including benchmark validation, startup handling, model pinning,
CI and documentation. The performance numbers come from the original sessions.

## Repository

| Path | What |
|---|---|
| `src/piston/` | The engine. `model.py`, `slots.py`, `graph_scheduler.py` are the Milestone 6 path; `scheduler.py`, `batch.py`, `prefix_cache.py` the Milestone 4 and 5 path; `runner.py` the serial loops |
| `src/dyno/` | The harness. Never imports `piston` or `torch` |
| `tests/` | Regression tests and the golden file |
| `scripts/` | The benchmark runner and the small scripts behind individual measurements |
| `results/` | Raw JSON for every recorded run, and the plots |
| [WRITEUP.md](WRITEUP.md) | The whole story in about 1,800 words |
| [docs/findings/](docs/findings/) | One document per milestone: what was expected, what happened, the cause, the fix, and what is still unexplained |
| [docs/measurements.md](docs/measurements.md) | Every number with its date and command |
| [docs/benchmarking.md](docs/benchmarking.md) | The benchmark protocol and the correctness policy |

## Licence

MIT, see [LICENSE](LICENSE). The workload prompts under `src/dyno/` were written for this project.
