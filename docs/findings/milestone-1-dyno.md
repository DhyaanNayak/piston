# Milestone 1 findings: the `dyno` benchmark harness

Date: 2026-11-27. Model: `qwen2.5:0.5b-instruct-fp16` on Ollama 0.40.18, RTX 5060 Laptop (8 GB), WSL2.
Code: branch `milestone-1-dyno`, commits 1891f48, 40d0bf5, 43782ab. Numbers: `docs/measurements.md`, raw JSON in
`results/ollama/`.

Each finding says what was expected, what happened, the cause, the fix, and the concept behind it. Findings 1 to 4
came from running the harness against a real server. Findings 5 to 10 were caught in code review before any
recorded run. Finding 11 is a tooling mistake.

## Summary

| # | Finding | Caught by | Status |
|---|---------|-----------|--------|
| 1 | Three identical sweeps differed by up to 119% | Exit check 2 (repeatability) | Fixed by protocol: reload the model before every level |
| 2 | First explanation for finding 1 was wrong | A controlled test | Hypothesis discarded, mechanism still unknown |
| 3 | Server debug logging slowed the engine by about 9% | Comparing runs | Baseline rerun without it |
| 4 | Harness reads 1.1% below the engine's own tok/s | Exit check 1 | Explained, accepted |
| 5 | Too few requests at high concurrency | Review | Fixed |
| 6 | Connection setup was counted in time to first token | Review | Fixed |
| 7 | Token counting by chunks is unreliable | Design (plan pitfall) | Built in from the start |
| 8 | One bad response could abort a whole run | Review | Fixed |
| 9 | A dead endpoint still exited 0 | Review | Fixed |
| 10 | The "dirty tree" flag was wrong in both directions | Review, then the live run | Fixed twice |
| 11 | `pkill -f` killed its own shell | Live | Use `pgrep -x` |

## 1. Three identical sweeps differed by up to 119%

**Expected.** The plan's exit check: run the same configuration three times and get results within about 5%.

**What happened.** Three back-to-back sweeps over concurrency 1, 2, 4, 8, 16, 32, with no errors in any of them:

| Concurrency | Throughput in sweeps 1 / 2 / 3 (tok/s) | Spread |
|---|---|---|
| 1 | 129.8 / 128.0 / 128.7 | 1.4% |
| 2 | 202.2 / 124.1 / 117.5 | 57% |
| 4 | 302.4 / 119.1 / 130.1 | 100% |
| 8 | 404.2 / 132.0 / 149.5 | 119% |
| 16 | 470.6 / 176.6 / 222.4 | 101% |
| 32 | 604.3 / 585.7 / 582.9 | 3.6% |

Only the middle levels were unstable, and only from the second sweep on. That pattern ruled out the usual
suspects: thermal throttling would hit concurrency 32 hardest (GPU was at 41 to 56 °C), and a client bottleneck
would not spare concurrency 1.

**Cause.** The server, not the harness. Ollama's throughput at a level depends on which levels ran before it:

| Sequence on one server | Concurrency 2 result |
|---|---|
| After a model reload | 221 tok/s |
| After levels 4 and 2 only | 208 tok/s |
| After a concurrency 8 level | 118 tok/s |
| After a concurrency 16 level | 128 tok/s |
| After a concurrency 32 level | 110 tok/s |

After the slowdown, two concurrent streams together produce about what one stream produces alone, so the server has
stopped gaining anything from batching them. Reloading the model (`ollama stop <model>`) restores the fast numbers.
Even the first sweep was affected: levels measured inside a sweep were slower than the same level on a fresh load
(404 against 511 tok/s at concurrency 8, 471 against 662 at 16, 604 against 855 at 32, same server).

**Fix.** A protocol change, no code change: reload the model before every level, one `dyno run` per level. Three
sweeps then agreed within 1.3%, 2.5%, 2.5%, 2.0%, 1.6% and 4.6%.

**Concept.** A benchmark measures the system plus its history. Inference servers carry state between requests
(slots, cached prompts, KV memory), so "same configuration" has to include "same starting state". A run-to-run
variance check is the cheapest way to find out that you are not measuring what you think you are. Without it, the
first sweep's numbers would have been recorded as the baseline, and they understate Ollama by up to 34% at
concurrency 32.

**Open.** The mechanism inside Ollama's llama.cpp runner is not identified (see finding 2). Check whether plain
`llama-server` shows the same effect before the Milestone 5 comparison.

## 2. The first explanation was wrong

**Expected.** The server log showed "saving idle slot to prompt cache" about 47,000 times. llama.cpp keeps a
host-memory prompt cache and saves idle slots into it when a new task starts, and the server loop is single
threaded, so the theory was that these saves stalled the running streams.

**What happened.** Restarting with `LLAMA_ARG_CACHE_RAM=0` disabled the cache (the log confirmed "prompt cache is
disabled" and zero save messages). Concurrency 2 after a concurrency 32 level was still 124 tok/s.

**Cause of the mistake.** A frequent log line that fits the story is correlation, not proof.

**Fix.** The hypothesis was dropped and the write-up says the mechanism is unknown. An untested guess (active
slots end up scattered across all 32 slots after a high-concurrency level, and batching across them is less
efficient) is recorded here as a guess only.

**Concept.** Change one variable and re-measure before believing a cause. The test took two minutes and prevented
a wrong claim from going into the measurements file.

## 3. Debug logging slowed the engine

**Expected.** `OLLAMA_DEBUG=1` was switched on to read the server's slot activity, with no effect on speed.

**What happened.** Per-stream speed at concurrency 1 was 133 tok/s with debug logging and 146.5 tok/s on a
default-settings server, about 9% apart. The debug server wrote more than 260,000 log lines during the session.
This was not run as an isolated A/B test, so the 9% is an observation, not a measured cost of logging alone.

**Fix.** The recorded baseline was rerun on a server with default settings plus `OLLAMA_NUM_PARALLEL=32` only.

**Concept.** Instrumentation changes the thing it observes. Diagnose with logging on, measure with it off, and
write the server's settings next to every number.

## 4. The harness reads slightly below the engine's own figure

**Expected.** Plan exit check 1: tokens per second at concurrency 1 should roughly match what the engine reports.

**What happened.** `dyno` measured 132.8 tok/s per stream; Ollama's own `eval_count / eval_duration` on the same
20 prompts gave 134.3 tok/s. The gap is 1.1%. Both were taken on the same server instance (the debug one).

**Cause.** The two numbers time different things. The engine times its decode loop. The harness times from the
first content chunk to the last as seen by the client, which adds detokenising, JSON encoding, HTTP and the
client's own read loop. A small gap in that direction is expected; a large one, or one in the other direction,
would mean a harness bug.

**Concept.** Per-stream speed is `(output tokens - 1) / (last chunk time - first chunk time)`. The minus one is
there because N tokens have N - 1 gaps between them. Time to first token is kept separate because it measures
prefill and queueing, not decode speed.

## 5. Too few requests at high concurrency

**Expected.** 40 requests per level would be enough everywhere.

**What happened (review).** At concurrency 32, 40 requests is one wave of 32 followed by 8 stragglers. For most of
the measured window fewer than 32 requests are in flight, so the "concurrency 32" number is really a ramp-down.

**Fix.** Requests per level default to `max(40, 4 x concurrency)`, and an explicit value below `3 x concurrency`
prints a warning.

**Concept.** Throughput is only meaningful in steady state. A closed-loop test needs several full rounds per
client so that the start and the tail are a small part of the window.

## 6. Connection setup was counted in time to first token

**Expected.** Time to first token measures the server.

**What happened (review).** Each level opened a fresh HTTP client, and the warm-up ran sequentially on one
connection. At concurrency 32 the first 32 measured requests each paid for a new TCP connection inside the
measured interval.

**Fix.** Before the clock starts, every level sends `concurrency` requests at once on the same client ("priming"),
so the measured window begins with open connections. Priming and warm-up results are never included in the stats.

**Concept.** Warm-up has two jobs: loading the model and filling caches on the server, and opening connections on
the client. Sequential warm-up does only the first.

## 7. Token counts come from the server, not from counting chunks

**Expected (plan pitfall).** One streamed chunk is not always one token.

**What was built.** The request sets `stream_options: {"include_usage": true}` and reads the final usage chunk.
Chunk counting is only a fallback, and every result file records which source was used. On Ollama all requests
reported usage, and chunks happened to equal tokens (128 and 128), so this did not bite here. It will matter for
engines that batch several tokens into one chunk.

**Related pitfall, unequal work.** All 20 prompts ask for long answers so the model runs to `max_tokens`. Every
request in the baseline produced exactly 128 tokens and ended on `length`, so every level did the same work.

## 8. One bad response could abort a whole run

**Expected.** A failed request is recorded as an error and the run continues.

**What happened (review).** Only HTTP and JSON errors were caught. A response with an unexpected shape would
raise a different exception, escape the worker and cancel the whole level, losing every completed result. A server
that ends the stream without `data: [DONE]` would also have had every request marked as failed.

**Fix.** Any failure inside one request becomes an error result. A stream is complete if it sent a
`finish_reason`, with or without `[DONE]`. Errors are excluded from latency and token statistics. A prompts file
with a bad row now fails at load with the line number, not mid-run.

**Concept.** A measuring tool has to survive the thing it measures behaving badly, and has to report failures
separately so they cannot leak into the averages.

## 9. A dead endpoint still exited 0

**What happened (review).** With the server down, the tool wrote result files containing only errors and returned
success, so a script would not notice.

**Fix.** If every warm-up or priming request fails, the run stops at once with the first error and exit code 2
(verified against a closed port). A level with no successful requests gives exit code 1.

## 10. The "dirty tree" flag was wrong in both directions

**Expected.** Each result file records the git commit and whether the tree had uncommitted changes, so a number
can be traced to the code that produced it.

**What happened.** Two problems. In review: the flag reported "clean" when git was missing. In the live run: the
harness's own output files, which the plan says to commit, made every later run report "dirty".

**Fix.** Unknown is recorded as unknown (`null`), git state is read once per invocation, and files under
`results/` do not count as dirty. All 18 baseline files record commit 40d0bf5 and a clean tree.

**Concept.** Provenance is part of the measurement. A benchmark number without the commit, model, settings and
command that produced it cannot be reproduced or compared later.

## 11. Tooling mistake: `pkill -f` killed its own shell

**What happened.** `pkill -f "ollama serve"` matches against full command lines, and the shell running the
command had that text in its own command line. It killed itself twice, once leaving the server stopped with
nothing restarted.

**Fix.** `kill $(pgrep -x ollama)`, which matches the process name exactly.

## Known limits carried forward

- **Coordinated omission.** The load is closed-loop: a slow server also slows the arrival of new requests, which
  hides queueing delay. Latency percentiles here are optimistic compared with real traffic. An open loop with a
  fixed arrival rate is a stretch goal.
- **Time to first token is noisier than throughput.** Its p50 varied by up to 19% between runs (about 20 ms at
  concurrency 16) while throughput stayed within 5%.
- **Peak VRAM** is whole-GPU usage sampled once per second, so it includes the desktop (about 750 MiB) and can miss
  short peaks.
- **Warm-up reuses the measured prompts**, which will favour engines with prefix caching in Milestone 5.
- **`torch` was a hard dependency** of the package that lyrebird imports for timing. Fixed after the milestone:
  it moved to the `engine` extra, so the base install is the harness and `httpx` only.
