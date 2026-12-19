"""OpenAI-compatible streaming endpoint over a Runner.

One dedicated worker thread owns the GPU; the event loop only moves tokens to clients. The thread runs either the
continuous batching scheduler (piston.graph_scheduler by default, or piston.scheduler) or the serial loop here, one job at a time (the M3
reference). Tokens cross threads through loop.call_soon_threadsafe into a per-request asyncio.Queue.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import logging
import queue
import threading
import time
import uuid
from collections.abc import AsyncIterator, Iterator
from contextlib import aclosing, asynccontextmanager, closing
from typing import Protocol

import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field
from starlette.background import BackgroundTask

from .jobs import Encoded, Job, post
from .prefix_cache import DEFAULT_PREFIX_CACHE_TOKENS
from .params import SEED_LIMIT, TEMPERATURE_MAX, TOP_P_MAX, SamplingParams
from .sequence import Sequence

DEFAULT_MAX_TOKENS = 256
DEFAULT_MAX_QUEUE = 64  # requests allowed to wait beyond what the scheduler runs at once; more get a 503
DISCONNECT_POLL_SECONDS = 0.25
SCHEDULERS = ("graph", "continuous", "serial")
SHUTDOWN_JOIN_SECONDS = 30.0  # lifespan waits this long for the GPU thread after the shutdown sentinel
SMALL_SLOT_TOKENS = 1024  # graph scheduler: below this many tokens per slot, start-up warns (most chats will not fit)
logger = logging.getLogger(__name__)


class Detokenizer(Protocol):
    def feed(self, token_id: int) -> str: ...
    def flush(self) -> str: ...


class EngineRunner(Protocol):
    model_id: str
    max_context: int

    def encode(self, messages: list[dict]) -> list[int]: ...
    def encode_with_prefix(self, messages: list[dict]) -> Encoded: ...
    def generate(self, seq: Sequence) -> Iterator[int]: ...
    def detokenizer(self) -> Detokenizer: ...


class StreamOptions(BaseModel):
    include_usage: bool = False


class ChatRequest(BaseModel):
    """Accepted body. temperature 0 (or unset) is greedy; top_p and seed apply when sampling."""

    model: str | None = None
    messages: list[dict]
    stream: bool = False
    max_tokens: int = Field(DEFAULT_MAX_TOKENS, ge=1)
    temperature: float | None = Field(None, ge=0, le=TEMPERATURE_MAX)
    top_p: float | None = Field(None, gt=0, le=TOP_P_MAX)
    seed: int | None = Field(default=None, ge=0, lt=SEED_LIMIT)
    stream_options: StreamOptions | None = None


def _run_one(runner: EngineRunner, job: Job) -> None:
    seq = Sequence(job.prompt_ids, job.max_tokens, job.sampling, cancelled=job.cancelled)
    post(job, ("start", len(seq.prompt_ids)))
    with closing(runner.generate(seq)) as tokens:  # closing: a cancelled sequence frees its cache at once
        for token in tokens:
            if job.cancelled.is_set():
                return
            post(job, ("token", token))
    if seq.prefill_s is not None:
        mean_step = sum(seq.decode_step_s) / len(seq.decode_step_s) if seq.decode_step_s else None
        logger.info(
            "request done: prompt_tokens=%d completion_tokens=%d prefill_ms=%.2f decode_step_ms_mean=%s",
            len(seq.prompt_ids), len(seq.output_ids), seq.prefill_s * 1e3,
            "n/a" if mean_step is None else f"{mean_step * 1e3:.2f}",
        )
        post(job, ("timing", (seq.prefill_s, mean_step)))
    if not job.cancelled.is_set():
        post(job, ("done", seq.finish_reason))


def _worker(runner: EngineRunner, jobs: queue.Queue) -> None:
    """GPU thread: serial job loop. A None job is the shutdown signal. No job can kill the thread."""
    while (job := jobs.get()) is not None:
        if job.cancelled.is_set():
            continue
        try:
            _run_one(runner, job)
        except Exception as e:  # reported to the waiting request instead of leaving it hanging
            logger.exception("generation failed")
            post(job, ("error", e))


def _chunk(rid: str, created: int, model: str, choices: list[dict], usage: dict | None = None) -> str:
    body = {"id": rid, "object": "chat.completion.chunk", "created": created, "model": model, "choices": choices}
    if usage is not None:
        body["usage"] = usage
    return f"data: {json.dumps(body, ensure_ascii=False)}\n\n"


def create_app(
    runner: EngineRunner,
    scheduler: str = "continuous",
    max_batch: int | None = None,
    max_cache_tokens: int | None = None,
    max_prefill_tokens: int | None = None,
    max_queue: int = DEFAULT_MAX_QUEUE,
    prefix_cache_tokens: int | None = None,
    cuda_graphs: bool = True,
) -> FastAPI:
    """scheduler "graph" (piston.graph_scheduler: fixed cache slots, forward replayed as CUDA graphs) and
    "continuous" (piston.scheduler, the M4/M5 path over the HF forward) need a real piston Runner (they drive the
    model directly); "serial" only needs runner.generate. max_batch and max_cache_tokens are the batching
    schedulers' admission limits; None means piston.scheduler's defaults (resolved here so this module never imports
    torch for the serial path). For "graph" the cache is max_batch slots of max_cache_tokens // max_batch tokens, and
    cuda_graphs=False runs the same forward without recording it (for A/B runs and debugging). Start-up waits for
    the graph scheduler's engine (slots allocated, graphs recorded) before the app serves. The default here is
    still "continuous"; the CLI's default is "graph".
    prefix_cache_tokens is the batching schedulers' prefix-cache budget in tokens (0 disables; None: the default).
    max_queue bounds the requests waiting behind the running ones: at max_batch + max_queue in flight (1 +
    max_queue for the serial scheduler) new requests are refused with 503 before they are queued."""
    if max_queue < 1:
        raise ValueError(f"max_queue must be >= 1, got {max_queue}")
    in_flight_cap = 1 + max_queue
    in_flight = 0  # requests accepted and not yet finished with; only the event-loop thread touches it, so no lock
    jobs: queue.Queue = queue.Queue()
    ready: threading.Event | None = None  # graph only: set when the engine has finished starting
    over_budget = None  # batching schedulers only: (prompt_len, max_tokens) -> refusal message, or None if it fits
    if scheduler in ("graph", "continuous"):
        from . import scheduler as sched

        max_batch = sched.DEFAULT_MAX_BATCH if max_batch is None else max_batch
        max_cache_tokens = sched.DEFAULT_MAX_CACHE_TOKENS if max_cache_tokens is None else max_cache_tokens
        max_prefill_tokens = sched.DEFAULT_MAX_PREFILL_TOKENS if max_prefill_tokens is None else max_prefill_tokens
        if max_batch < 1 or max_cache_tokens < 1 or max_prefill_tokens < 1:
            raise ValueError(
                "max_batch, max_cache_tokens and max_prefill_tokens must be >= 1, "
                f"got {max_batch}, {max_cache_tokens} and {max_prefill_tokens}"
            )
        prefix_cache_tokens = DEFAULT_PREFIX_CACHE_TOKENS if prefix_cache_tokens is None else prefix_cache_tokens
        if prefix_cache_tokens < 0:
            raise ValueError(f"prefix_cache_tokens must be >= 0, got {prefix_cache_tokens}")
        in_flight_cap = max_batch + max_queue
        args = (runner, jobs, max_batch, max_cache_tokens, max_prefill_tokens, prefix_cache_tokens)
        if scheduler == "graph":
            from . import graph_scheduler

            slot_tokens = graph_scheduler.slot_tokens_for(max_batch, max_cache_tokens, runner.max_context)
            if slot_tokens < 2:
                raise ValueError(
                    f"max_cache_tokens ({max_cache_tokens}) / max_batch ({max_batch}) leaves {slot_tokens} tokens per "
                    "slot; a slot needs at least 2"
                )
            logger.info(
                "graph scheduler: %d slots of %d tokens (a request's prompt + max_tokens must fit one slot)",
                max_batch, slot_tokens,
            )
            if slot_tokens < SMALL_SLOT_TOKENS:
                logger.warning(
                    "slots hold only %d tokens: most chat requests will be refused. Lower --max-batch or raise "
                    "--max-cache-tokens", slot_tokens,
                )
            ready = threading.Event()
            target, args = graph_scheduler.run_graph_scheduler, (*args, cuda_graphs, ready)

            def over_budget(prompt_len: int, max_tokens: int) -> str | None:
                return graph_scheduler.over_slot_message(prompt_len, max_tokens, slot_tokens)
        else:
            target = sched.run_scheduler

            def over_budget(prompt_len: int, max_tokens: int) -> str | None:
                return sched.over_budget_message(prompt_len, max_tokens, max_cache_tokens)
    elif scheduler == "serial":
        target, args = _worker, (runner, jobs)
    else:
        raise ValueError(f"scheduler must be one of {SCHEDULERS}, got {scheduler!r}")

    worker: threading.Thread | None = None

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        nonlocal worker
        worker = thread = threading.Thread(target=target, args=args, name="gpu-worker", daemon=True)
        thread.start()
        try:
            if ready is not None:
                while not await asyncio.to_thread(ready.wait, 0.1):
                    if not thread.is_alive():
                        raise RuntimeError("GPU worker failed to start. See the engine log for details.")
            yield
        finally:
            jobs.put(None)
            thread.join(timeout=SHUTDOWN_JOIN_SECONDS)
            if thread.is_alive():
                logger.error("GPU thread still running %.0f s after shutdown", SHUTDOWN_JOIN_SECONDS)

    app = FastAPI(lifespan=lifespan)

    async def run_job(job: Job, request: Request | None = None) -> AsyncIterator[tuple[str, object]]:
        """Queue the job and yield its events. With `request`, poll for client disconnect while waiting."""
        jobs.put(job)
        last_check = time.monotonic()
        try:
            while True:
                getter = asyncio.ensure_future(job.out.get())
                try:
                    while True:
                        done, _ = await asyncio.wait({getter}, timeout=DISCONNECT_POLL_SECONDS)
                        # Check on a clock, not only on timeouts: a fast producer never lets the wait time out.
                        if request is not None and time.monotonic() - last_check >= DISCONNECT_POLL_SECONDS:
                            last_check = time.monotonic()
                            if await request.is_disconnected():
                                return
                        if done:
                            break
                finally:
                    if not getter.done():
                        getter.cancel()
                kind, value = getter.result()
                if kind == "error":
                    raise value
                yield kind, value
                if kind == "done":
                    return
        finally:
            job.cancelled.set()  # client went away (or finished): the worker stops at the next token

    def error_body(e: Exception) -> dict:
        return {"error": {"message": str(e) or type(e).__name__, "type": "server_error"}}

    @app.get("/v1/models")
    async def models():
        if worker is None or not worker.is_alive() or (ready is not None and not ready.is_set()):
            return JSONResponse({"error": {"message": "GPU worker unavailable"}}, status_code=503)
        model = {"id": runner.model_id, "object": "model", "owned_by": "piston"}
        if revision := getattr(runner, "model_revision", None):
            model["revision"] = revision
        return {"object": "list", "data": [model]}

    @app.post("/v1/chat/completions")
    async def chat(req: ChatRequest, request: Request):
        """Greedy unless temperature > 0; then temperature/top_p/seed drive sampling (see piston.sampling)."""
        if worker is not None and not worker.is_alive():  # nothing would ever answer: fail now, not by hanging
            body = {"error": {"message": "the GPU worker has stopped; restart the server", "type": "server_error"}}
            return JSONResponse(body, status_code=503)
        try:
            encoded = await asyncio.to_thread(runner.encode_with_prefix, req.messages)
            prompt_ids = encoded.ids  # chat template off the loop
        except Exception as e:  # malformed messages / template errors are the client's fault
            logger.warning("encode failed: %s", e)
            body = {"error": {"message": f"invalid messages: {e}", "type": "invalid_request_error"}}
            return JSONResponse(body, status_code=400)
        if len(prompt_ids) + req.max_tokens > runner.max_context:
            msg = (
                f"prompt ({len(prompt_ids)} tokens) + max_tokens ({req.max_tokens}) exceeds the model's "
                f"context length of {runner.max_context}"
            )
            body = {"error": {"message": msg, "type": "invalid_request_error", "code": "context_length_exceeded"}}
            return JSONResponse(body, status_code=400)
        if over_budget is not None and (msg := over_budget(len(prompt_ids), req.max_tokens)) is not None:
            body = {"error": {"message": msg, "type": "invalid_request_error", "code": "cache_budget_exceeded"}}
            return JSONResponse(body, status_code=400)
        sampling = SamplingParams(req.temperature, req.top_p, req.seed)
        job = Job(
            prompt_ids, req.max_tokens, asyncio.get_running_loop(), asyncio.Queue(), sampling, prefix_len=encoded.prefix_len
        )
        detok = runner.detokenizer()
        rid, created, model = f"chatcmpl-{uuid.uuid4().hex}", int(time.time()), req.model or runner.model_id
        counts = {"prompt_tokens": 0, "completion_tokens": 0}
        timing: dict[str, float] = {}  # piston extras; dyno ignores unknown usage fields

        def usage() -> dict:
            p, n = counts["prompt_tokens"], counts["completion_tokens"]
            return {"prompt_tokens": p, "completion_tokens": n, "total_tokens": p + n, **timing}

        def record_timing(value: tuple[float, float | None]) -> None:
            prefill_s, mean_step_s = value
            timing["piston_prefill_ms"] = prefill_s * 1e3
            if mean_step_s is not None:
                timing["piston_decode_ms_mean"] = mean_step_s * 1e3

        nonlocal in_flight
        # Check and reserve with no await between them, so a burst cannot all pass the check. A stream only reaches
        # run_job after the handler returns, which is why the slot is held here, not there.
        if in_flight >= in_flight_cap:
            msg = f"server busy: {in_flight} requests in flight (limit {in_flight_cap})"
            body = {"error": {"message": msg, "type": "server_error", "code": "queue_full"}}
            return JSONResponse(body, status_code=503, headers={"Retry-After": "1"})
        in_flight += 1
        released = False

        def release() -> None:  # idempotent: the stream's finally and the response's background task both call it
            nonlocal in_flight, released
            if not released:
                released = True
                in_flight -= 1

        if not req.stream:
            parts: list[str] = []
            finish = "length"
            try:
                async with aclosing(run_job(job, request)) as events:
                    async for kind, value in events:
                        if kind == "start":
                            counts["prompt_tokens"] = value
                        elif kind == "token":
                            counts["completion_tokens"] += 1
                            parts.append(detok.feed(value))
                        elif kind == "timing":
                            record_timing(value)
                        else:
                            finish = value
            except Exception as e:
                logger.exception("request failed")
                return JSONResponse(error_body(e), status_code=500)
            finally:
                release()
            parts.append(detok.flush())
            return JSONResponse(
                {
                    "id": rid,
                    "object": "chat.completion",
                    "created": created,
                    "model": model,
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": "".join(parts)},
                            "finish_reason": finish,
                        }
                    ],
                    "usage": usage(),
                }
            )

        async def sse_chunks() -> AsyncIterator[str]:
            yield _chunk(rid, created, model, [{"index": 0, "delta": {"role": "assistant", "content": ""}, "finish_reason": None}])
            finish = "length"
            try:
                async with aclosing(run_job(job)) as events:  # closed on exit, even when the client leaves mid-stream
                    async for kind, value in events:
                        if kind == "start":
                            counts["prompt_tokens"] = value
                        elif kind == "token":
                            counts["completion_tokens"] += 1
                            text = detok.feed(value)
                            if text:  # held-back partial characters produce no chunk
                                yield _chunk(rid, created, model, [{"index": 0, "delta": {"content": text}, "finish_reason": None}])
                        elif kind == "timing":
                            record_timing(value)
                        else:
                            finish = value
            except Exception as e:  # headers are already sent: report in-band, then end the stream cleanly
                logger.exception("stream failed")
                yield f"data: {json.dumps(error_body(e), ensure_ascii=False)}\n\n"
                yield "data: [DONE]\n\n"
                return
            tail = detok.flush()
            if tail:
                yield _chunk(rid, created, model, [{"index": 0, "delta": {"content": tail}, "finish_reason": None}])
            yield _chunk(rid, created, model, [{"index": 0, "delta": {}, "finish_reason": finish}])
            # Always sent (OpenAI only sends it on stream_options.include_usage; harmless extra for other clients).
            yield _chunk(rid, created, model, [], usage())
            yield "data: [DONE]\n\n"

        async def sse() -> AsyncIterator[str]:
            try:
                async with aclosing(sse_chunks()) as chunks:
                    async for chunk in chunks:
                        yield chunk
            finally:
                release()

        try:
            # background: a response that never starts streaming (client gone first) still releases the slot
            return StreamingResponse(sse(), media_type="text/event-stream", background=BackgroundTask(release))
        except BaseException:
            release()
            raise

    return app


def _positive_int(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError(f"must be >= 1, got {value}")
    return value


def _non_negative_int(text: str) -> int:
    value = int(text)
    if value < 0:
        raise argparse.ArgumentTypeError(f"must be >= 0, got {value}")
    return value


def main() -> None:
    from .runner import DEFAULT_MODEL, MODES, Runner
    from .scheduler import DEFAULT_MAX_BATCH, DEFAULT_MAX_CACHE_TOKENS, DEFAULT_MAX_PREFILL_TOKENS

    parser = argparse.ArgumentParser(prog="piston", description="OpenAI-compatible streaming server")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument(
        "--mode", choices=MODES, default="kv",
        help="serial scheduler only. kv: KV-cache decoding; naive: re-run the full sequence",
    )
    parser.add_argument(
        "--scheduler", choices=SCHEDULERS, default="graph",
        help="graph: continuous batching over fixed cache slots, forward replayed as CUDA graphs (Milestone 6); "
        "continuous: the Milestone 4/5 batching scheduler over the Hugging Face forward; serial: one at a time",
    )
    parser.add_argument(
        "--no-cuda-graphs", action="store_true",
        help="graph: run the same forward without recording and replaying it (for A/B runs and debugging)",
    )
    parser.add_argument("--max-batch", type=_positive_int, default=DEFAULT_MAX_BATCH, help="graph, continuous: most rows per step (graph: the number of cache slots)")
    parser.add_argument(
        "--max-prefill-tokens", type=_positive_int, default=DEFAULT_MAX_PREFILL_TOKENS,
        help="graph, continuous: cap on newcomers x longest prompt in one prefill forward (a long prompt still runs alone)",
    )
    parser.add_argument(
        "--max-queue", type=_positive_int, default=DEFAULT_MAX_QUEUE,
        help="requests allowed to wait beyond the running ones; more get HTTP 503 with Retry-After",
    )
    parser.add_argument(
        "--max-cache-tokens", type=_positive_int, default=DEFAULT_MAX_CACHE_TOKENS,
        help="graph: total cache tokens, split evenly into --max-batch slots; one request's prompt + max_tokens must "
        "fit one slot. continuous: admit while (rows + 1) * longest (prompt + max_tokens) fits in this many cache "
        "tokens. The prefix store (--prefix-cache-tokens) is outside this budget",
    )
    parser.add_argument(
        "--prefix-cache-tokens", type=_non_negative_int, default=DEFAULT_PREFIX_CACHE_TOKENS,
        help="graph, continuous: token budget of the shared system-prompt KV cache (~12 KiB/token for Qwen2.5-0.5B fp16); "
        "0 disables. The serial scheduler ignores it",
    )
    args = parser.parse_args()
    if args.scheduler != "serial" and args.mode != "kv":
        parser.error("--mode naive needs --scheduler serial (the batching schedulers always use the KV cache)")
    if args.scheduler == "serial" and args.prefix_cache_tokens != DEFAULT_PREFIX_CACHE_TOKENS:
        parser.error("--prefix-cache-tokens needs --scheduler graph or continuous (the serial scheduler has no prefix cache)")
    if args.scheduler != "graph" and args.no_cuda_graphs:
        parser.error("--no-cuda-graphs needs --scheduler graph")
    # uvicorn configures only its own loggers; without this the per-request timing line is silently dropped.
    logging.basicConfig(level=logging.INFO, format="%(levelname)s:     %(name)s: %(message)s")
    app = create_app(
        Runner(args.model, mode=args.mode), args.scheduler, args.max_batch, args.max_cache_tokens,
        args.max_prefill_tokens, args.max_queue, args.prefix_cache_tokens, not args.no_cuda_graphs,
    )
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
