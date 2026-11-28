"""OpenAI-compatible streaming endpoint over a Runner.

One dedicated worker thread owns the GPU and runs jobs one at a time; the event loop only moves tokens to
clients. Tokens cross threads through loop.call_soon_threadsafe into a per-request asyncio.Queue.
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
from contextlib import asynccontextmanager, closing
from dataclasses import dataclass, field
from typing import Protocol

import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field

from .sampling import SEED_LIMIT, TEMPERATURE_MAX, TOP_P_MAX, SamplingParams

DEFAULT_MAX_TOKENS = 256
DISCONNECT_POLL_SECONDS = 0.25
logger = logging.getLogger(__name__)


class Detokenizer(Protocol):
    def feed(self, token_id: int) -> str: ...
    def flush(self) -> str: ...


@dataclass
class Sequence:
    """One generation's state, owned by whoever drives the runner (the worker thread), not by the Runner.

    Keeping per-sequence state here, not on the Runner, is what lets a batching scheduler hold many at once.
    `finish_reason` stays None until the runner sets "stop" (EOS) or "length" (max_tokens); a cancelled
    sequence never gets one.
    """

    prompt_ids: list[int]
    max_tokens: int
    sampling: SamplingParams = field(default_factory=SamplingParams)
    output_ids: list[int] = field(default_factory=list)
    finish_reason: str | None = None
    cancelled: threading.Event = field(default_factory=threading.Event)
    cache: object | None = None  # the KV cache while generating (set and cleared by the runner)
    prefill_s: float | None = None  # first pass over the prompt, incl. choosing the first token
    decode_step_s: list[float] = field(default_factory=list)  # one entry per later token


class EngineRunner(Protocol):
    model_id: str
    max_context: int

    def encode(self, messages: list[dict]) -> list[int]: ...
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


@dataclass
class Job:
    prompt_ids: list[int]
    max_tokens: int
    loop: asyncio.AbstractEventLoop
    # items: ("start", prompt_len) | ("token", id) | ("timing", (prefill_s, decode_step_s)) | ("done", finish_reason)
    #        | ("error", exception)
    out: asyncio.Queue
    sampling: SamplingParams = field(default_factory=SamplingParams)
    cancelled: threading.Event = field(default_factory=threading.Event)


def _post(job: Job, event: tuple[str, object]) -> None:
    """Hand an event to the request's event loop. A closed loop means the server is shutting down: cancel."""
    try:
        job.loop.call_soon_threadsafe(job.out.put_nowait, event)
    except RuntimeError:  # "Event loop is closed": nobody is listening any more
        job.cancelled.set()


def _run_one(runner: EngineRunner, job: Job) -> None:
    seq = Sequence(job.prompt_ids, job.max_tokens, job.sampling, cancelled=job.cancelled)
    _post(job, ("start", len(seq.prompt_ids)))
    with closing(runner.generate(seq)) as tokens:  # closing: a cancelled sequence frees its cache at once
        for token in tokens:
            if job.cancelled.is_set():
                return
            _post(job, ("token", token))
    if seq.prefill_s is not None:
        mean_step = sum(seq.decode_step_s) / len(seq.decode_step_s) if seq.decode_step_s else None
        logger.info(
            "request done: prompt_tokens=%d completion_tokens=%d prefill_ms=%.2f decode_step_ms_mean=%s",
            len(seq.prompt_ids), len(seq.output_ids), seq.prefill_s * 1e3,
            "n/a" if mean_step is None else f"{mean_step * 1e3:.2f}",
        )
        _post(job, ("timing", (seq.prefill_s, mean_step)))
    if not job.cancelled.is_set():
        _post(job, ("done", seq.finish_reason))


def _worker(runner: EngineRunner, jobs: queue.Queue) -> None:
    """GPU thread: serial job loop. A None job is the shutdown signal. No job can kill the thread."""
    while (job := jobs.get()) is not None:
        if job.cancelled.is_set():
            continue
        try:
            _run_one(runner, job)
        except Exception as e:  # reported to the waiting request instead of leaving it hanging
            logger.exception("generation failed")
            _post(job, ("error", e))


def _chunk(rid: str, created: int, model: str, choices: list[dict], usage: dict | None = None) -> str:
    body = {"id": rid, "object": "chat.completion.chunk", "created": created, "model": model, "choices": choices}
    if usage is not None:
        body["usage"] = usage
    return f"data: {json.dumps(body, ensure_ascii=False)}\n\n"


def create_app(runner: EngineRunner) -> FastAPI:
    jobs: queue.Queue = queue.Queue()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        thread = threading.Thread(target=_worker, args=(runner, jobs), name="gpu-worker", daemon=True)
        thread.start()
        yield
        jobs.put(None)
        thread.join()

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
    async def models() -> dict:
        return {"object": "list", "data": [{"id": runner.model_id, "object": "model", "owned_by": "piston"}]}

    @app.post("/v1/chat/completions")
    async def chat(req: ChatRequest, request: Request):
        """Greedy unless temperature > 0; then temperature/top_p/seed drive sampling (see piston.sampling)."""
        try:
            prompt_ids = await asyncio.to_thread(runner.encode, req.messages)  # chat template off the loop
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
        sampling = SamplingParams(req.temperature, req.top_p, req.seed)
        job = Job(prompt_ids, req.max_tokens, asyncio.get_running_loop(), asyncio.Queue(), sampling)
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

        if not req.stream:
            parts: list[str] = []
            finish = "length"
            try:
                async for kind, value in run_job(job, request):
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

        async def sse() -> AsyncIterator[str]:
            yield _chunk(rid, created, model, [{"index": 0, "delta": {"role": "assistant", "content": ""}, "finish_reason": None}])
            finish = "length"
            try:
                async for kind, value in run_job(job):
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

        return StreamingResponse(sse(), media_type="text/event-stream")

    return app


def main() -> None:
    from .runner import DEFAULT_MODEL, MODES, Runner

    parser = argparse.ArgumentParser(prog="piston", description="OpenAI-compatible streaming server")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--mode", choices=MODES, default="kv", help="kv: KV-cache decoding; naive: re-run the full sequence")
    args = parser.parse_args()
    # uvicorn configures only its own loggers; without this the per-request timing line is silently dropped.
    logging.basicConfig(level=logging.INFO, format="%(levelname)s:     %(name)s: %(message)s")
    uvicorn.run(create_app(Runner(args.model, mode=args.mode)), host=args.host, port=args.port)


if __name__ == "__main__":
    main()
