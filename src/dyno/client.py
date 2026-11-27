"""One streaming chat-completions request against an OpenAI-compatible endpoint."""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field

import httpx


@dataclass
class RequestResult:
    prompt_id: str
    client_id: int
    t_send: float
    max_tokens: int
    t_first: float | None = None
    t_last: float | None = None
    chunk_times: list[float] = field(default_factory=list)
    output_tokens: int | None = None
    prompt_tokens: int | None = None
    token_count_source: str = "chunks"
    finish_reason: str | None = None
    error: str | None = None


async def stream_chat(
    client: httpx.AsyncClient,
    base_url: str,
    model: str,
    messages: list[dict],
    *,
    max_tokens: int,
    temperature: float = 0.0,
    t0: float,
    prompt_id: str = "",
    client_id: int = 0,
    api_key: str | None = None,
) -> RequestResult:
    body = {
        "model": model,
        "messages": messages,
        "stream": True,
        "stream_options": {"include_usage": True},
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    result = RequestResult(
        prompt_id=prompt_id, client_id=client_id, t_send=time.perf_counter() - t0, max_tokens=max_tokens
    )
    raw: list[tuple[float, str]] = []  # hot path: timestamp + raw line only
    try:
        async with client.stream(
            "POST", f"{base_url.rstrip('/')}/chat/completions", json=body, headers=headers
        ) as resp:
            if resp.status_code != 200:
                text = (await resp.aread()).decode(errors="replace")[:200]
                raise RuntimeError(f"HTTP {resp.status_code}: {text}")
            async for line in resp.aiter_lines():
                if line.startswith("data:"):
                    raw.append((time.perf_counter() - t0, line))
        _parse(result, raw)
    except Exception as e:  # recorded as the request's error; CancelledError is BaseException and passes
        result.error = f"{type(e).__name__}: {e}"
    return result


def _parse(result: RequestResult, raw: list[tuple[float, str]]) -> None:
    saw_done = False
    for t, line in raw:
        payload = line[5:].strip()
        if payload == "[DONE]":
            saw_done = True
            continue
        chunk = json.loads(payload)
        if not isinstance(chunk, dict):
            raise ValueError(f"non-object chunk: {payload[:80]}")
        if "error" in chunk:
            raise ValueError(f"error in stream: {chunk['error']}")
        usage = chunk.get("usage")
        if usage is not None:
            if not isinstance(usage, dict):
                raise ValueError(f"bad usage: {usage!r}")
            for key, attr in (("completion_tokens", "output_tokens"), ("prompt_tokens", "prompt_tokens")):
                v = usage.get(key)
                if v is not None and (not isinstance(v, int) or isinstance(v, bool)):
                    raise ValueError(f"bad usage.{key}: {v!r}")
                if v is not None:
                    setattr(result, attr, v)
        choices = chunk.get("choices") or []
        if not isinstance(choices, list):
            raise ValueError("bad choices")
        for choice in choices:
            if not isinstance(choice, dict):
                raise ValueError("bad choice")
            delta = choice.get("delta") or {}
            if not isinstance(delta, dict):
                raise ValueError("bad delta")
            content = delta.get("content")
            if isinstance(content, str) and content:
                result.chunk_times.append(t)
            if choice.get("finish_reason"):
                result.finish_reason = choice["finish_reason"]
    if not saw_done and result.finish_reason is None:
        raise ValueError("stream ended without [DONE] or finish_reason")
    if not result.chunk_times:
        raise ValueError("no content")
    result.t_first = result.chunk_times[0]
    result.t_last = result.chunk_times[-1]
    if result.output_tokens is not None:
        result.token_count_source = "usage"
    else:
        result.output_tokens = len(result.chunk_times)
        result.token_count_source = "chunks"
