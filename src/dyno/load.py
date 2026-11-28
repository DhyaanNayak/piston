"""Closed-loop load run against an OpenAI-compatible streaming endpoint."""
from __future__ import annotations

import asyncio
import hashlib
import json
import os
import subprocess
import time
from contextlib import nullcontext
from dataclasses import asdict
from datetime import datetime, timezone
from importlib import resources
from pathlib import Path

import httpx

from .client import RequestResult, stream_chat
from .metrics import summarize
from .vram import VramSampler

SCHEMA_VERSION = 1
TEMPERATURE = 0.0
FALLBACK_MAX_TOKENS = 128  # only for prompt rows lacking max_tokens and no CLI override
MIN_REQUESTS = 40
REQUESTS_PER_WORKER = 4


class DynoError(RuntimeError):
    """Run cannot proceed (e.g. every warm-up/priming request failed)."""


def default_requests(concurrency: int) -> int:
    return max(MIN_REQUESTS, REQUESTS_PER_WORKER * concurrency)


def _validate_prompt(row: object, lineno: int) -> None:
    def bad(why: str) -> ValueError:
        return ValueError(f"prompts line {lineno}: {why}")

    if not isinstance(row, dict):
        raise bad("not a JSON object")
    if not isinstance(row.get("id"), str):
        raise bad("id must be a string")
    msgs = row.get("messages")
    if not isinstance(msgs, list) or not msgs:
        raise bad("messages must be a non-empty list")
    for m in msgs:
        if not (isinstance(m, dict) and isinstance(m.get("role"), str) and isinstance(m.get("content"), str)):
            raise bad("each message needs string role and content")
    mt = row.get("max_tokens")
    if "max_tokens" in row and (not isinstance(mt, int) or isinstance(mt, bool) or mt < 1):
        raise bad("max_tokens must be a positive integer")


def load_prompts(path: Path | None) -> list[dict]:
    text = (
        resources.files("dyno").joinpath("prompts.jsonl").read_text()
        if path is None
        else Path(path).read_text()
    )
    rows = []
    for lineno, line in enumerate(text.splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as e:
            raise ValueError(f"prompts line {lineno}: invalid JSON: {e}") from e
        _validate_prompt(row, lineno)
        rows.append(row)
    if not rows:
        raise ValueError("prompts file has no rows")
    return rows


def prompt_file_info(path: Path | None) -> dict:
    """Path and sha256 of the file's raw bytes; the packaged default when path is None."""
    if path is None:
        res = resources.files("dyno").joinpath("prompts.jsonl")
        return {"path": "dyno/prompts.jsonl (packaged)", "sha256": hashlib.sha256(res.read_bytes()).hexdigest()}
    return {"path": str(path), "sha256": hashlib.sha256(Path(path).read_bytes()).hexdigest()}


def _prompts_sha256(prompts: list[dict]) -> str:
    return hashlib.sha256(json.dumps(prompts, sort_keys=True).encode()).hexdigest()


def _git(*args: str) -> str | None:
    """None when not in a git checkout or git is missing (metadata only)."""
    try:
        out = subprocess.run(["git", *args], capture_output=True, text=True, timeout=10)
    except FileNotFoundError:
        return None
    return out.stdout.strip() if out.returncode == 0 else None


def collect_git_info() -> dict:
    """git_dirty is None when unknown. Output under results/ is data, not code, so it never counts as dirty."""
    status = _git("status", "--porcelain", "--", ".", ":(exclude,top)results")
    return {"git_commit": _git("rev-parse", "HEAD"), "git_dirty": None if status is None else bool(status)}


def _fail_fast(stage: str, results: list[RequestResult]) -> None:
    if results and all(r.error for r in results):
        raise DynoError(f"all {len(results)} {stage} requests failed; first error: {results[0].error}")


async def run_load(
    base_url: str,
    model: str,
    prompts: list[dict],
    *,
    concurrency: int,
    num_requests: int | None = None,
    max_tokens: int | None = None,
    warmup: int = 0,
    engine: str = "unknown",
    timeout: float = 120.0,
    api_key: str | None = None,
    sample_vram: bool = True,
    git_info: dict | None = None,
    warmup_prompts: list[dict] | None = None,
    prompt_files: dict | None = None,
) -> dict:
    if concurrency < 1:
        raise ValueError("concurrency must be >= 1")
    if num_requests is None:
        num_requests = default_requests(concurrency)
    if num_requests < 1:
        raise ValueError("num_requests must be >= 1")
    limits = httpx.Limits(max_connections=concurrency + 1, max_keepalive_connections=concurrency + 1)

    def max_tokens_for(p: dict) -> int:
        return max_tokens if max_tokens is not None else p.get("max_tokens", FALLBACK_MAX_TOKENS)

    warm_pool = warmup_prompts if warmup_prompts is not None else prompts

    async def one(
        client: httpx.AsyncClient, i: int, client_id: int, t0: float, pool: list[dict] = prompts
    ) -> RequestResult:
        p = pool[i % len(pool)]
        return await stream_chat(
            client, base_url, model, p["messages"],
            max_tokens=max_tokens_for(p), temperature=TEMPERATURE, t0=t0,
            prompt_id=p["id"], client_id=client_id, api_key=api_key,
        )

    info = git_info if git_info is not None else collect_git_info()
    started_at = datetime.now(timezone.utc).isoformat()
    results: list[tuple[int, RequestResult]] = []
    counter = iter(range(num_requests))

    async def worker(client: httpx.AsyncClient, client_id: int, t0: float) -> None:
        for i in counter:  # shared iterator: next() is atomic between awaits
            results.append((i, await one(client, i, client_id, t0)))

    with VramSampler() if sample_vram else nullcontext() as sampler:
        async with httpx.AsyncClient(timeout=httpx.Timeout(timeout), limits=limits) as client:
            for w in range(warmup):
                _fail_fast("warm-up", [await one(client, w, 0, time.perf_counter(), warm_pool)])
            primed = await asyncio.gather(*(one(client, c, c, time.perf_counter(), warm_pool) for c in range(concurrency)))
            _fail_fast("priming", list(primed))
            t0 = time.perf_counter()
            async with asyncio.TaskGroup() as tg:
                for c in range(concurrency):
                    tg.create_task(worker(client, c, t0))
            wall = time.perf_counter() - t0
    peak = sampler.peak_mib if sampler else None

    results.sort(key=lambda x: x[0])
    rs = [r for _, r in results]
    limits_used = {max_tokens_for(p) for p in prompts}
    return {
        "schema_version": SCHEMA_VERSION,
        "engine": engine,
        "model": model,
        "base_url": base_url,
        "concurrency": concurrency,
        "num_requests": num_requests,
        "warmup_requests": warmup,
        "priming_requests": concurrency,
        "max_tokens": limits_used.pop() if len(limits_used) == 1 else None,  # None: varies per prompt
        "temperature": TEMPERATURE,
        "prompts_sha256": _prompts_sha256(prompts),
        "prompt_files": prompt_files,  # {"prompts": {path, sha256}, "warmup_prompts": {path, sha256} | None}
        "git_commit": info["git_commit"],
        "git_dirty": info["git_dirty"],
        "started_at": started_at,
        "wall_time_s": wall,
        "peak_vram_mib": peak,
        "requests": [asdict(r) for r in rs],
        "summary": summarize(rs, wall),
    }


def write_run(run: dict, out_dir: Path) -> Path:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.fromisoformat(run["started_at"]).astimezone(timezone.utc)
    stamp = ts.strftime("%Y%m%dT%H%M%S") + f"{ts.microsecond // 1000:03d}"
    path = out_dir / f"{run['engine']}_c{run['concurrency']:02d}_{stamp}.json"
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(run, indent=2))
    os.replace(tmp, path)
    return path
