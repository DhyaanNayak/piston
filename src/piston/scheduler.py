"""Continuous batching: requests join and leave the running batch between decode steps (Milestone 4 Stage B).

Static batching (piston.batch) waits for a whole batch to finish, so a 5-token reply holds its slot while a
500-token neighbour runs, and a new request waits for the next batch. Here membership changes every step: a new
request is prefilled alone (batch of 1), its cache is spliced into the running batch, and a finished or cancelled
row is cut out at once. Every step is still one forward for all active rows.

The work is cache surgery. Each layer's keys and values are [batch, kv_heads, seq, head_dim], and rows started at
different times have different lengths. Merge left-pads the shorter side with zeros (attention mask 0 there) and
concatenates on the batch dimension, so every row's newest token stays in the last column. Evict keeps the
surviving rows with index_select and trims leading columns that are padding for every survivor; without the trim
the padded length only ever grows. Positions come from the mask (piston.batch.position_ids), so padding never
shifts a row's rotary positions. Surgery runs only when membership changes, never on a plain step.

Everything here runs on the one GPU thread. The HTTP side only sees Job.out events (piston.jobs.post), and every
job gets exactly one terminal event ("done" or "error"), unless its client already left.
"""
from __future__ import annotations

import logging
import queue
import traceback
from collections import deque
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F

from .batch import NONFINITE_MESSAGE, choose_tokens, decode_batch, left_pad, prefill_batch
from .jobs import Job, post
from .sequence import Sequence

if TYPE_CHECKING:
    from transformers.cache_utils import DynamicCache

    from .runner import Runner

DEFAULT_MAX_BATCH = 32
# Qwen2.5-0.5B fp16 stores 12 KiB of KV cache per token (24 layers x K and V x 2 kv heads x 64 dims x 2 bytes), so
# this default is ~768 MiB for that model; other models need their own figure.
DEFAULT_MAX_CACHE_TOKENS = 65536
SEQ_DIM = -2  # sequence axis of a cache tensor [batch, kv_heads, seq, head_dim]
SHUTDOWN_MESSAGE = "server shutting down"
CRASH_MESSAGE = "scheduler stopped on an internal error; see the server log"
logger = logging.getLogger(__name__)


@dataclass
class _Row:
    job: Job
    seq: Sequence
    generator: torch.Generator | None  # the row's own RNG (None when greedy)
    ended: bool = False  # its terminal event ("done" or "error") was posted; nothing more may follow


@dataclass
class _Batch:
    """The running batch: row i of `cache` and `mask` belongs to rows[i]. mask [B, L] long, 1 = real token."""

    rows: list[_Row]
    cache: DynamicCache
    mask: torch.Tensor


def _zero_pad_left(t: torch.Tensor, width: int, dim: int) -> torch.Tensor:
    """Zero-pad `t` on the left of `dim` up to `width`."""
    missing = width - t.shape[dim]
    if missing == 0:
        return t
    pad = [0, 0] * (t.dim() - 1 - dim % t.dim()) + [missing, 0]  # F.pad lists (left, right) pairs from the last dim
    return F.pad(t, pad)


def merge(parts: list[tuple[DynamicCache, torch.Tensor]]) -> tuple[DynamicCache, torch.Tensor]:
    """Splice several (cache, mask) batches into one, rows in order. Shorter parts are left-padded to the longest:
    zeros in the keys/values, 0 in the mask, so the padding is never attended to. Reuses the first cache object.

    Memory: each layer's merged keys (then values) are built before the old tensors are released, so the peak is
    about twice that one layer's batch cache, transiently; never twice the whole cache.
    """
    width = max(mask.shape[1] for _, mask in parts)
    cache = parts[0][0]
    for i, layer in enumerate(cache.layers):
        layer.keys = torch.cat([_zero_pad_left(c.layers[i].keys, width, SEQ_DIM) for c, _ in parts])
        layer.values = torch.cat([_zero_pad_left(c.layers[i].values, width, SEQ_DIM) for c, _ in parts])
    mask = torch.cat([_zero_pad_left(m, width, -1) for _, m in parts])
    return cache, mask


def evict(cache: DynamicCache, mask: torch.Tensor, keep: list[int]) -> tuple[DynamicCache, torch.Tensor]:
    """Keep only the rows in `keep` (non-empty), then drop leading columns that are padding for every kept row
    (they were only there to line up with a longer row that has now left). Cache updated in place."""
    idx = torch.tensor(keep, device=mask.device)
    mask = mask.index_select(0, idx)
    start = int(mask.any(0).nonzero()[0])  # first column holding a real token for some row
    mask = mask[:, start:]
    for layer in cache.layers:  # slice first, so index_select allocates only the trimmed size
        layer.keys = layer.keys[:, :, start:].index_select(0, idx)
        layer.values = layer.values[:, :, start:].index_select(0, idx)
    return cache, mask


def _intake(jobs: queue.Queue, waiting: deque[Job], block: bool) -> bool:
    """Move queued jobs to `waiting`, blocking for the first one if `block`. True if the shutdown sentinel came."""
    try:
        job = jobs.get() if block else jobs.get_nowait()
        while job is not None:
            waiting.append(job)
            job = jobs.get_nowait()
        return True
    except queue.Empty:
        return False


def over_budget_message(prompt_len: int, max_tokens: int, max_cache_tokens: int) -> str | None:
    """Why a request can never be admitted under the cache budget, or None if it fits alone."""
    if prompt_len + max_tokens <= max_cache_tokens:
        return None
    return (
        f"prompt ({prompt_len} tokens) + max_tokens ({max_tokens}) exceeds the scheduler's cache budget of "
        f"{max_cache_tokens} tokens (--max-cache-tokens)"
    )


def _finish(row: _Row) -> None:
    row.ended = True
    seq = row.seq
    mean_step = sum(seq.decode_step_s) / len(seq.decode_step_s) if seq.decode_step_s else None
    mean_batch = sum(seq.batch_sizes) / len(seq.batch_sizes) if seq.batch_sizes else None
    logger.info(
        "request done: prompt_tokens=%d completion_tokens=%d prefill_ms=%.2f decode_step_ms_mean=%s "
        "batch_size_mean=%s",
        len(seq.prompt_ids), len(seq.output_ids), seq.prefill_s * 1e3,
        "n/a" if mean_step is None else f"{mean_step * 1e3:.2f}",
        "n/a" if mean_batch is None else f"{mean_batch:.1f}",
    )
    post(row.job, ("timing", (seq.prefill_s, mean_step)))
    post(row.job, ("done", seq.finish_reason))


def _emit(runner: Runner, row: _Row, token: int) -> bool:
    """Record and post the row's new token; True while the row still needs more tokens."""
    seq = row.seq
    if token in runner.eos_ids:
        seq.finish_reason = "stop"
    else:
        seq.output_ids.append(token)
        post(row.job, ("token", token))
        if len(seq.output_ids) < seq.max_tokens:
            return True
        seq.finish_reason = "length"
    _finish(row)
    return False


def _fail_job(job: Job, e: BaseException) -> None:
    """Error event with a fresh exception per job: one object raised in many request handlers would grow a shared
    traceback, and the original's frames are what pin cache tensors. Only for jobs that never became a row."""
    post(job, ("error", RuntimeError(str(e) or type(e).__name__)))


def _fail_row(row: _Row, e: BaseException) -> None:
    """Error event unless the row already ended (its "done" went out earlier in the failed step) or its client left."""
    if row.ended or row.job.cancelled.is_set():
        return
    row.ended = True
    _fail_job(row.job, e)


def _prefill(runner: Runner, job: Job) -> tuple[_Row, DynamicCache, torch.Tensor] | None:
    """Run one newcomer's prompt alone and emit its first token. Returns (row, cache, mask) if it continues."""
    seq = Sequence(job.prompt_ids, job.max_tokens, job.sampling, cancelled=job.cancelled)
    row = _Row(job, seq, seq.sampling.make_generator(runner.device))
    post(job, ("start", len(seq.prompt_ids)))
    t0 = runner._now()
    ids, mask = left_pad([seq.prompt_ids], runner.tokenizer.pad_token_id, runner.device)  # batch of 1: no padding
    logits, cache = prefill_batch(runner, ids, mask)
    (token,) = choose_tokens(logits, [seq], [row.generator])
    if token is None:
        raise FloatingPointError(NONFINITE_MESSAGE)
    seq.prefill_s = runner._now() - t0
    return (row, cache, mask) if _emit(runner, row, token) else None


def _admit(
    runner: Runner,
    waiting: deque[Job],
    active: list[_Row],
    newcomers: list[tuple[_Row, DynamicCache, torch.Tensor]],
    max_batch: int,
    max_cache_tokens: int,
) -> None:
    """Prefill waiting jobs, in arrival order, while the batch has room; append the ones that continue to
    `newcomers` (owned by the caller, so if anything here raises, the newcomers so far are still failed properly).

    Room means fewer than max_batch rows and (B + 1) * max_i(prompt_i + max_tokens_i) <= max_cache_tokens: the
    padded cache is at most B rows times the longest row's final length, so this bounds cache memory up front. A
    job that alone exceeds the budget can never run and gets an error. The first job that does not fit stops
    admission (first come, first served: a long request is not starved by short ones behind it).
    """
    longest = max((len(r.seq.prompt_ids) + r.seq.max_tokens for r in active), default=0)
    while waiting:
        job = waiting[0]
        need = len(job.prompt_ids) + job.max_tokens
        if job.cancelled.is_set():
            waiting.popleft()
            continue
        if (refusal := over_budget_message(len(job.prompt_ids), job.max_tokens, max_cache_tokens)) is not None:
            waiting.popleft()  # the server refuses these with a 400 first; this is the backstop
            post(job, ("error", RuntimeError(refusal)))
            continue
        rows = len(active) + len(newcomers)
        if rows >= max_batch or (rows + 1) * max(longest, need) > max_cache_tokens:
            break
        waiting.popleft()
        try:
            prefilled = _prefill(runner, job)
        except Exception as e:  # this job's prompt failed; the running batch is untouched
            logger.exception(
                "prefill failed: prompt_tokens=%d max_tokens=%d active_rows=%d",
                len(job.prompt_ids), job.max_tokens, rows,
            )
            traceback.clear_frames(e.__traceback__)
            _fail_job(job, e)
            continue
        if prefilled is not None:
            newcomers.append(prefilled)
            longest = max(longest, need)


def _step(runner: Runner, batch: _Batch) -> _Batch | None:
    """One decode forward for every row, then evict finished and cancelled rows. None when no row is left."""
    rows = batch.rows
    seqs = [r.seq for r in rows]
    t0 = runner._now()
    logits, batch.mask = decode_batch(runner, [s.output_ids[-1] for s in seqs], batch.mask, batch.cache)
    tokens = choose_tokens(logits, seqs, [r.generator for r in rows])
    dt = runner._now() - t0
    keep = []
    for i, (row, token) in enumerate(zip(rows, tokens)):
        if row.job.cancelled.is_set():  # client gone: drop the row now, it must not hold a slot until max_tokens
            continue
        if token is None:  # this row's logits went nan/inf: fail it alone, the batch-mates are unaffected
            logger.error(
                "row failed: prompt_tokens=%d max_tokens=%d active_rows=%d: %s",
                len(row.seq.prompt_ids), row.seq.max_tokens, len(rows), NONFINITE_MESSAGE,
            )
            _fail_row(row, FloatingPointError(NONFINITE_MESSAGE))
            continue
        row.seq.decode_step_s.append(dt)
        row.seq.batch_sizes.append(len(rows))
        if _emit(runner, row, token):
            keep.append(i)
    if len(keep) == len(rows):
        return batch
    if not keep:
        return None
    batch.cache, batch.mask = evict(batch.cache, batch.mask, keep)
    batch.rows = [rows[i] for i in keep]
    return batch


def run_scheduler(runner: Runner, jobs: queue.Queue, max_batch: int, max_cache_tokens: int) -> None:
    """GPU thread: the continuous batching loop. A None job is the shutdown signal. No job can kill the thread.

    Each turn: take new jobs (block when idle, otherwise only what is already queued), prefill admitted newcomers
    one at a time, merge them into the batch, run one decode step for all rows, evict rows that are done. A failed
    decode forward fails every row in the batch (a forward that raises half-way leaves the cache layers at
    different lengths, so the batch cannot continue) and the loop carries on with an empty batch. However the loop
    ends (shutdown, or a bug that escapes it), every job it still holds gets an error event and the caches go.
    """
    waiting: deque[Job] = deque()
    batch: _Batch | None = None
    newcomers: list[tuple[_Row, DynamicCache, torch.Tensor]] = []
    stopping = False
    try:
        with torch.inference_mode():
            while not (stopping := _intake(jobs, waiting, block=batch is None and not waiting)):
                try:
                    _admit(runner, waiting, batch.rows if batch else [], newcomers, max_batch, max_cache_tokens)
                    newcomers = [n for n in newcomers if not n[0].job.cancelled.is_set()]  # left while prefilling
                    if newcomers:
                        parts = ([(batch.cache, batch.mask)] if batch else []) + [(c, m) for _, c, m in newcomers]
                        rows = (batch.rows if batch else []) + [r for r, _, _ in newcomers]
                        batch, newcomers, parts = _Batch(rows, *merge(parts)), [], None
                    if batch is not None:
                        batch = _step(runner, batch)
                except Exception as e:  # reported to every row of the batch; the thread keeps serving
                    failed = (batch.rows if batch else []) + [r for r, _, _ in newcomers]
                    logger.exception(
                        "batch failed: active_rows=%d prompt_tokens=%s max_tokens=%s",
                        len(failed), [len(r.seq.prompt_ids) for r in failed], [r.seq.max_tokens for r in failed],
                    )
                    traceback.clear_frames(e.__traceback__)
                    for row in failed:
                        _fail_row(row, e)
                    batch, newcomers, parts, failed = None, [], None, None
    finally:
        stop = RuntimeError(SHUTDOWN_MESSAGE if stopping else CRASH_MESSAGE)
        for row in (batch.rows if batch else []) + [r for r, _, _ in newcomers]:
            _fail_row(row, stop)
        batch = newcomers = None
        _intake(jobs, waiting, block=False)  # jobs queued behind the sentinel
        for job in waiting:
            _fail_job(job, stop)
