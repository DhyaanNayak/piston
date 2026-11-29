"""Continuous batching: requests join and leave the running batch between decode steps (Milestone 4 Stage B).

Static batching (piston.batch) waits for a whole batch to finish, so a 5-token reply holds its slot while a
500-token neighbour runs, and a new request waits for the next batch. Here membership changes every step: a new
request is prefilled, its cache is spliced into the running batch, and a finished or cancelled row is cut out at
once. Newcomers that arrive together are prefilled together, left-padded, in one forward (capped per turn by
max_prefill_tokens), so a burst stalls the running rows for one forward, not one per newcomer. Every step is still one forward for all active rows.

The work is cache surgery. Each layer's keys and values are [batch, kv_heads, seq, head_dim], and rows started at
different times have different lengths. Merge left-pads the shorter side with zeros (attention mask 0 there) and
concatenates on the batch dimension, so every row's newest token stays in the last column. Evict keeps the
surviving rows with index_select and trims leading columns that are padding for every survivor; without the trim
the padded length only ever grows. Positions come from the mask (piston.batch.position_ids), so padding never
shifts a row's rotary positions. Surgery runs only when membership changes, never on a plain step.

A request whose prompt starts with a cached system-turn prefix (piston.prefix_cache) copies that prefix's keys and
values and prefills only its suffix; the result is an ordinary (cache, mask), so merge and evict need no special case.

Everything here runs on the one GPU thread. The HTTP side only sees Job.out events (piston.jobs.post), and every
job gets exactly one terminal event ("done" or "error"), unless its client already left.
"""
from __future__ import annotations

import logging
import queue
import time
import traceback
from collections import deque
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F

from .batch import NONFINITE_MESSAGE, choose_tokens, decode_batch, left_pad, prefill_batch
from .jobs import Job, post
from .prefix_cache import PrefixEntry, PrefixStore, build_past, eligible_prefix, group_by_entry
from .sequence import Sequence

if TYPE_CHECKING:
    from transformers.cache_utils import DynamicCache

    from .runner import Runner

DEFAULT_MAX_BATCH = 32
# Qwen2.5-0.5B fp16 stores 12 KiB of KV cache per token (24 layers x K and V x 2 kv heads x 64 dims x 2 bytes), so
# this default is ~768 MiB for that model; other models need their own figure.
DEFAULT_MAX_CACHE_TOKENS = 65536
# Per-turn cap on the padded prompt tokens (newcomers x longest prompt) of one prefill forward. Prefill is launch-bound
# at these sizes (a 1-row prefill costs ~35 ms regardless of length), so a bigger group is nearly free per row; the
# cap only bounds how long running rows can stall behind one group and the activation memory of that forward.
DEFAULT_MAX_PREFILL_TOKENS = 2048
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
    last_emit_t: float | None = None  # time.perf_counter() at its previous token, for Sequence.token_gap_s


# A prefilled group of newcomers: rows[i] is row i of the multi-row cache and mask.
_Group = tuple[list[_Row], "DynamicCache", torch.Tensor]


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
        "batch_size_mean=%s token_gap_ms_max=%s",
        len(seq.prompt_ids), len(seq.output_ids), seq.prefill_s * 1e3,
        "n/a" if mean_step is None else f"{mean_step * 1e3:.2f}",
        "n/a" if mean_batch is None else f"{mean_batch:.1f}",
        None if not seq.token_gap_s else f"{max(seq.token_gap_s) * 1e3:.2f}",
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
        now = time.perf_counter()  # tokens are already on the host: no GPU sync needed for a wall-clock gap
        if row.last_emit_t is not None:
            seq.token_gap_s.append(now - row.last_emit_t)
        row.last_emit_t = now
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


def _prefill_subgroup(
    runner: Runner, rows: list[_Row], entry: PrefixEntry | None
) -> tuple[torch.Tensor, DynamicCache, torch.Tensor]:
    """One prefill forward: with `entry`, every row starts from the stored prefix and prefills only its suffix
    (cache columns [prefix | left-padded suffix]); without, the full prompts. Returns (logits, cache, mask)."""
    pad_id, device = runner.tokenizer.pad_token_id, runner.device
    if entry is None:
        ids, mask = left_pad([r.seq.prompt_ids for r in rows], pad_id, device)
        logits, cache = prefill_batch(runner, ids, mask)
    else:
        ids, suffix_mask = left_pad([r.seq.prompt_ids[len(entry.ids) :] for r in rows], pad_id, device)
        mask = torch.cat([suffix_mask.new_ones(len(rows), len(entry.ids)), suffix_mask], dim=-1)
        logits, cache = prefill_batch(runner, ids, mask, build_past(runner.model.config, entry, len(rows)))
    return logits, cache, mask


def _prefill_group(runner: Runner, rows: list[_Row], store: PrefixStore) -> _Group | None:
    """Prefill the rows' prompts and emit each first token. Returns the rows that continue with their cache and mask
    (finished and non-finite rows cut out), or None if none continue.

    Rows whose system-turn prefix is in `store` are prefilled together from a copy of it (suffix only); the rest in
    one full forward; the subgroups' caches are merged, so the result is one ordinary (cache, mask). A row whose
    logits are not finite fails alone, and its prefix is not stored. Everything that can raise from a forward
    happens before the first token is posted, so a caller may retry the rows one by one after an exception. If a
    hit forward raises, its entry is discarded first, so the retry prefills in full instead of hitting it again.
    """
    t0 = runner._now()
    wanted = [store.enabled and eligible_prefix(r.job.prefix_len, len(r.seq.prompt_ids)) for r in rows]
    entries = [store.peek(r.seq.prompt_ids[: r.job.prefix_len]) if w else None for r, w in zip(rows, wanted)]
    plan = group_by_entry(entries)
    order = [i for _, members in plan for i in members]
    rows, wanted, entries = [rows[i] for i in order], [wanted[i] for i in order], [entries[i] for i in order]
    results, start = [], 0
    for entry, members in plan:
        try:
            results.append(_prefill_subgroup(runner, rows[start : start + len(members)], entry))
            start += len(members)
        except Exception:
            results.clear()  # a later subgroup failing must not leave the earlier ones' caches pinned
            if entry is not None:
                store.discard(entry.ids)
            raise
    if store.enabled:
        store.record([e for e in entries if e is not None], sum(w and e is None for w, e in zip(wanted, entries)))
    for (entry, members), (_, _, mask) in zip(plan, results):
        reused = 0 if entry is None else len(entry.ids)
        logger.info(
            "prefill forward: rows=%d prefilled_tokens=%d reused_tokens=%d prefix_hits=%d prefix_misses=%d",
            len(members), int(mask.sum()) - reused * len(members), reused * len(members), store.hits, store.misses,
        )
    if len(results) == 1:
        logits, cache, mask = results[0]
    else:
        logits = torch.cat([lg for lg, _, _ in results])
        cache, mask = merge([(c, m) for _, c, m in results])
    results = None
    seqs = [r.seq for r in rows]
    tokens = choose_tokens(logits, seqs, [r.generator for r in rows])
    for i, (row, token) in enumerate(zip(rows, tokens)):  # only rows with finite logits, so a NaN prefix is never stored
        if wanted[i] and entries[i] is None and token is not None:
            store.store_prefix(row.seq.prompt_ids, row.job.prefix_len, cache, i, mask.shape[1] - len(row.seq.prompt_ids))
    dt = runner._now() - t0  # the whole group waited for the forward(s)
    keep = []
    for i, (row, token) in enumerate(zip(rows, tokens)):
        if token is None:
            logger.error(
                "row failed: prompt_tokens=%d max_tokens=%d group_rows=%d: %s",
                len(row.seq.prompt_ids), row.seq.max_tokens, len(rows), NONFINITE_MESSAGE,
            )
            _fail_row(row, FloatingPointError(NONFINITE_MESSAGE))
            continue
        row.seq.prefill_s = dt
        if _emit(runner, row, token):
            keep.append(i)
    if not keep:
        return None
    if len(keep) < len(rows):
        try:
            cache, mask = evict(cache, mask, keep)
        except Exception as e:  # the first tokens are already out, so a retry would repeat them: fail the survivors
            logits = tokens = None  # this frame is still running, so clear_frames below cannot free them
            cache = mask = None
            logger.exception("evicting finished rows from a prefill group failed")
            traceback.clear_frames(e.__traceback__)
            for i in keep:
                _fail_row(rows[i], e)
            return None
    return [rows[i] for i in keep], cache, mask


def _prefill_into(runner: Runner, rows: list[_Row], newcomers: list[_Group], store: PrefixStore) -> None:
    """_prefill_group, appending the result to `newcomers`. It exists so the caller's frame never holds the cache in a
    local: a logged exception's traceback keeps that frame (and its locals) alive for as long as the log record."""
    if (group := _prefill_group(runner, rows, store)) is not None:
        newcomers.append(group)


def _prefill_length(job: Job, store: PrefixStore) -> int:
    """Tokens the job's prefill forward will process: its suffix if its prefix is stored right now (a peek, no
    counters), else the whole prompt. Admission sizes the group with this, so hit rows are not charged for the
    prefix they skip."""
    n = len(job.prompt_ids)
    if store.enabled and eligible_prefix(job.prefix_len, n) and store.peek(job.prompt_ids[: job.prefix_len]) is not None:
        return n - job.prefix_len
    return n


def _admit(
    runner: Runner,
    waiting: deque[Job],
    active: list[_Row],
    newcomers: list[_Group],
    max_batch: int,
    max_cache_tokens: int,
    max_prefill_tokens: int,
    store: PrefixStore,
) -> None:
    """Select waiting jobs, in arrival order, while the batch has room, prefill them as one group and append the
    group to `newcomers` (owned by the caller, so if anything here raises, the newcomers so far are still failed).

    Room means fewer than max_batch rows and (B + 1) * max_i(prompt_i + max_tokens_i) <= max_cache_tokens, counting
    every job selected this turn: the padded cache is at most B rows times the longest row's final length, so this
    bounds cache memory up front. A job that alone exceeds the budget can never run and gets an error. The first job
    that does not fit stops admission (first come, first served: a long request is not starved by short ones behind
    it). The group's padded prefill size (jobs x longest prefill length: the suffix only for a job whose prefix is in
    the store, see _prefill_length) is also capped at max_prefill_tokens; the first job
    is always taken, so a long prompt cannot starve. Jobs left over are admitted on the next turn.

    If the group forward raises, each job is retried alone: only the prompt(s) that really fail get an error, and
    the running batch is untouched.
    """
    longest = max((len(r.seq.prompt_ids) + r.seq.max_tokens for r in active), default=0)
    rows_now = len(active) + sum(len(g[0]) for g in newcomers)
    selected: list[Job] = []
    longest_prompt = 0
    try:
        while waiting:
            job = waiting[0]
            need = len(job.prompt_ids) + job.max_tokens
            if job.cancelled.is_set():
                waiting.popleft()
                continue
            if (refusal := over_budget_message(len(job.prompt_ids), job.max_tokens, max_cache_tokens)) is not None:
                # the server refuses these with a 400 first; this is the backstop. Post before the pop: if posting
                # raises, the job is not lost
                post(job, ("error", RuntimeError(refusal)))
                waiting.popleft()
                continue
            rows = rows_now + len(selected)
            if rows >= max_batch or (rows + 1) * max(longest, need) > max_cache_tokens:
                break
            prompt_len = max(longest_prompt, _prefill_length(job, store))
            if selected and (len(selected) + 1) * prompt_len > max_prefill_tokens:
                break
            waiting.popleft()
            selected.append(job)
            longest = max(longest, need)
            longest_prompt = prompt_len
    except Exception:  # selected jobs are no longer in `waiting` and not yet rows: put them back, not lose them
        waiting.extendleft(reversed(selected))
        raise
    if not selected:
        return
    group = []
    for job in selected:
        try:
            seq = Sequence(job.prompt_ids, job.max_tokens, job.sampling, cancelled=job.cancelled)
            row = _Row(job, seq, seq.sampling.make_generator(runner.device))
            post(job, ("start", len(seq.prompt_ids)))
        except Exception as e:  # the job already left `waiting` and is not a row yet: it must still get its terminal event
            logger.exception("building a row failed: prompt_tokens=%d", len(job.prompt_ids))
            traceback.clear_frames(e.__traceback__)
            _fail_job(job, e)
            continue
        group.append(row)
    states = [r.generator.get_state() if r.generator is not None else None for r in group]
    try:
        _prefill_into(runner, group, newcomers, store)
    except Exception as group_error:
        logger.exception(
            "group prefill failed, retrying alone: prompt_tokens=%s active_rows=%d",
            [len(r.seq.prompt_ids) for r in group], len(active),
        )
        traceback.clear_frames(group_error.__traceback__)
        for row, state in zip(group, states):
            if row.ended:
                continue
            if row.seq.output_ids:  # its first token is already out, so a retry would repeat it: fail it
                _fail_row(row, group_error)
                continue
            if state is not None:
                row.generator.set_state(state)  # undo any draw the failed attempt made
            try:
                _prefill_into(runner, [row], newcomers, store)
            except Exception as row_error:  # this job's prompt failed; the running batch is untouched
                logger.exception(
                    "prefill failed: prompt_tokens=%d max_tokens=%d active_rows=%d",
                    len(row.seq.prompt_ids), row.seq.max_tokens, len(active),
                )
                traceback.clear_frames(row_error.__traceback__)
                _fail_job(row.job, row_error)
                row.ended = True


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


def run_scheduler(
    runner: Runner,
    jobs: queue.Queue,
    max_batch: int,
    max_cache_tokens: int,
    max_prefill_tokens: int,
    prefix_cache_tokens: int,
) -> None:
    """GPU thread: the continuous batching loop. A None job is the shutdown signal. No job can kill the thread.

    Each turn: take new jobs (block when idle, otherwise only what is already queued), prefill the admitted newcomers
    as one group, merge it into the batch, run one decode step for all rows, evict rows that are done. A failed
    decode forward fails every row in the batch (a forward that raises half-way leaves the cache layers at
    different lengths, so the batch cannot continue) and the loop carries on with an empty batch. However the loop
    ends (shutdown, or a bug that escapes it), every job it still holds gets an error event and the caches go.
    """
    waiting: deque[Job] = deque()
    store = PrefixStore(prefix_cache_tokens)
    batch: _Batch | None = None
    newcomers: list[_Group] = []
    stopping = False
    try:
        with torch.inference_mode():
            while not (stopping := _intake(jobs, waiting, block=batch is None and not waiting)):
                try:
                    _admit(
                        runner, waiting, batch.rows if batch else [], newcomers, max_batch, max_cache_tokens,
                        max_prefill_tokens, store,
                    )
                    # A newcomer that left while prefilling stays in its group: _step drops cancelled rows.
                    if newcomers:
                        parts = ([(batch.cache, batch.mask)] if batch else []) + [(c, m) for _, c, m in newcomers]
                        rows = (batch.rows if batch else []) + [r for g, _, _ in newcomers for r in g]
                        batch, parts = _Batch(rows, *merge(parts)), None
                        newcomers.clear()  # in place: a logged traceback may keep _admit's frame, and its `newcomers`, alive
                    if batch is not None:
                        batch = _step(runner, batch)
                except Exception as e:  # reported to every row of the batch; the thread keeps serving
                    failed = (batch.rows if batch else []) + [r for g, _, _ in newcomers for r in g]
                    logger.exception(
                        "batch failed: active_rows=%d prompt_tokens=%s max_tokens=%s",
                        len(failed), [len(r.seq.prompt_ids) for r in failed], [r.seq.max_tokens for r in failed],
                    )
                    traceback.clear_frames(e.__traceback__)
                    for row in failed:
                        _fail_row(row, e)
                    batch, parts, failed = None, None, None
                    newcomers.clear()
    finally:
        stop = RuntimeError(SHUTDOWN_MESSAGE if stopping else CRASH_MESSAGE)
        for row in (batch.rows if batch else []) + [r for g, _, _ in newcomers for r in g]:
            _fail_row(row, stop)
        batch = None
        newcomers.clear()
        if store.enabled:
            logger.info(store.summary())
        store.clear()
        _intake(jobs, waiting, block=False)  # jobs queued behind the sentinel
        for job in waiting:
            _fail_job(job, stop)
