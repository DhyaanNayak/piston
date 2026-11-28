"""Continuous batching over fixed slots, with the forward passes replayed as CUDA graphs (Milestone 6).

Same contract as piston.scheduler (requests join and leave between decode steps, one decode forward per step for all
active rows, exactly one terminal event per job), but the forward is piston.model's hand-written one and the cache
is piston.slots' preallocated slots. That removes the two things that kept the M4/M5 step at 24 ms: about a thousand
kernel launches per step issued from Python, and a cache that changes shape every token.

What changes for requests:
- The cache is `max_batch` slots of `max_cache_tokens // max_batch` tokens each, so one request's prompt plus
  max_tokens must fit ONE slot (M5 let a lone request use the whole budget). `--max-batch` trades slots for length.
- There is no cache surgery. A newcomer's keys and values are copied into the next free slot; when a row leaves, the
  last active row is copied into its slot, so the active rows always occupy slots 0..B-1.

Prefix caching (piston.prefix_cache.PrefixStore) works as in M5: a request whose prompt starts with a stored
system-turn prefix prefills only its suffix. Entries hold (keys, values) of shape [layers, kv_heads, P, head_dim].

Everything here runs on the one GPU thread, inside torch.inference_mode.
"""
from __future__ import annotations

import logging
import queue
import threading
import time
import traceback
from collections import deque
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import torch

from .batch import NONFINITE_MESSAGE
from .jobs import Job, post
from .model import FastModel
from .prefix_cache import PrefixEntry, PrefixStore, eligible_prefix, group_by_entry
from .scheduler import (
    CRASH_MESSAGE, SHUTDOWN_MESSAGE, _emit, _fail_job, _fail_row, _intake, _prefill_length, _Row,
)
from .sampling import sample
from .sequence import Sequence
from .slots import PrefixKV, SlotEngine, over_slot_message, slot_tokens_for

if TYPE_CHECKING:
    from .runner import Runner

START_FAILED_MESSAGE = "the engine failed to start; see the server log"
logger = logging.getLogger(__name__)


@dataclass
class _Live:
    """The running batch: rows[i] owns slot i and has lengths[i] tokens cached (its next token's position)."""

    rows: list[_Row] = field(default_factory=list)
    lengths: list[int] = field(default_factory=list)


def _choose(logits: torch.Tensor, summary: torch.Tensor, rows: list[_Row]) -> list[int | None]:
    """Next token per row; None for a row whose logits are not finite. `summary` (piston.slots.summarize) was
    computed with the forward, so greedy rows cost one host transfer here. A sampled row draws from its own logits
    with its own generator, so a seed reproduces whoever its batch-mates are."""
    picked, bad = summary.tolist()
    tokens: list[int | None] = []
    for i, row in enumerate(rows):
        if bad[i]:
            tokens.append(None)
        elif row.seq.sampling.greedy:
            tokens.append(picked[i])
        else:
            tokens.append(sample(logits[i], row.seq.sampling, row.generator))
    return tokens


def _store_prefix(store: PrefixStore, row: _Row, keys: torch.Tensor, values: torch.Tensor, index: int) -> None:
    """Clone the row's system-turn prefix out of prefill output row `index` into the store. Not fatal: the request
    does not depend on the store, so the first failure is logged and later ones counted."""
    ids = row.seq.prompt_ids[: row.job.prefix_len]
    if store.peek(ids) is not None:
        return
    try:
        store.put(ids, PrefixKV(keys[:, index, :, : len(ids)].clone(), values[:, index, :, : len(ids)].clone()))
    except Exception as e:
        store.insert_failures += 1
        if store.insert_failures == 1:
            logger.exception("prefix cache insert failed (further failures are counted, not logged)")
        traceback.clear_frames(e.__traceback__)


def _prefill_group(runner: Runner, engine: SlotEngine, rows: list[_Row], live: _Live, store: PrefixStore) -> None:
    """Prefill the rows' prompts, emit each first token, and give every row that continues a slot in `live`.

    Rows whose system-turn prefix is in `store` are prefilled together from it (suffix only); the rest in one full
    forward. Each forward's rows are emitted and loaded before the next forward runs (the engine reuses its prefill
    output), so a forward that raises after an earlier one emitted cannot be retried for those rows: the caller
    retries only rows without a token. If a hit forward raises, its entry is discarded first, so the retry prefills
    in full. A row whose logits are not finite fails alone and its prefix is not stored. If emitting or loading
    raises, every row of that forward that has not ended fails and `live` is left as it was before the forward.
    """
    wanted = [store.enabled and eligible_prefix(r.job.prefix_len, len(r.seq.prompt_ids)) for r in rows]
    entries = [store.peek(r.seq.prompt_ids[: r.job.prefix_len]) if w else None for r, w in zip(rows, wanted)]
    for entry, members in group_by_entry(entries):
        t0 = runner._now()
        part = [rows[i] for i in members]
        reused = 0 if entry is None else len(entry.ids)
        try:
            logits, summary, keys, values = engine.prefill(
                [r.seq.prompt_ids[reused:] for r in part], None if entry is None else entry.layers
            )
            tokens = _choose(logits, summary, part)
        except Exception:
            if entry is not None:
                store.discard(entry.ids)
            raise
        if store.enabled:
            store.record([entry] * len(part) if entry is not None else [], sum(wanted[i] for i in members) if entry is None else 0)
        logger.info(
            "prefill forward: rows=%d prefilled_tokens=%d reused_tokens=%d prefix_hits=%d prefix_misses=%d",
            len(part), sum(len(r.seq.prompt_ids) - reused for r in part), reused * len(part), store.hits, store.misses,
        )
        for index, (i, row, token) in enumerate(zip(members, part, tokens)):  # finite rows only: never store a NaN prefix
            if wanted[i] and entry is None and token is not None:
                _store_prefix(store, row, keys, values, index)
        dt = runner._now() - t0  # every row of this forward waited for it
        before = len(live.rows)
        try:
            for index, (row, token) in enumerate(zip(part, tokens)):
                if token is None:
                    logger.error(
                        "row failed: prompt_tokens=%d max_tokens=%d group_rows=%d: %s",
                        len(row.seq.prompt_ids), row.seq.max_tokens, len(part), NONFINITE_MESSAGE,
                    )
                    _fail_row(row, FloatingPointError(NONFINITE_MESSAGE))
                    continue
                row.seq.prefill_s = dt
                if _emit(runner, row, token):
                    engine.load(len(live.rows), keys, values, index, len(row.seq.prompt_ids))
                    live.rows.append(row)
                    live.lengths.append(len(row.seq.prompt_ids))
        except Exception as e:  # first tokens are already out, so a retry would repeat them: fail this forward's rows
            logits = summary = keys = values = None  # this frame is still running, so clear_frames below cannot free them
            del live.rows[before:], live.lengths[before:]
            logger.exception("emitting or loading a prefilled group failed: rows=%d", len(part))
            traceback.clear_frames(e.__traceback__)
            for row in part:
                _fail_row(row, e)


def _admit(
    runner: Runner,
    engine: SlotEngine,
    waiting: deque[Job],
    live: _Live,
    pending: list[_Row],
    max_prefill_tokens: int,
    store: PrefixStore,
) -> None:
    """Select waiting jobs, in arrival order, while a slot is free, and prefill them as one group into `live`.

    A job that does not fit one slot can never run and gets an error (the server refuses these with a 400 first).
    The group's padded prefill size (jobs x longest prefill length: the suffix only for a job whose prefix is in the
    store) is capped at max_prefill_tokens; the first job is always taken, so a long prompt cannot starve. Jobs left
    over are admitted on the next turn. `pending` (owned by the caller) holds the group's rows while this runs, so
    if anything here escapes, the caller can still fail them. If the group forward raises, each row that has no
    token yet is retried alone: only the prompt(s) that really fail get an error, and the running batch is untouched.
    """
    selected: list[Job] = []
    longest_prompt = 0
    try:
        while waiting and len(live.rows) + len(selected) < engine.max_batch:
            job = waiting[0]
            if job.cancelled.is_set():
                waiting.popleft()
                continue
            if (refusal := over_slot_message(len(job.prompt_ids), job.max_tokens, engine.slot_tokens)) is not None:
                post(job, ("error", RuntimeError(refusal)))  # before the pop: if posting raises, the job is not lost
                waiting.popleft()
                continue
            prompt_len = max(longest_prompt, _prefill_length(job, store))
            if selected and (len(selected) + 1) * prompt_len > max_prefill_tokens:
                break
            waiting.popleft()
            selected.append(job)
            longest_prompt = prompt_len
    except Exception:  # selected jobs are no longer in `waiting` and not yet rows: put them back, not lose them
        waiting.extendleft(reversed(selected))
        raise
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
        pending.append(row)
    if not pending:
        return
    states = [r.generator.get_state() if r.generator is not None else None for r in pending]
    try:
        _prefill_group(runner, engine, pending, live, store)
    except Exception as group_error:
        logger.exception(
            "group prefill failed, retrying alone: prompt_tokens=%s active_rows=%d",
            [len(r.seq.prompt_ids) for r in pending], len(live.rows),
        )
        traceback.clear_frames(group_error.__traceback__)
        for row, state in zip(pending, states):
            if row.ended or row.seq.output_ids:  # failed already, or prefilled by an earlier forward of the group
                continue
            if state is not None:
                row.generator.set_state(state)  # undo any draw the failed attempt made
            try:
                _prefill_group(runner, engine, [row], live, store)
            except Exception as row_error:  # this job's prompt failed; the running batch is untouched
                logger.exception(
                    "prefill failed: prompt_tokens=%d max_tokens=%d active_rows=%d",
                    len(row.seq.prompt_ids), row.seq.max_tokens, len(live.rows),
                )
                traceback.clear_frames(row_error.__traceback__)
                _fail_job(row.job, row_error)
                row.ended = True
    pending.clear()


def _step(runner: Runner, engine: SlotEngine, live: _Live) -> None:
    """One decode forward for every row, then free the slots of finished, failed and cancelled rows."""
    rows, lengths = live.rows, live.lengths
    t0 = time.perf_counter()  # no GPU sync needed: the previous turn ended by reading its tokens back
    logits, summary = engine.step([r.seq.output_ids[-1] for r in rows], lengths)
    tokens = _choose(logits, summary, rows)  # reads the tokens back, which waits for the GPU
    dt = time.perf_counter() - t0
    leaving = []
    for i, (row, token) in enumerate(zip(rows, tokens)):
        lengths[i] += 1  # the token just fed is cached now
        if token is None:  # this row's logits went nan/inf: fail it alone, the batch-mates are unaffected
            logger.error(
                "row failed: prompt_tokens=%d max_tokens=%d active_rows=%d: %s",
                len(row.seq.prompt_ids), row.seq.max_tokens, len(rows), NONFINITE_MESSAGE,
            )
            engine.clear(i)  # checked before the cancel test: a client that left must not leave NaNs in the slot
            _fail_row(row, FloatingPointError(NONFINITE_MESSAGE))
            leaving.append(i)
            continue
        if row.job.cancelled.is_set():  # client gone: free the slot now, it must not be held until max_tokens
            leaving.append(i)
            continue
        row.seq.decode_step_s.append(dt)
        row.seq.batch_sizes.append(len(rows))
        if not _emit(runner, row, token):
            leaving.append(i)
    for i in reversed(leaving):  # highest first: the row moved into a gap is then never one that is leaving itself
        last = len(rows) - 1
        if i != last:
            engine.move(last, i, lengths[last])
            rows[i], lengths[i] = rows[last], lengths[last]
        rows.pop()
        lengths.pop()


def run_graph_scheduler(
    runner: Runner,
    jobs: queue.Queue,
    max_batch: int,
    max_cache_tokens: int,
    max_prefill_tokens: int,
    prefix_cache_tokens: int,
    use_graphs: bool = True,
    ready: threading.Event | None = None,
) -> None:
    """GPU thread: the slot-based continuous batching loop. A None job is the shutdown signal.

    Start-up allocates the slots and records the CUDA graphs; if that fails, every job gets an error until shutdown
    (the thread must keep answering, or requests would hang). `ready` is set once start-up has ended either way, so
    the server can hold requests back until then. Each turn: take new jobs (block when idle), prefill
    the admitted newcomers into free slots, run one decode step for all rows, free the slots of rows that are done.
    A failed turn fails every row in the batch and every newcomer, zeroes the slots (a forward that raised half-way
    may have written anything) and the loop carries on empty. However the loop ends, every job it still holds gets
    an error event.
    """
    waiting: deque[Job] = deque()
    live = _Live()
    pending: list[_Row] = []
    stopping = False
    store = PrefixStore(prefix_cache_tokens)
    try:
        with torch.inference_mode():
            try:
                slot_tokens = slot_tokens_for(max_batch, max_cache_tokens, runner.max_context)
                engine = SlotEngine(FastModel(runner.model, slot_tokens), max_batch, slot_tokens, use_graphs)
                engine.warm()
            except Exception as e:
                logger.exception("the slot engine failed to start; every request will get an error")
                traceback.clear_frames(e.__traceback__)
                stopping = True  # the jobs below get a clear message, not "internal error"
                if ready is not None:
                    ready.set()
                while (job := jobs.get()) is not None:
                    _fail_job(job, RuntimeError(START_FAILED_MESSAGE))
                return
            if ready is not None:
                ready.set()
            while not (stopping := _intake(jobs, waiting, block=not live.rows and not waiting)):
                try:
                    _admit(runner, engine, waiting, live, pending, max_prefill_tokens, store)
                    if live.rows:  # a newcomer that left while prefilling is dropped by _step
                        _step(runner, engine, live)
                except Exception as e:  # reported to every row; the thread keeps serving
                    failed = live.rows + [r for r in pending if not any(r is x for x in live.rows)]
                    logger.exception(
                        "batch failed: active_rows=%d prompt_tokens=%s max_tokens=%s",
                        len(failed), [len(r.seq.prompt_ids) for r in failed], [r.seq.max_tokens for r in failed],
                    )
                    traceback.clear_frames(e.__traceback__)
                    for row in failed:
                        _fail_row(row, e)
                    live, failed = _Live(), None
                    pending.clear()
                    engine.reset()
    finally:
        if ready is not None:
            ready.set()  # whatever happened, nobody may wait on start-up for ever
        stop = RuntimeError(SHUTDOWN_MESSAGE if stopping else CRASH_MESSAGE)
        for row in live.rows + pending:
            _fail_row(row, stop)
        live = _Live()
        pending.clear()
        if store.enabled:
            logger.info(store.summary())
        store.clear()
        _intake(jobs, waiting, block=False)  # jobs queued behind the sentinel
        for job in waiting:
            _fail_job(job, stop)
