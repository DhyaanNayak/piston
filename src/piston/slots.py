"""Slot cache and CUDA-graph replay: the GPU state of the graph scheduler (Milestone 6).

A **slot** is one row of a key/value cache that is allocated once, at start-up, for `max_batch` rows of
`slot_tokens` tokens each (the llama.cpp design: total context divided by parallel slots). A request owns a slot from
its prefill to its last token. Nothing is concatenated, padded or trimmed while it runs: joining copies the prompt's
keys and values into a free slot, leaving frees the slot. The scheduler keeps the active rows in slots 0..B-1.

A **CUDA graph** is a recording of the GPU kernels one forward pass launches. Replaying it costs the CPU one launch
instead of about a thousand, which matters because here the CPU's launch cost, not the GPU's work, set the step time
(M5 finding F). A recording is only valid for fixed tensor shapes and addresses, so there is one per bucket:

- decode: (batch bucket, window bucket). The batch bucket is the smallest size >= the active rows; the extra rows
  decode a dummy token in free slots. The window is how many cache columns attention reads, the smallest bucket that
  covers the longest active row: reading all `slot_tokens` columns for short rows would waste GPU time.
- prefill: one prompt, padded to a length bucket. Longer prompts, groups and prefix hits run without a graph (they
  are GPU-bound already, or too varied to bucket).

Graphs are recorded on first use, right after that step ran once normally (which also yields the step's real
result), or all at once by `warm`, which is what the scheduler does at start-up. A recording that fails on first
use is logged and the engine carries on without graphs; `warm` raises instead, so a server asked for graphs never
starts without them (a run labelled "graph" must not silently measure the slow path).

Token choice is part of the recording too: every forward ends with `summarize`, so a greedy step costs one small
read-back (the picked ids) instead of a float cast and an argmax over the vocabulary issued from Python.

GPU-thread only, inside torch.inference_mode. Tensors returned by `step` and `prefill` may be a recording's own
output buffers, overwritten by the next call of the same method: use them before calling it again.
"""
from __future__ import annotations

import logging
from typing import NamedTuple

import torch

from .model import FastModel

MIN_WINDOW = 256  # smallest attention window; windows double from here up to slot_tokens
PREFILL_BUCKETS = (32, 64, 128, 256)  # padded prompt lengths that get a recorded prefill
PAD_TOKEN = 0  # any valid id: padding columns and dummy rows are computed but never attended or read
logger = logging.getLogger(__name__)


class PrefixKV(NamedTuple):
    """Keys and values of a shared prompt prefix, each [layers, kv_heads, P, head_dim] (what the prefix store holds
    for the graph scheduler)."""

    keys: torch.Tensor
    values: torch.Tensor


class StepOut(NamedTuple):
    logits: torch.Tensor  # [B, vocab]
    summary: torch.Tensor  # summarize(logits)


class PrefillOut(NamedTuple):
    logits: torch.Tensor  # [n, vocab], each row's last real position
    summary: torch.Tensor  # summarize(logits)
    keys: torch.Tensor  # [layers, n, kv_heads, P + S, head_dim], for SlotEngine.load
    values: torch.Tensor


def slot_tokens_for(max_batch: int, max_cache_tokens: int, max_context: int) -> int:
    """Tokens one slot holds: the cache budget split evenly over the slots, capped at the model's context."""
    return min(max_cache_tokens // max_batch, max_context)


def over_slot_message(prompt_len: int, max_tokens: int, slot_tokens: int) -> str | None:
    """Why a request can never run (it does not fit one slot), or None if it fits."""
    if prompt_len + max_tokens <= slot_tokens:
        return None
    return (
        f"prompt ({prompt_len} tokens) + max_tokens ({max_tokens}) exceeds one cache slot of {slot_tokens} tokens "
        "(--max-cache-tokens divided by --max-batch; fewer slots give longer ones)"
    )


def summarize(logits: torch.Tensor) -> torch.Tensor:
    """[2, rows] long: row 0 the argmax token of each logits row, row 1 a flag, 1 where the row has a nan or inf.
    The flag matters: on CUDA, sampling from a non-finite distribution is a device-side assert that poisons the
    whole process, so a bad row must be caught before anything is drawn from it (M4 finding D)."""
    return torch.stack([logits.argmax(-1), (~torch.isfinite(logits).all(-1)).long()])


def _buckets(smallest: int, largest: int) -> list[int]:
    """smallest, 2x, 4x, ... below `largest`, then `largest` itself."""
    out, size = [], smallest
    while size < largest:
        out.append(size)
        size *= 2
    return out + [largest]


class SlotEngine:
    def __init__(self, model: FastModel, max_batch: int, slot_tokens: int, use_graphs: bool = True) -> None:
        if max_batch < 1 or slot_tokens < 2:
            raise ValueError(f"max_batch must be >= 1 and slot_tokens >= 2, got {max_batch} and {slot_tokens}")
        if slot_tokens > model.max_positions:
            raise ValueError(f"slot_tokens {slot_tokens} exceeds the model's rotary table ({model.max_positions})")
        self.model = model
        self.max_batch, self.slot_tokens = max_batch, slot_tokens
        self.use_graphs = use_graphs and model.device.type == "cuda"
        self.keys, self.values = model.new_cache(max_batch, slot_tokens)
        self.batch_buckets = _buckets(1, max_batch)
        self.windows = _buckets(min(MIN_WINDOW, slot_tokens), slot_tokens)
        # Step inputs, row 0 = token ids, row 1 = positions. A graph reads a fixed view of this buffer.
        self._step_in = torch.zeros((2, max_batch), dtype=torch.long, device=model.device)
        self._prefill_in = {
            size: (torch.zeros((1, size), dtype=torch.long, device=model.device),
                   torch.zeros(1, dtype=torch.long, device=model.device))
            for size in PREFILL_BUCKETS if size <= slot_tokens
        }
        self._graphs: dict[tuple, tuple[torch.cuda.CUDAGraph, object]] = {}
        self._pool = None  # one memory pool for all graphs: only one replays at a time
        self.replays = self.eager_runs = 0

    # ---- recording and replay

    def _run(self, key: tuple, fn):
        """fn() through its recorded graph if there is one, else normally, then record it for next time."""
        if (entry := self._graphs.get(key)) is not None:
            entry[0].replay()
            self.replays += 1
            return entry[1]
        out = fn()
        self.eager_runs += 1
        if self.use_graphs:
            self._record(key, fn)
        return out

    def _record(self, key: tuple, fn) -> None:
        """Record fn's kernels. Nothing executes while recording, so the cache and inputs are not touched; fn must
        have run once normally before (library workspaces must exist before a recording starts)."""
        try:
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, **({} if self._pool is None else {"pool": self._pool})):
                out = fn()
            self._pool = self._pool or graph.pool()
            self._graphs[key] = (graph, out)
        except Exception:
            self.use_graphs = False
            self._graphs.clear()
            logger.exception("recording a CUDA graph failed for %s: continuing without graphs", key)

    def warm(self) -> None:
        """Record every decode and prefill graph now, so no request pays for a recording. Only when no slot is in
        use: the dummy runs write pad-token keys and values into the slots they touch (zeroed again at the end).
        Raises if graphs were asked for and a recording failed."""
        wanted = self.use_graphs
        for size in self._prefill_in:
            self.prefill([[PAD_TOKEN] * size])
        for window in self.windows:
            for batch in self.batch_buckets:
                self.step([PAD_TOKEN] * batch, [window - 1] + [0] * (batch - 1))
        self.reset()
        if wanted and not self.use_graphs:
            raise RuntimeError("recording the CUDA graphs failed (see the log); --no-cuda-graphs runs without them")
        logger.info(
            "slot engine ready: slots=%d slot_tokens=%d graphs=%d (batch buckets %s, windows %s, prefill buckets %s)",
            self.max_batch, self.slot_tokens, len(self._graphs), self.batch_buckets, self.windows, list(self._prefill_in),
        )

    # ---- the two forward passes

    def _decode(self, inputs: torch.Tensor, window: int) -> StepOut:
        logits = self.model.decode_step(inputs[0], inputs[1], self.keys, self.values, window)
        return StepOut(logits, summarize(logits))

    def _prefill(self, ids: torch.Tensor, last: torch.Tensor, past: PrefixKV | None) -> PrefillOut:
        logits, keys, values = self.model.prefill(ids, last, past)
        return PrefillOut(logits, summarize(logits), keys, values)

    def step(self, tokens: list[int], lengths: list[int]) -> StepOut:
        """One decode step for the rows in slots 0..B-1: row i feeds tokens[i] at position lengths[i] (its number of
        cached tokens). Returns (logits [B, vocab], summarize(logits)), valid until the next step."""
        B, longest = len(tokens), max(lengths)
        if B > self.max_batch or longest >= self.slot_tokens:
            raise ValueError(f"step of {B} rows at position {longest} exceeds {self.max_batch} slots x {self.slot_tokens} tokens")
        batch = next(b for b in self.batch_buckets if b >= B)
        window = next(w for w in self.windows if w > longest)
        spare = batch - B
        inputs = self._step_in[:, :batch]
        inputs.copy_(torch.tensor([tokens + [PAD_TOKEN] * spare, lengths + [0] * spare]))
        logits, summary = self._run(("step", batch, window), lambda: self._decode(inputs, window))
        return StepOut(logits[:B], summary[:, :B])

    def prefill(
        self, prompts: list[list[int]], past: PrefixKV | None = None
    ) -> PrefillOut:
        """Prefill the prompts (their suffixes, if `past` holds a shared prefix's keys and values): returns
        (logits [n, vocab], summarize(logits), keys, values); keys and values are for `load`. Valid until the next
        prefill. Columns past a row's own length are padding junk."""
        longest = max(len(p) for p in prompts)
        if len(prompts) == 1 and past is None:
            size = next((s for s in self._prefill_in if s >= longest), None)
            if size is not None:
                ids, last = self._prefill_in[size]
                ids.copy_(torch.tensor([prompts[0] + [PAD_TOKEN] * (size - longest)]))
                last.fill_(longest - 1)
                return self._run(("prefill", size), lambda: self._prefill(ids, last, None))
        device = self.model.device
        ids = torch.tensor([p + [PAD_TOKEN] * (longest - len(p)) for p in prompts], device=device)
        last = torch.tensor([len(p) - 1 for p in prompts], device=device)
        self.eager_runs += 1
        return self._prefill(ids, last, past)

    # ---- slot bookkeeping

    def load(self, slot: int, keys: torch.Tensor, values: torch.Tensor, row: int, length: int) -> None:
        """Copy the first `length` columns of prefill row `row` into `slot`."""
        if length > self.slot_tokens:
            raise ValueError(f"{length} tokens do not fit a slot of {self.slot_tokens}")
        self.keys[:, slot, :, :length] = keys[:, row, :, :length]
        self.values[:, slot, :, :length] = values[:, row, :, :length]

    def move(self, src: int, dst: int, length: int) -> None:
        """Copy a row of `length` cached tokens from slot `src` to slot `dst` (closing the gap a finished row left)."""
        self.keys[:, dst, :, :length] = self.keys[:, src, :, :length]
        self.values[:, dst, :, :length] = self.values[:, src, :, :length]

    def clear(self, slot: int) -> None:
        """Zero a slot whose row produced non-finite numbers: a later, shorter row in this slot gives the stale
        columns weight 0, and 0 x NaN is NaN, so NaNs left behind would poison every request that reuses the slot."""
        self.keys[:, slot].zero_()
        self.values[:, slot].zero_()

    def reset(self) -> None:
        """Zero every slot (after a failed step, whose rows are all dropped, or after `warm`)."""
        self.keys.zero_()
        self.values.zero_()
