"""Prefix caching: reuse the KV cache of a shared system-turn prefix across requests (Milestone 5).

A request whose prompt starts with a prefix seen before copies that prefix's keys and values instead of recomputing
them, and prefills only its suffix. Keys are stored AFTER rotary embedding, at positions 0..P-1, which is exactly
where the prefix sits in every prompt that starts with it, so a stored prefix is valid for any suffix.

GPU-thread only (the scheduler's thread, inside torch.inference_mode): no locks. The store never hands out its own
tensors: entries are cloned in, and borrowers build their own cache from them (the scheduler's merge/evict and the
decode steps mutate caches in place, which would corrupt a shared prefix).

Known limit: a request with no system message gets Qwen's default system turn from the chat template, but its
prefix_len is 0, so that default turn is not cached.
"""
from __future__ import annotations

import logging
import traceback
from collections import OrderedDict
from dataclasses import dataclass

from typing import TYPE_CHECKING

if TYPE_CHECKING:  # torch-free at import: the server reads the default budget without loading torch
    import torch
    from transformers.cache_utils import DynamicCache

# 12 KiB per token for Qwen2.5-0.5B fp16 (see scheduler.DEFAULT_MAX_CACHE_TOKENS): ~192 MiB. Outside the
# scheduler's --max-cache-tokens budget.
DEFAULT_PREFIX_CACHE_TOKENS = 16384
# Below this a prefix saves less than the clone and bookkeeping cost (a 1-row prefill is launch-bound, not length-bound).
MIN_PREFIX_TOKENS = 16
logger = logging.getLogger(__name__)

# What an entry holds is its owner's business; the store only counts tokens. piston.scheduler (M5) stores, per
# layer, (keys, values), each [1, kv_heads, P, head_dim], and `build_past` / `store_prefix` below assume that.
# piston.graph_scheduler (M6) stores one piston.slots.PrefixKV. A store is only ever used by one scheduler.
Layers = "list[tuple[torch.Tensor, torch.Tensor]] | PrefixKV"


@dataclass
class PrefixEntry:
    ids: tuple[int, ...]
    layers: Layers


def eligible_prefix(prefix_len: int, prompt_len: int) -> bool:
    """Whether a prefix is worth looking up or storing: long enough, and strictly shorter than its prompt."""
    return MIN_PREFIX_TOKENS <= prefix_len < prompt_len


def group_by_entry(entries: list[PrefixEntry | None]) -> list[tuple[PrefixEntry | None, list[int]]]:
    """Partition row indices by the stored prefix they start from (None = full prefill), groups in first-seen
    order. Rows sharing an entry are prefilled together."""
    groups: dict[tuple[int, ...] | None, tuple[PrefixEntry | None, list[int]]] = {}
    for i, entry in enumerate(entries):
        groups.setdefault(None if entry is None else entry.ids, (entry, []))[1].append(i)
    return list(groups.values())


def build_past(config, entry: PrefixEntry, n: int) -> DynamicCache:
    """A fresh n-row cache holding the stored prefix. Every tensor is a new allocation (repeat copies, even for
    n == 1), so nothing the model or merge/evict later does to the batch cache can touch the store."""
    from transformers.cache_utils import DynamicCache

    cache = DynamicCache(config=config)
    for i, (keys, values) in enumerate(entry.layers):
        cache.update(keys.repeat(n, 1, 1, 1), values.repeat(n, 1, 1, 1), i)
    return cache


class PrefixStore:
    """LRU map from prefix token ids to cloned per-layer keys/values, bounded by a total token budget.

    Keyed by the ids tuple itself, so a lookup is exact: a different prefix is a miss, never a wrong cache. Budget 0
    disables the store (the scheduler never calls it then). `peek` has no side effects; counters move only through
    `record`, which the scheduler calls once per request after its prefill forward succeeded.
    """

    def __init__(self, budget_tokens: int) -> None:
        if budget_tokens < 0:
            raise ValueError(f"budget_tokens must be >= 0, got {budget_tokens}")
        self.budget_tokens = budget_tokens
        self._entries: OrderedDict[tuple[int, ...], PrefixEntry] = OrderedDict()
        self.tokens = 0
        self.hits = self.misses = self.stored = self.evicted = self.reused_tokens = 0
        self.discarded = self.rejected_too_large = self.insert_failures = 0

    @property
    def enabled(self) -> bool:
        return self.budget_tokens > 0

    def __len__(self) -> int:
        return len(self._entries)

    def peek(self, ids: list[int]) -> PrefixEntry | None:
        """The entry for exactly these ids, no counters, no LRU touch. Its tensors belong to the store: copy them."""
        return self._entries.get(tuple(ids))

    def record(self, hit_entries: list[PrefixEntry], misses: int) -> None:
        """Count one lookup outcome per request (hit_entries has one item per hit row) and refresh LRU order."""
        for entry in hit_entries:
            self._entries.move_to_end(entry.ids)
            self.hits += 1
            self.reused_tokens += len(entry.ids)
        self.misses += misses

    def put(self, ids: list[int], layers: Layers) -> bool:
        """Store `layers` (the caller already cloned them out of batch memory) under `ids`, evicting least recently
        used entries to fit. False if the prefix alone exceeds the budget (nothing is evicted for it)."""
        key = tuple(ids)
        if len(key) > self.budget_tokens:
            self.rejected_too_large += 1
            if self.rejected_too_large == 1:
                logger.warning(
                    "prefix of %d tokens exceeds the prefix cache budget of %d and is not stored "
                    "(further rejections are counted, not logged)", len(key), self.budget_tokens,
                )
            return False
        if (old := self._entries.pop(key, None)) is not None:
            self.tokens -= len(old.ids)
        while self._entries and self.tokens + len(key) > self.budget_tokens:
            _, victim = self._entries.popitem(last=False)
            self.tokens -= len(victim.ids)
            self.evicted += 1
        self._entries[key] = PrefixEntry(key, layers)
        self.tokens += len(key)
        self.stored += 1
        return True

    def discard(self, ids: tuple[int, ...]) -> None:
        """Drop an entry whose use failed, so a retry cannot hit it again."""
        if (entry := self._entries.pop(tuple(ids), None)) is not None:
            self.tokens -= len(entry.ids)
            self.discarded += 1

    def clear(self) -> None:
        self._entries.clear()
        self.tokens = 0

    def store_prefix(self, ids: list[int], prefix_len: int, cache: DynamicCache, row: int, start: int) -> None:
        """Clone `ids[:prefix_len]`'s keys/values out of row `row` of a batch cache, where the row's real tokens
        begin at column `start`, and store them. Not fatal on failure: the request does not depend on the store, so
        the first failure is logged and later ones counted."""
        if self.peek(ids[:prefix_len]) is not None:
            return
        try:
            layers = [
                (l.keys[row : row + 1, :, start : start + prefix_len].clone(),
                 l.values[row : row + 1, :, start : start + prefix_len].clone())
                for l in cache.layers
            ]
            self.put(ids[:prefix_len], layers)
        except Exception as e:
            self.insert_failures += 1
            if self.insert_failures == 1:
                logger.exception("prefix cache insert failed (further failures are counted, not logged)")
            traceback.clear_frames(e.__traceback__)

    def summary(self) -> str:
        return (
            f"prefix cache: hits={self.hits} misses={self.misses} stored={self.stored} evicted={self.evicted} "
            f"reused_tokens={self.reused_tokens} discarded={self.discarded} "
            f"rejected_too_large={self.rejected_too_large} insert_failures={self.insert_failures} "
            f"entries={len(self)} tokens={self.tokens}/{self.budget_tokens}"
        )
