"""PrefixStore bookkeeping and prefix partitioning: pure Python, no torch.

The store treats an entry's layers as opaque (it only counts tokens), so these tests store a placeholder per layer
instead of tensors. What the schedulers put in an entry, and build_past, are tested in test_piston_prefix_cache.py.
"""
import logging

import pytest

from piston.prefix_cache import MIN_PREFIX_TOKENS, PrefixEntry, PrefixStore, eligible_prefix, group_by_entry


def fake_layers(n, layers=2):
    """Opaque per-layer payload for an n-token prefix: the store never looks inside it."""
    return [(("keys", n), ("values", n)) for _ in range(layers)]


def entry_of(ids, n_layers=2):
    return PrefixEntry(tuple(ids), fake_layers(len(ids), n_layers))


def test_lru_eviction_under_budget():
    s = PrefixStore(100)
    for key in ([1] * 40, [2] * 40):
        assert s.put(key, fake_layers(40))
    s.record([s.peek([1] * 40)], 0)  # touch: [2]*40 is now least recently used
    assert s.put([3] * 40, fake_layers(40))
    assert s.peek([2] * 40) is None and s.peek([1] * 40) is not None and s.peek([3] * 40) is not None
    assert (s.evicted, s.stored, s.tokens) == (1, 3, 80)


def test_prefix_over_budget_is_not_stored_counted_and_evicts_nothing(caplog):
    s = PrefixStore(50)
    assert s.put([1] * 30, fake_layers(30))
    with caplog.at_level(logging.WARNING, logger="piston"):
        assert not s.put([2] * 51, fake_layers(51)) and not s.put([3] * 60, fake_layers(60))
    assert len(s) == 1 and s.evicted == 0 and s.tokens == 30 and s.rejected_too_large == 2
    assert sum("exceeds the prefix cache budget" in r.getMessage() for r in caplog.records) == 1  # logged once


def test_same_length_different_ids_is_a_miss():
    s = PrefixStore(100)
    s.put([1, 2, 3], fake_layers(3))
    assert s.peek([1, 2, 4]) is None and s.peek([1, 2]) is None and s.peek([1, 2, 3]) is not None


def test_peek_has_no_side_effects_and_record_counts_per_request():
    s = PrefixStore(100)
    s.put([1] * 20, fake_layers(20))
    s.put([2] * 20, fake_layers(20))
    s.peek([1] * 20)
    assert (s.hits, s.misses, s.reused_tokens) == (0, 0, 0) and next(iter(s._entries)) == (1,) * 20  # no LRU touch
    s.record([s.peek([1] * 20)] * 3, 2)
    assert (s.hits, s.misses, s.reused_tokens) == (3, 2, 60) and next(iter(s._entries)) == (2,) * 20


def test_discard_and_clear_drop_entries():
    s = PrefixStore(100)
    s.put([1] * 20, fake_layers(20))
    s.put([2] * 20, fake_layers(20))
    s.discard((1,) * 20)
    s.discard((9,))  # absent: nothing happens
    assert len(s) == 1 and s.tokens == 20 and s.discarded == 1
    s.clear()
    assert len(s) == 0 and s.tokens == 0


def test_negative_budget_refused():
    with pytest.raises(ValueError):
        PrefixStore(-1)


def test_eligible_prefix_bounds():
    assert not eligible_prefix(0, 100) and not eligible_prefix(MIN_PREFIX_TOKENS - 1, 100)
    assert eligible_prefix(MIN_PREFIX_TOKENS, 100) and eligible_prefix(99, 100) and not eligible_prefix(100, 100)


def test_group_by_entry_partitions_rows_in_first_seen_order():
    a, b = entry_of([1] * 20), entry_of([2] * 20)
    assert group_by_entry([]) == []
    got = group_by_entry([None, a, b, a, None, None, b])
    assert [(e, idx) for e, idx in got] == [(None, [0, 4, 5]), (a, [1, 3]), (b, [2, 6])]
    assert group_by_entry([a, a]) == [(a, [0, 1])]
