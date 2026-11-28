"""Prefix caching tests (Milestone 5): the store (pure), encode_with_prefix (tokenizer only), and the scheduler's hit path
(needs torch, CUDA, transformers and the cached model)."""
import asyncio
import copy
import logging
import random
import threading
import time

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from piston.prefix_cache import (  # noqa: E402
    MIN_PREFIX_TOKENS, PrefixEntry, PrefixStore, build_past, eligible_prefix, group_by_entry,
)
from test_piston_batch import first_diff, top2_margin  # noqa: E402
from test_piston_runner import NEAR_TIE  # noqa: E402
from test_piston_scheduler import (  # noqa: E402,F401
    ONE_MIB, TIMEOUT, Sched, _allocated, _Boom, burst, collect, runner, terminals, tokens,
)

KIB_PER_TOKEN = 12 * 1024  # Qwen2.5-0.5B fp16
SENTENCES = [
    "The harbour master logs every ship that enters the bay before sunrise.",
    "Copper kettles hang above the stove in the old kitchen on Mill Street.",
    "A quiet librarian shelves atlases beside forgotten almanacs and maps.",
    "Seven wizards argued politely about the correct way to brew tea.",
    "Winter fog drifts through the orchard and settles on the frozen pond.",
    "The clockmaker repairs a brass compass for a traveller bound for the north.",
]


def system_text(seed: int, sentences: int) -> str:
    rng = random.Random(seed)
    return "You are a careful assistant. " + " ".join(rng.choice(SENTENCES) + f" Rule {i}." for i in range(sentences))


SYS_A, SYS_B = system_text(1, 25), system_text(2, 25)
USERS = ["What is the capital of France?", "Name three primes.", "Say hello in Spanish.", "Why is the sky blue?", "Count to five."]


def chat(runner, system, user):
    """(prompt_ids, prefix_len) for an optional system turn plus one user turn."""
    msgs = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": user}]
    enc = runner.encode_with_prefix(msgs)
    return enc.ids, enc.prefix_len


def checksum(store):
    return [(float(k.double().sum()), float(v.double().sum())) for e in store._entries.values() for k, v in e.layers]


class Stores(list):
    """Every PrefixStore the scheduler builds. `seed` = [(prefix ids, maker)] pre-fills each new store, so a test can
    start from a populated store without racing the scheduler thread; maker() runs on the GPU thread."""

    seed: list


@pytest.fixture
def stores(monkeypatch):
    import piston.scheduler as scheduler

    made = Stores()
    made.seed = []

    class Capturing(PrefixStore):
        def __init__(self, *a):
            super().__init__(*a)
            made.append(self)
            for ids, maker in made.seed:
                self.put(ids, maker())

    monkeypatch.setattr(scheduler, "PrefixStore", Capturing)
    return made


def real_layers(runner, ids):
    """What a full prefill of `ids` would store."""
    def make():
        cache = runner.model(torch.tensor([ids], device=runner.device), use_cache=True).cache
        return [(layer.keys.clone(), layer.values.clone()) for layer in cache.layers]

    return make


async def wait_for(predicate, what, deadline=TIMEOUT):
    end = time.monotonic() + deadline
    while not predicate():
        assert time.monotonic() < end, f"timed out waiting for {what}"
        await asyncio.sleep(0.01)


@pytest.fixture
def forwards(monkeypatch):
    """(rows, suffix columns, had a past cache) of every scheduler prefill forward."""
    import piston.scheduler as scheduler

    real, seen = scheduler.prefill_batch, []

    def spying(runner, ids, mask, past=None):
        seen.append((ids.shape[0], ids.shape[1], past is not None))
        return real(runner, ids, mask, past)

    monkeypatch.setattr(scheduler, "prefill_batch", spying)
    return seen


async def one(sched, enc, n=32):
    ids, prefix_len = enc
    job = sched.submit(ids, n, None, prefix_len)
    return job, await collect(job)


def fake_layers(n, layers=2):
    return [(torch.zeros(1, 2, n, 4), torch.zeros(1, 2, n, 4)) for _ in range(layers)]


def entry_of(ids, n_layers=2):
    return PrefixEntry(tuple(ids), fake_layers(len(ids), n_layers))


# --- store, partitioning (pure) ---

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


@pytest.mark.parametrize("n", [1, 3])
def test_build_past_never_aliases_the_store(n):
    entry = entry_of([1] * 20)
    cache = build_past(transformers.Qwen2Config(num_hidden_layers=2), entry, n)
    for layer, (k, v) in zip(cache.layers, entry.layers):
        assert layer.keys.shape[0] == n and layer.keys.data_ptr() != k.data_ptr() and layer.values.data_ptr() != v.data_ptr()
        layer.keys.zero_()
        layer.keys.add_(1)
    assert all(float(k.sum()) == 0 for k, _ in entry.layers)


# --- encode_with_prefix (tokenizer only) ---

@pytest.fixture(scope="module")
def cpu_runner():
    from piston.runner import DEFAULT_MODEL, Runner

    r = Runner.__new__(Runner)  # skip the model load
    r.tokenizer = transformers.AutoTokenizer.from_pretrained(DEFAULT_MODEL)
    r.tokenizer_lock = threading.Lock()
    return r


def test_encode_with_prefix_cpu(cpu_runner):
    sysm, usr = {"role": "system", "content": "Be brief."}, {"role": "user", "content": "hi"}
    enc = cpu_runner.encode_with_prefix([sysm, usr])
    assert enc.ids == cpu_runner.encode([sysm, usr]) and enc.prefix_len > 0
    assert enc.ids[: enc.prefix_len] == cpu_runner._render([sysm], add_generation_prompt=False)
    assert cpu_runner.encode_with_prefix([sysm, usr]) == enc  # the template is deterministic
    assert cpu_runner.encode_with_prefix([usr]).prefix_len == 0
    assert cpu_runner.encode_with_prefix([sysm]).prefix_len == 0  # nothing after the system turn: not a strict prefix
    assert cpu_runner.encode_with_prefix([usr, sysm, usr]).prefix_len == 0  # system turn not first


def test_encode_with_prefix_zero_when_not_a_strict_prefix(cpu_runner, monkeypatch):
    msgs = [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "hi"}]
    real = cpu_runner._render
    monkeypatch.setattr(
        cpu_runner, "_render",
        lambda m, add_generation_prompt: real(m, add_generation_prompt) + ([] if add_generation_prompt else [0]),
    )
    assert cpu_runner.encode_with_prefix(msgs).prefix_len == 0


# --- scheduler: failure paths first ---

def test_raising_hit_entry_is_discarded_and_every_job_completes_on_retry(runner, stores):
    """F3: a stored entry that makes the hit forward raise must not be re-hit by the retry-alone path."""
    encs = [chat(runner, SYS_A, u) for u in USERS[:3]]
    prefix = encs[0][0][: encs[0][1]]

    def corrupt():  # wrong head_dim: the first attention layer raises
        return [(torch.zeros(1, 2, len(prefix), 3, device=runner.device, dtype=torch.float16),) * 2 for _ in range(24)]

    stores.seed = [(tuple(prefix), corrupt)]

    async def run():
        results = await burst(runner, [(e[0], 12, None, e[1]) for e in encs])
        return results

    results = asyncio.run(run())
    st = stores[-1]
    assert [terminals(ev) for _, ev in results] == [["done"]] * 3
    assert st.discarded == 1 and st.stored == 2  # the corrupt seed, then the good entry the first retried row stored
    assert st.hits + st.misses == 3  # counted once per request, not per attempt


def test_nan_logits_row_does_not_store_its_prefix(runner, stores, monkeypatch):
    """F2: the finite-logits check runs before anything is stored."""
    import piston.scheduler as scheduler

    real = scheduler.prefill_batch

    def nan(runner, ids, mask, past=None):
        logits, cache = real(runner, ids, mask, past)
        return logits.fill_(float("nan")), cache

    monkeypatch.setattr(scheduler, "prefill_batch", nan)
    enc = chat(runner, SYS_A, USERS[0])

    async def run():
        async with Sched(runner) as sched:
            return await one(sched, enc, 8)

    _, ev = asyncio.run(run())
    assert terminals(ev) == ["error"] and stores[-1].stored == 0


def test_second_subgroup_failure_frees_the_first_subgroups_cache(runner, stores, monkeypatch):
    """F13: hit subgroup ok, full-prefill subgroup raises: no cache stays pinned, the hit row still completes."""
    import piston.scheduler as scheduler

    hit, miss = chat(runner, SYS_A, USERS[0]), chat(runner, None, USERS[1])
    stores.seed = [(tuple(hit[0][: hit[1]]), real_layers(runner, hit[0][: hit[1]]))]
    real = scheduler.prefill_batch

    def failing(runner, ids, mask, past=None):
        if past is None:
            raise _Boom("full prefill failed")
        return real(runner, ids, mask, past)

    monkeypatch.setattr(scheduler, "prefill_batch", failing)
    before = _allocated()

    async def run():
        return await burst(runner, [(hit[0], 8, None, hit[1]), (miss[0], 8, None, 0)])

    (hit_ev, miss_ev) = asyncio.run(run())
    assert terminals(hit_ev[1]) == ["done"] and terminals(miss_ev[1]) == ["error"]
    assert stores[-1].discarded == 0  # the hit entry was fine
    assert _allocated() - before < ONE_MIB


def test_store_insert_failure_is_not_fatal(runner, stores, monkeypatch):
    enc = chat(runner, SYS_A, USERS[0])

    def boom(self, ids, layers):
        raise _Boom("insert failed")

    async def run(budget):
        async with Sched(runner, prefix_cache_tokens=budget) as sched:
            return await one(sched, enc)

    _, ref = asyncio.run(run(0))
    monkeypatch.setattr(PrefixStore, "put", boom)
    _, ev = asyncio.run(run(16384))
    assert terminals(ev) == ["done"] and tokens(ev) == tokens(ref)
    assert stores[-1].insert_failures == 1 and len(stores[-1]) == 0


def test_cancel_during_hit_prefill_drops_that_row_only(runner, stores, monkeypatch):
    import piston.scheduler as scheduler

    encs = [chat(runner, SYS_A, u) for u in USERS[:3]]
    stores.seed = [(tuple(encs[0][0][: encs[0][1]]), real_layers(runner, encs[0][0][: encs[0][1]]))]
    real, victim = scheduler.prefill_batch, {}

    def cancelling(runner, ids, mask, past=None):
        out = real(runner, ids, mask, past)
        if past is not None:
            victim["job"].cancelled.set()
        return out

    monkeypatch.setattr(scheduler, "prefill_batch", cancelling)

    async def run():
        sched = Sched(runner)
        jobs = [sched.submit(e[0], 16, None, e[1]) for e in encs]
        victim["job"] = jobs[1]
        async with sched:
            return [await collect(j) for j in (jobs[0], jobs[2])], await collect(jobs[1], cancel_after=1)

    (a, c), v = asyncio.run(run())
    assert terminals(a) == terminals(c) == ["done"] and terminals(v) == []


def test_shutdown_clears_store_and_memory_returns(runner, stores):
    before = _allocated()

    async def run():
        async with Sched(runner) as sched:
            for system in (SYS_A, SYS_B):
                await one(sched, chat(runner, system, USERS[0]), 4)
            st = stores[-1]
            expected = st.tokens * KIB_PER_TOKEN  # finished rows are evicted a moment after their "done" event
            await wait_for(lambda: abs(_allocated() - before - expected) < ONE_MIB, "baseline + store size")
            return st.tokens

    stored_tokens = asyncio.run(run())
    assert len(stores[-1]) == 0 and stores[-1].tokens == 0 and stored_tokens > 500
    assert _allocated() - before < ONE_MIB


def test_soak_with_prefixes_completes_and_memory_returns(runner, stores):
    rng = random.Random(7)
    systems = [SYS_A, SYS_B, system_text(3, 10), None]
    plan = [(chat(runner, rng.choice(systems), rng.choice(USERS)), rng.randint(1, 24), rng.uniform(0, 3)) for _ in range(60)]
    before = _allocated()

    async def go(sched, enc, n, delay):
        await asyncio.sleep(delay)
        job = sched.submit(enc[0], n, None, enc[1])
        return await collect(job, cancel_after=2 if n > 5 and delay > 2.5 else None)

    async def run():
        async with Sched(runner) as sched:
            return await asyncio.gather(*(go(sched, *p) for p in plan))

    results = asyncio.run(run())
    assert all(terminals(ev) in (["done"], []) for ev in results)
    assert stores[-1].hits > 10
    assert _allocated() - before < ONE_MIB


# --- scheduler: normal path ---

def test_admission_counts_only_the_suffix_of_hit_rows(runner, stores, forwards):
    """F1: six rows sharing a stored ~1000-token prefix are one prefill group, not one per turn."""
    big = system_text(4, 60)
    users = USERS + ["Give me a haiku."]
    encs = [chat(runner, big, u) for u in users]
    assert encs[0][1] > 1000
    prefix = encs[0][0][: encs[0][1]]
    stores.seed = [(tuple(prefix), real_layers(runner, prefix))]

    results = asyncio.run(burst(runner, [(e[0], 8, None, e[1]) for e in encs]))
    assert all(terminals(ev) == ["done"] for _, ev in results)
    assert len(forwards) == 1 and forwards[0][0] == len(encs) and forwards[0][2], forwards
    assert stores[-1].hits == len(encs)


def test_budget_zero_never_touches_the_store(runner, stores, monkeypatch):
    calls = []
    for name in ("peek", "record", "put", "store_prefix", "discard"):
        monkeypatch.setattr(PrefixStore, name, lambda self, *a, _n=name: calls.append(_n))

    async def run():
        async with Sched(runner, prefix_cache_tokens=0) as sched:
            return [await one(sched, chat(runner, SYS_A, u), 8) for u in USERS[:2]]

    results = asyncio.run(run())
    assert calls == [] and all(terminals(ev) == ["done"] for _, ev in results)


def test_prefix_longer_than_budget_is_not_stored(runner, stores):
    enc = chat(runner, SYS_A, USERS[0])

    async def run():
        async with Sched(runner, prefix_cache_tokens=enc[1] - 1) as sched:
            return await one(sched, enc, 8)

    _, ev = asyncio.run(run())
    assert terminals(ev) == ["done"] and stores[-1].stored == 0 and stores[-1].hits == 0


def test_hit_matches_hf_generate_from_a_copied_prefix_cache(runner, stores, forwards):
    """Strict: batch 1, same maths as HF: prefill the prefix into a DynamicCache, then generate the rest on a copy."""
    from transformers.cache_utils import DynamicCache

    encs = [chat(runner, SYS_A, u) for u in USERS[:3]]
    assert encs[0][1] >= 300
    prefix = encs[0][0][: encs[0][1]]
    refs = []
    for ids, n in encs:
        assert ids[:n] == prefix
        with torch.inference_mode():
            past = runner.model(torch.tensor([prefix], device=runner.device), use_cache=True).cache
            out = runner.model.generate(
                torch.tensor([ids], device=runner.device), attention_mask=torch.ones(1, len(ids), device=runner.device, dtype=torch.long),
                past_key_values=copy.deepcopy(past), do_sample=False, repetition_penalty=1.0, max_new_tokens=32,
            )
        gen = out[0, len(ids):].tolist()
        stop = next((i for i, t in enumerate(gen) if t in runner.eos_ids), len(gen))
        refs.append(gen[:stop])

    async def run():
        async with Sched(runner) as sched:
            await one(sched, chat(runner, SYS_A, USERS[4]))  # miss: fills the store
            return [await one(sched, e) for e in encs]

    results = asyncio.run(run())
    assert forwards[0][2] is False and all(f[2] for f in forwards[1:]) and len(forwards) == 4
    for (_, ev), ref in zip(results, refs):
        assert tokens(ev) == ref


def test_mixed_burst_with_hits_within_near_ties_of_cache_off(runner, stores, forwards):
    rows = [(SYS_A, u) for u in USERS[:3]] + [(SYS_B, u) for u in USERS[:2]] + [(None, u) for u in USERS[:2]] + [(system_text(5, 8), USERS[0])]
    warm = [chat(runner, s, USERS[4]) for s in (SYS_A, SYS_B)]
    enc = [chat(runner, s, u) for s, u in rows]

    async def run(budget):
        async with Sched(runner, prefix_cache_tokens=budget) as sched:
            for w in warm:
                await one(sched, w, 4)
            jobs = [sched.submit(e[0], 48, None, e[1]) for e in enc]  # one burst: hits, misses and no-system rows
            return [(j, await collect(j)) for j in jobs]

    on, off = asyncio.run(run(16384)), asyncio.run(run(0))
    assert any(f[2] for f in forwards) and stores[0].hits >= 5
    assert all(terminals(ev) == ["done"] for _, ev in on)
    for (job, ev), (_, ref) in zip(on, off):
        d = first_diff(tokens(ev), tokens(ref))
        if d is not None:
            assert top2_margin(runner, job.prompt_ids + tokens(ev)[:d]) <= NEAR_TIE, (d, tokens(ev), tokens(ref))


def test_borrowers_do_not_mutate_the_store(runner, stores, forwards):
    enc = [chat(runner, SYS_A, u) for u in USERS[:3]]

    async def run():
        async with Sched(runner) as sched:
            await one(sched, enc[0], 8)
            before = checksum(stores[-1])
            for e in stores[-1]._entries.values():  # cloned: own storage, not a view of the batch cache
                for k, v in e.layers:
                    assert k.untyped_storage().nbytes() == k.nbytes and v.untyped_storage().nbytes() == v.nbytes
            first = [await one(sched, e, 24) for e in enc]  # hits, decode extends the borrowers' caches
            mid = checksum(stores[-1])
            second = [await one(sched, e, 24) for e in enc]
            return before, mid, checksum(stores[-1]), first, second

    before, mid, after, first, second = asyncio.run(run())
    assert before == mid == after
    assert [tokens(ev) for _, ev in first] == [tokens(ev) for _, ev in second]
    assert sum(f[2] for f in forwards) == 6


def test_prefill_logs_reused_and_prefilled_tokens_on_the_piston_logger(runner, stores, caplog):
    enc = [chat(runner, SYS_A, u) for u in USERS[:2]]

    async def run():
        async with Sched(runner) as sched:
            for e in enc:
                await one(sched, e, 4)

    with caplog.at_level(logging.INFO, logger="piston"):
        asyncio.run(run())
    lines = [r.getMessage() for r in caplog.records if r.name.startswith("piston.") and "prefill forward" in r.getMessage()]
    assert "reused_tokens=0" in lines[0] and f"reused_tokens={enc[0][1]}" in lines[1]
    assert any("prefix cache: hits=1 misses=1 stored=1" in r.getMessage() for r in caplog.records)


# --- server flag ---

def test_prefix_cache_flag_validation(monkeypatch):
    import sys

    from piston.server import create_app, main
    from test_piston_server import FakeRunner

    with pytest.raises(ValueError, match=">= 0"):
        create_app(FakeRunner(), prefix_cache_tokens=-1)
    create_app(FakeRunner(), prefix_cache_tokens=0)  # 0 = disabled, allowed
    for argv in (["--prefix-cache-tokens", "-1"], ["--scheduler", "serial", "--prefix-cache-tokens", "5"]):
        monkeypatch.setattr(sys, "argv", ["piston", *argv])
        with pytest.raises(SystemExit):
            main()  # argparse refuses before any model is loaded
