"""Graph scheduler tests (Milestone 6): run_graph_scheduler on its own thread with real Jobs, plus _admit/_step driven
synchronously where a deterministic schedule matters.

Need torch, CUDA, transformers and the cached model. Failure paths come first. Every test that watches terminal
events drains the job's queue after the scheduler thread has exited and asserts nothing else arrived (a second
terminal event, or an event after one, would show up there).

Engine-level correctness (golden policy, buckets, the NaN-slot hazard) lives in test_piston_slots.py; the forward in
test_piston_model.py.
"""
import asyncio
import gc
import logging
import queue
import random
import sys
import threading
import types
from collections import deque

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

from dyno.load import load_prompts  # noqa: E402
from piston.jobs import Job, post  # noqa: E402
from piston.prefix_cache import DEFAULT_PREFIX_CACHE_TOKENS, PrefixStore  # noqa: E402
from piston.sampling import SamplingParams  # noqa: E402
from test_piston_batch import first_diff, top2_margin  # noqa: E402
from test_piston_prefix_cache import chat, system_text, wait_for  # noqa: E402
from test_piston_runner import NEAR_TIE  # noqa: E402
from test_piston_scheduler import (  # noqa: E402,F401
    JOIN_TIMEOUT, ONE_MIB, STORY, TIMEOUT, Sched, _allocated, _Boom, _Crash, collect, golden_divergences, report,
    request, runner32, terminals, tokens,
)

pytestmark = pytest.mark.gpu

SLOT = 256  # tokens per slot of the default test scheduler: dyno prompts (<= 55) + 128 tokens fit
LONG_USERS = [  # answers that run to max_tokens (the short-answer USERS end on EOS after ~7 tokens)
    "Write a long story about a dragon.", "Write a long story about a lighthouse keeper.",
    "Describe the history of Rome in great detail.", "Write a long poem about the sea.",
]
SYS_1, SYS_2 = system_text(1, 10), system_text(2, 10)  # ~150-token system turns: prefix-eligible, small enough for a slot


class GSched(Sched):
    """run_graph_scheduler on a thread, fed from the running event loop. Small by default: max_batch 4 x SLOT tokens
    (a start-up builds and warms its own engine, ~1 s at this size; the 32 x 2048 default takes ~6 s)."""

    def __init__(
        self, runner, max_batch=4, slot_tokens=SLOT, max_prefill_tokens=2048,
        prefix_cache_tokens=DEFAULT_PREFIX_CACHE_TOKENS, use_graphs=True,
    ):
        from piston.graph_scheduler import run_graph_scheduler

        self.loop = asyncio.get_running_loop()
        self.jobs: queue.Queue = queue.Queue()
        self.thread = threading.Thread(
            target=run_graph_scheduler,
            args=(runner, self.jobs, max_batch, max_batch * slot_tokens, max_prefill_tokens, prefix_cache_tokens, use_graphs),
            name="gpu-worker", daemon=True,
        )


@pytest.fixture(scope="module")
def runner():
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")
    from piston.runner import Runner

    r = Runner()

    async def warm_up(graphs):  # library workspaces (cuBLAS, graph capture) are allocated once per handle, for good
        async with GSched(r, use_graphs=graphs) as sched:
            await request(sched, r.encode(STORY), 2)

    ids = r.encode(STORY)
    for graphs in (True, False, True, False):  # alternate, as the tests do, with HF work on this thread in between
        asyncio.run(warm_up(graphs))
        top2_margin(r, ids)
        hf_greedy(r, ids, 3)
    return r


def _settled():
    """Allocated CUDA memory once nothing but live objects holds tensors. A logged exception's record keeps its
    traceback, so its frames (run_graph_scheduler's, with the engine in a local) outlive the thread for as long as
    pytest keeps the record; a real handler formats and drops it. Strip the tracebacks from the records pytest holds
    (the messages stay) and collect, so the check sees the scheduler's own releases, not pytest's log capture."""
    for handler in logging.getLogger().handlers:
        for record in getattr(handler, "records", ()):
            record.exc_info = None
    gc.collect()
    return _allocated()


def enc(runner, i):
    return runner.encode(load_prompts(None)[i]["messages"])


def leftover(job):
    return [job.out.get_nowait() for _ in range(job.out.qsize())]


async def burst(runner, plan, **sched_kw):
    """Queue every (prompt_ids, max_tokens[, sampling[, prefix_len]]) before the thread starts, so its first turn sees
    the whole burst. Returns [(job, all events)], events drained after the thread exited."""
    sched = GSched(runner, **sched_kw)
    jobs = [sched.submit(*p) for p in plan]
    async with sched:
        firsts = [await collect(j) for j in jobs]
    await asyncio.sleep(0)  # thread joined: run any posts still scheduled on this loop
    return [(j, ev + leftover(j)) for j, ev in zip(jobs, firsts)]


def hf_greedy(runner, prompt, n):
    from piston.sequence import Sequence

    return list(runner.generate(Sequence(list(prompt), n)))


def assert_near(runner, prompt, ours, ref, what=""):
    """ours == ref, or they first differ at a top-2 logit gap of the HF model <= NEAR_TIE."""
    d = first_diff(ours, ref)
    if d is not None:
        margin = top2_margin(runner, list(prompt) + ours[:d])
        assert margin <= NEAR_TIE, f"{what}: differ at {d}, margin {margin:.4f}"


def assert_near_hf(runner, job, events):
    assert_near(runner, job.prompt_ids, tokens(events), hf_greedy(runner, job.prompt_ids, job.max_tokens), f"prompt {len(job.prompt_ids)}")


class Spy:
    """Wraps SlotEngine's methods on the class, so the scheduler thread's engine is observed. Records only after
    warm() returned (the start-up's dummy runs are not requests)."""

    def __init__(self):
        self.ready = threading.Event()
        self.steps, self.prefills, self.loads, self.moves, self.clears = [], [], [], [], []
        self.hold = None  # (n, Event): block the thread in step() once n steps were recorded
        self.blocked = threading.Event()

    def hold_at_next_step(self):
        self.blocked.clear()
        self.hold = (0, threading.Event())
        return self.hold[1]

    def release(self):
        event, self.hold = self.hold[1], None
        event.set()

    def sizes(self):
        return [s[0] for s in self.steps]


@pytest.fixture
def spy(monkeypatch):
    from piston.slots import SlotEngine

    rec = Spy()
    real = {n: getattr(SlotEngine, n) for n in ("warm", "step", "prefill", "load", "move", "clear")}

    def warm(self):
        rec.ready.clear()  # start-up dummy runs are not requests, in this thread or a later one
        real["warm"](self)
        rec.ready.set()

    def step(self, toks, lengths):
        if rec.hold is not None and len(rec.steps) >= rec.hold[0]:
            rec.blocked.set()
            rec.hold[1].wait(TIMEOUT)
        if rec.ready.is_set():  # (a test driving an engine warmed before the spy existed calls ready.set() itself)
            rec.steps.append((len(toks), tuple(lengths)))
        return real["step"](self, toks, lengths)

    def prefill(self, prompts, past=None):
        if rec.ready.is_set():
            rec.prefills.append((len(prompts), tuple(len(p) for p in prompts), past is not None))
        return real["prefill"](self, prompts, past)

    def load(self, slot, keys, values, row, length):
        rec.loads.append((slot, length))
        return real["load"](self, slot, keys, values, row, length)

    def move(self, src, dst, length):
        rec.moves.append((src, dst, length))
        return real["move"](self, src, dst, length)

    def clear(self, slot):
        rec.clears.append(slot)
        return real["clear"](self, slot)

    for name, fn in dict(warm=warm, step=step, prefill=prefill, load=load, move=move, clear=clear).items():
        monkeypatch.setattr(SlotEngine, name, fn)
    return rec


@pytest.fixture
def stores(monkeypatch):
    """Every PrefixStore run_graph_scheduler builds."""
    import piston.graph_scheduler as gs

    made = []

    class Capturing(PrefixStore):
        def __init__(self, *a):
            super().__init__(*a)
            self.put_ids = []
            made.append(self)

        def put(self, ids, layers):
            self.put_ids.append(tuple(ids))
            return super().put(ids, layers)

    monkeypatch.setattr(gs, "PrefixStore", Capturing)
    return made


# =====================================================================================================================
# 1. a decode forward raises mid-batch
# =====================================================================================================================

@pytest.mark.parametrize("graphs", [True, False])
def test_decode_forward_error_fails_every_row_once_and_the_slots_are_reset(runner, spy, monkeypatch, graphs):
    """The forward raises half-way, leaving NaN in the whole cache (it "may have written anything"). Every row gets
    exactly one error, the thread survives, and the next request, which lands in a slot of that cache, is correct:
    only engine.reset() makes it so."""
    from piston.slots import SlotEngine

    real, seen = SlotEngine.step, {"n": 0}

    def failing(self, toks, lengths):
        if spy.ready.is_set() and len(toks) == 3:
            seen["n"] += 1
            if seen["n"] == 3:  # two decode steps of the 3-row batch succeeded
                self.keys.fill_(float("nan"))
                self.values.fill_(float("nan"))
                raise _Boom("forward failed")
        return real(self, toks, lengths)

    monkeypatch.setattr(SlotEngine, "step", failing)
    prompts, follow = [enc(runner, i) for i in range(3)], load_prompts(None)[3]
    before = _settled()

    async def run():
        sched = GSched(runner, use_graphs=graphs)
        jobs = [sched.submit(p, 40) for p in prompts]
        async with sched:
            failed = [await collect(j) for j in jobs]
            after = await request(sched, runner.encode(follow["messages"]), 24)
        await asyncio.sleep(0)
        return jobs, failed, after

    jobs, failed, (after_job, after) = asyncio.run(run())
    assert seen["n"] == 3
    for job, events in zip(jobs, failed):
        events = events + leftover(job)
        assert terminals(events) == ["error"] and events[-1][0] == "error"
        err = events[-1][1]
        assert str(err) == "forward failed" and err.__traceback__ is None  # fresh exception: no frames pinning tensors
        assert len(tokens(events)) == 3  # first token + two steps, then nothing
    assert terminals(after) == ["done"] and len(tokens(after)) == 24
    assert not [d for d in golden_divergences(runner, [(follow["id"], after_job, after)]) if d[2] > NEAR_TIE]
    assert _settled() - before < ONE_MIB


# =====================================================================================================================
# 2. non-finite logits for one row during decode
# =====================================================================================================================

@pytest.mark.parametrize("graphs", [True, False])
def test_nonfinite_decode_row_fails_alone_and_a_later_request_in_its_slot_is_correct(runner, spy, monkeypatch, graphs):
    """The NaN-poisoned-slot hazard (SlotEngine.clear): the third row's slot fills with NaN. Only that row fails; the
    two batch-mates finish correctly; a LATER request is admitted into that very slot (a shorter row beside stale
    NaN columns) and must still be right, which holds only because the failed slot was cleared."""
    from piston.batch import NONFINITE_MESSAGE
    from piston.slots import SlotEngine

    real, state = SlotEngine.step, {"n": 0, "at": None}

    def poisoning(self, toks, lengths):
        if spy.ready.is_set() and len(toks) == 3 and state["at"] is None:
            state["n"] += 1
            if state["n"] == 3:
                self.values[:, 2] = float("nan")  # the row in slot 2: real columns and every stale column
                state["at"] = len(spy.steps)
        return real(self, toks, lengths)

    monkeypatch.setattr(SlotEngine, "step", poisoning)
    ps = load_prompts(None)
    ids = [runner.encode(p["messages"]) for p in ps[:5]]
    before = _settled()

    async def run():
        sched = GSched(runner, use_graphs=graphs)
        jobs = [sched.submit(ids[0], 100), sched.submit(ids[1], 100), sched.submit(ids[2], 100)]
        async with sched:
            mates = [asyncio.ensure_future(collect(j)) for j in jobs[:2]]
            victim = await collect(jobs[2])
            later_job, later = await request(sched, ids[3], 24)  # arrives while rows 0 and 1 run: takes slot 2
            mates = await asyncio.gather(*mates)
        await asyncio.sleep(0)
        return jobs, victim, mates, later_job, later

    jobs, victim, mates, later_job, later = asyncio.run(run())
    victim += leftover(jobs[2])
    assert terminals(victim) == ["error"] and str(victim[-1][1]) == NONFINITE_MESSAGE and len(tokens(victim)) == 3
    assert spy.clears == [2]  # the failed slot, and only it, was zeroed
    for job, events in zip(jobs[:2], mates):
        assert terminals(events + leftover(job)) == ["done"]
    assert terminals(later) == ["done"] and spy.loads[-1][0] == 2  # it did land in the poisoned slot
    assert any(s[0] == 3 for s in spy.steps[state["at"] + 1 :])  # and ran beside both mates
    results = [(ps[0]["id"], jobs[0], mates[0]), (ps[1]["id"], jobs[1], mates[1]), (ps[3]["id"], later_job, later)]
    diverged = golden_divergences(runner, results)
    report(f"nan decode row (graphs={graphs})", diverged, len(results))
    assert not [d for d in diverged if d[2] > NEAR_TIE], diverged
    assert _settled() - before < ONE_MIB


def test_nonfinite_row_whose_client_left_in_the_same_step_still_has_its_slot_cleared(runner, spy, monkeypatch):
    """Review finding (M6 production M1): the cancel check used to run before the non-finite check, so a row that
    went NaN in the very step its client disconnected left NaNs in its slot, and every later, shorter request in
    that slot failed. Slot 1 (the last row, so nothing is moved over it) goes NaN and is cancelled in one step; the
    next request lands in slot 1 and must be right."""
    from piston.slots import SlotEngine

    real, state = SlotEngine.step, {"n": 0, "done": False}
    ps = load_prompts(None)
    ids = [runner.encode(p["messages"]) for p in ps[:3]]
    holder = {}

    def poisoning(self, toks, lengths):
        if spy.ready.is_set() and len(toks) == 2 and not state["done"]:
            state["n"] += 1
            if state["n"] == 3:
                self.values[:, 1] = float("nan")
                holder["victim"].cancelled.set()  # the client leaves before this step's tokens are handled
                state["done"] = True
        return real(self, toks, lengths)

    monkeypatch.setattr(SlotEngine, "step", poisoning)

    async def run():
        sched = GSched(runner)
        mate, holder["victim"] = sched.submit(ids[0], 60), sched.submit(ids[1], 60)
        async with sched:
            mate_task = asyncio.ensure_future(collect(mate))
            while not state["done"]:
                await asyncio.sleep(0.005)
            later_job, later = await request(sched, ids[2], 24)  # arrives while the mate runs: takes slot 1
            mate_events = await mate_task
        await asyncio.sleep(0)
        return mate, mate_events, later_job, later

    mate, mate_events, later_job, later = asyncio.run(run())
    assert spy.clears == [1]
    assert not [e for e in leftover(holder["victim"]) if e[0] in ("done", "error")]  # its client left: no terminal owed
    assert terminals(mate_events + leftover(mate)) == ["done"]
    assert terminals(later) == ["done"] and spy.loads[-1][0] == 1  # it did land in the poisoned slot
    diverged = golden_divergences(runner, [(ps[0]["id"], mate, mate_events), (ps[2]["id"], later_job, later)])
    assert not [d for d in diverged if d[2] > NEAR_TIE], diverged


def test_server_waits_for_the_engine_and_answers_503_once_the_gpu_thread_is_dead(monkeypatch):
    """Start-up blocks until the scheduler signals ready (requests must not queue behind graph recording), and a
    request to a server whose GPU thread has died gets a 503 instead of hanging for ever."""
    import threading
    import time

    import piston.graph_scheduler as gs
    from fastapi.testclient import TestClient
    from piston.server import create_app
    from test_piston_server import BODY, FakeRunner

    started = threading.Event()
    marks = {}

    def dying(*args):
        started.set()
        time.sleep(0.3)  # "recording graphs"
        marks["ready_at"] = time.perf_counter()
        args[-1].set()
        args[1].get()  # take one item (the test's poke), then die without answering anyone

    monkeypatch.setattr(gs, "run_graph_scheduler", dying)
    app = create_app(FakeRunner(), "graph", max_batch=2, max_cache_tokens=2048, cuda_graphs=False)
    with TestClient(app) as client:
        assert started.is_set() and time.perf_counter() >= marks["ready_at"]  # the app came up only after ready
        assert client.get("/v1/models").status_code == 200
        worker = next(t for t in threading.enumerate() if t.name == "gpu-worker")
        app_jobs_poke = worker._args[1]
        app_jobs_poke.put(object())
        worker.join(5)
        assert not worker.is_alive()
        assert client.get("/v1/models").status_code == 503
        r = client.post("/v1/chat/completions", json={**BODY, "max_tokens": 4})
        assert r.status_code == 503 and "GPU worker has stopped" in r.json()["error"]["message"]


# =====================================================================================================================
# 3. non-finite logits at prefill for one row of a group
# =====================================================================================================================

def test_nonfinite_prefill_row_fails_alone_and_its_prefix_is_not_stored(runner, spy, stores, monkeypatch):
    from piston.batch import NONFINITE_MESSAGE
    from piston.slots import SlotEngine, summarize

    encs = [chat(runner, SYS_1, LONG_USERS[0]), chat(runner, SYS_2, LONG_USERS[1]), chat(runner, SYS_1, LONG_USERS[2])]
    bad = encs[1][0]
    real = SlotEngine.prefill

    def poisoning(self, prompts, past=None):
        out = real(self, prompts, past)
        k = next((i for i, p in enumerate(prompts) if p == bad), None)
        if k is None:
            return out
        logits = out[0].clone()
        logits[k] = float("nan")
        return logits, summarize(logits), out[2], out[3]

    monkeypatch.setattr(SlotEngine, "prefill", poisoning)
    results = asyncio.run(burst(runner, [(ids, 20, None, prefix_len) for ids, prefix_len in encs], slot_tokens=512))
    assert spy.prefills[0][0] == 3  # one group forward
    (ja, a), (_, b), (jc, c) = results
    assert terminals(b) == ["error"] and str(b[-1][1]) == NONFINITE_MESSAGE and not tokens(b)
    assert terminals(a) == terminals(c) == ["done"] and len(tokens(a)) == len(tokens(c)) == 20
    store = stores[-1]
    # (the store is emptied when the thread exits, so look at what was put in it)
    assert store.put_ids == [tuple(encs[0][0][: encs[0][1]])]  # the finite row's prefix only: a NaN row's is never cached
    for job, events in ((ja, a), (jc, c)):
        assert_near_hf(runner, job, events)


# =====================================================================================================================
# 4. group prefill forward raises; prefix-hit forward raises
# =====================================================================================================================

def test_group_prefill_error_retries_rows_alone_and_only_the_bad_prompt_fails(runner, spy, monkeypatch):
    from piston.slots import SlotEngine

    bad = runner.encode([{"role": "user", "content": "poison " * 7}])
    real, attempts = SlotEngine.prefill, []

    def failing(self, prompts, past=None):
        if spy.ready.is_set():
            attempts.append(len(prompts))
            if len(prompts) > 1 or prompts[0] == bad:  # the group forward, and the bad prompt on its own
                raise _Boom("bad prompt")
        return real(self, prompts, past)

    monkeypatch.setattr(SlotEngine, "prefill", failing)
    good = [enc(runner, i) for i in range(3)]
    before = _settled()

    async def run():
        sched = GSched(runner, max_batch=5)  # the running row + the group of four
        running = sched.submit(runner.encode(STORY), 60)
        async with sched:
            await wait_for(lambda: running.out.qsize() >= 3, "the running row to decode")  # start + two tokens
            spy.hold_at_next_step()
            await wait_for(spy.blocked.is_set, "the thread to pause between steps")
            jobs = [sched.submit(p, 20) for p in (good[0], bad, good[1], good[2])]  # all in one turn
            spy.release()
            return running, await collect(running), jobs, [await collect(j) for j in jobs]

    running, run_ev, jobs, (g0, b, g1, g2) = asyncio.run(run())
    assert attempts[:2] == [1, 4]  # the running row's own prefill, then the failed group of four
    assert sorted(attempts[2:]) == [1, 1, 1, 1]  # every row retried alone
    assert terminals(run_ev) == ["done"] and len(tokens(run_ev)) == 60  # the running batch never noticed
    assert_near_hf(runner, running, run_ev)
    assert terminals(b) == ["error"] and str(b[-1][1]) == "bad prompt" and b[-1][1].__traceback__ is None
    assert not tokens(b)
    for job, events in zip((jobs[0], jobs[2], jobs[3]), (g0, g1, g2)):
        assert terminals(events) == ["done"] and len(tokens(events)) == 20
        assert_near_hf(runner, job, events)
    assert _settled() - before < ONE_MIB


def test_prefix_hit_forward_error_discards_the_entry_and_the_retry_prefills_in_full(runner, spy, stores, monkeypatch):
    from piston.slots import SlotEngine

    encs = [chat(runner, SYS_1, u) for u in LONG_USERS[:3]]
    real, attempts, state = SlotEngine.prefill, [], {"raised": False}

    def failing_hit(self, prompts, past=None):
        if spy.ready.is_set():
            attempts.append((len(prompts), past is not None))
            if past is not None and not state["raised"]:
                state["raised"] = True
                raise _Boom("hit forward failed")
        return real(self, prompts, past)

    monkeypatch.setattr(SlotEngine, "prefill", failing_hit)

    async def run():
        out = []
        async with GSched(runner, slot_tokens=512) as sched:
            for ids, prefix_len in encs:
                job = sched.submit(ids, 20, None, prefix_len)
                out.append((job, await collect(job)))
        await asyncio.sleep(0)
        return [(j, ev + leftover(j)) for j, ev in out]

    results = asyncio.run(run())
    assert attempts == [(1, False), (1, True), (1, False), (1, True)]  # seed, hit (raised), full retry, a hit on the re-stored prefix
    store = stores[-1]
    assert store.discarded == 1 and store.hits == 1  # the failed hit was never counted; the third request hit
    assert store.misses == 2 and store.stored == 2  # the discarded prefix was stored again by the retry's full prefill
    for job, events in results:
        assert terminals(events) == ["done"] and len(tokens(events)) == 20
        assert_near_hf(runner, job, events)


# =====================================================================================================================
# 5. emit / load failure after first tokens are out
# =====================================================================================================================

async def _running_then_burst(runner, spy, plan, running_tokens=60, running=None, **kw):
    """A row already decoding, then `plan` arrives as ONE group (the thread is paused between steps while it queues).
    Returns (running job, its events, [(job, events) of the burst])."""
    sched = GSched(runner, **kw)
    ids, prefix_len = running or (runner.encode(STORY), 0)
    running = sched.submit(ids, running_tokens, None, prefix_len)
    async with sched:
        await wait_for(lambda: running.out.qsize() >= 3, "the running row to decode")
        spy.hold_at_next_step()
        await wait_for(spy.blocked.is_set, "the thread to pause between steps")
        jobs = [sched.submit(*p) for p in plan]
        spy.release()
        burst_ev = [(j, await collect(j)) for j in jobs]
        mark = len(spy.steps)
        run_ev = await collect(running)
        follow = await request(sched, enc(runner, 5), 12)
    await asyncio.sleep(0)
    return running, run_ev + leftover(running), [(j, ev + leftover(j)) for j, ev in burst_ev], mark, follow


@pytest.mark.parametrize("where", ["load", "first_emit"])
def test_failure_after_first_tokens_are_out_repeats_no_token_and_leaves_live_clean(runner, spy, monkeypatch, where):
    """Rows of a prefilled group already posted first tokens when emit/load raises on the second row. Every row of
    that forward gets exactly one error (no retry: it would repeat a token), `live` keeps only the running row, and
    that row and later requests are unharmed."""
    import piston.graph_scheduler as gs
    from piston.slots import SlotEngine

    calls = {"n": 0}
    if where == "load":
        real_load = SlotEngine.load

        def failing(self, slot, keys, values, row, length):
            if spy.hold is None and spy.blocked.is_set():
                calls["n"] += 1
                if calls["n"] == 2:
                    raise _Boom("load failed")
            return real_load(self, slot, keys, values, row, length)

        monkeypatch.setattr(SlotEngine, "load", failing)
    else:
        real_emit = gs._emit

        def failing_emit(runner, row, token):
            if not row.seq.output_ids and spy.blocked.is_set():  # a first token, after the burst was queued
                calls["n"] += 1
                if calls["n"] == 2:
                    raise _Boom("emit failed")
            return real_emit(runner, row, token)

        monkeypatch.setattr(gs, "_emit", failing_emit)
    plan = [(enc(runner, i), 20) for i in range(3)]
    running, run_ev, burst_ev, mark, (follow_job, follow) = asyncio.run(_running_then_burst(runner, spy, plan))
    assert calls["n"] >= 2
    for job, events in burst_ev:
        assert terminals(events) == ["error"] and events[-1][0] == "error"  # one terminal, and it is the last event
        assert str(events[-1][1]) == f"{where.split('_')[-1]} failed"
    first_tokens = [len(tokens(ev)) for _, ev in burst_ev]
    assert first_tokens == ([1, 1, 0] if where == "load" else [1, 0, 0])  # posted before the failure, never repeated
    assert terminals(run_ev) == ["done"] and len(tokens(run_ev)) == 60
    assert_near_hf(runner, running, run_ev)
    assert set(spy.sizes()) == {1}  # the failed group never joined the batch, not even half-loaded
    assert terminals(follow) == ["done"] and len(tokens(follow)) == 12
    assert_near_hf(runner, follow_job, follow)


def test_emit_failure_in_a_decode_step_fails_every_row_once_and_the_next_request_completes(runner, monkeypatch):
    import piston.graph_scheduler as gs

    real_emit, state = gs._emit, {"n": 0}

    def failing_emit(runner_, row, token):
        if len(row.seq.output_ids) >= 2:
            state["n"] += 1
            if state["n"] == 4:
                raise _Boom("emit failed")
        return real_emit(runner_, row, token)

    monkeypatch.setattr(gs, "_emit", failing_emit)
    ids = [enc(runner, i) for i in range(3)]

    async def run():
        sched = GSched(runner)
        jobs = [sched.submit(i, 30) for i in ids[:2]]
        async with sched:
            failed = [await collect(j) for j in jobs]
            after = await request(sched, ids[2], 16)
        await asyncio.sleep(0)
        return jobs, failed, after

    jobs, failed, (after_job, after) = asyncio.run(run())
    for job, events in zip(jobs, failed):
        events = events + leftover(job)
        assert terminals(events) == ["error"] and events[-1][0] == "error"
    assert terminals(after) == ["done"] and len(tokens(after)) == 16
    assert_near_hf(runner, after_job, after)


# =====================================================================================================================
# 6. client disconnect
# =====================================================================================================================

@pytest.mark.parametrize("victim", [0, 1, 3])
def test_cancel_during_decode_frees_the_slot_at_once_and_compaction_keeps_the_others_correct(runner, spy, monkeypatch, victim):
    """Four rows, slots 0..3. The client of row `victim` leaves just before the 4th decode step. That step's forward
    still includes it, but its token is dropped; the next step has three rows; the last row is moved into the gap."""
    from piston.slots import SlotEngine

    ids = [enc(runner, i) for i in range(4)]
    real, jobs, state = SlotEngine.step, [], {"at": None}

    def cancelling(self, toks, lengths):
        if spy.ready.is_set() and len(toks) == 4 and state["at"] is None and len(spy.steps) >= 3:
            state["at"] = len(spy.steps)
            jobs[victim].cancelled.set()
        return real(self, toks, lengths)

    monkeypatch.setattr(SlotEngine, "step", cancelling)
    before = _settled()

    async def run():
        sched = GSched(runner)
        jobs.extend(sched.submit(p, 60) for p in ids)
        async with sched:
            others = [await collect(j) for i, j in enumerate(jobs) if i != victim]
        await asyncio.sleep(0)
        return others, leftover(jobs[victim])

    others, victim_events = asyncio.run(run())
    at = state["at"]
    sizes = spy.sizes()
    assert sizes[at] == 4 and sizes[at + 1] == 3 and max(sizes[at + 1 :]) == 3
    assert terminals(victim_events) == [] and len([k for k, _ in victim_events if k == "token"]) == 4  # first + 3 steps
    if victim == 3:
        assert spy.moves == []  # the last slot's row left: nothing to close
    else:
        assert spy.moves == [(3, victim, spy.steps[at][1][3] + 1)]  # the last row, with the token just fed, filled the gap
    live = [j for i, j in enumerate(jobs) if i != victim]
    for job, events in zip(live, others):
        assert terminals(events) == ["done"] and len(tokens(events)) == 60
        assert_near_hf(runner, job, events)
    assert _settled() - before < ONE_MIB


def test_cancel_during_prefill_drops_that_row_at_the_first_step_and_others_are_correct(runner, spy, monkeypatch):
    from piston.slots import SlotEngine

    real, holder = SlotEngine.prefill, {}

    def cancelling(self, prompts, past=None):
        out = real(self, prompts, past)
        if spy.ready.is_set() and len(prompts) == 3:
            holder["job"].cancelled.set()  # the client leaves while the group is being prefilled
        return out

    monkeypatch.setattr(SlotEngine, "prefill", cancelling)
    ids = [enc(runner, i) for i in range(3)]
    before = _settled()

    async def run():
        sched = GSched(runner)
        jobs = [sched.submit(i, 20) for i in ids]
        holder["job"] = jobs[1]
        async with sched:
            a, c = await collect(jobs[0]), await collect(jobs[2])
        await asyncio.sleep(0)
        return jobs, a, c, leftover(jobs[1])

    jobs, a, c, v = asyncio.run(run())
    assert terminals(a) == terminals(c) == ["done"] and len(tokens(a)) == len(tokens(c)) == 20
    assert terminals(v) == [] and len(tokens(v)) <= 1  # no terminal event: the client left
    assert spy.sizes()[0] == 3 and set(spy.sizes()[1:]) == {2}  # dropped by the first step
    assert spy.moves == [(2, 1, len(ids[2]) + 1)]  # the last row closed the gap (it had cached one decoded token)
    assert_near_hf(runner, jobs[0], a)
    assert_near_hf(runner, jobs[2], c)
    assert _settled() - before < ONE_MIB


def test_a_job_cancelled_while_waiting_is_skipped_without_any_event(runner, spy):
    ids = [enc(runner, i) for i in range(3)]

    async def run():
        sched = GSched(runner)
        jobs = [sched.submit(i, 10) for i in ids]
        jobs[1].cancelled.set()
        async with sched:
            a, c = await collect(jobs[0]), await collect(jobs[2])
        await asyncio.sleep(0)
        return a, c, leftover(jobs[1])

    a, c, gone = asyncio.run(run())
    assert gone == []  # not even "start"
    assert terminals(a) == terminals(c) == ["done"] and spy.prefills[0][0] == 2


# =====================================================================================================================
# 7. shutdown
# =====================================================================================================================

def test_shutdown_fails_in_flight_queued_and_behind_the_sentinel_jobs_once_each(runner, spy):
    from piston.scheduler import SHUTDOWN_MESSAGE

    ids = [enc(runner, i) for i in range(5)]
    before = _settled()

    async def run():
        sched = GSched(runner, max_batch=2)
        jobs = [sched.submit(p, 200 - 60) for p in ids[:4]]  # two run, two wait for a slot
        async with sched:
            await wait_for(lambda: len(spy.steps) >= 3, "three decode steps")
            spy.hold_at_next_step()
            await wait_for(spy.blocked.is_set, "the thread to pause between steps")
            sched.jobs.put(None)
            behind = sched.submit(ids[4], 20)  # queued after the sentinel
            spy.release()
            await asyncio.to_thread(sched.thread.join, JOIN_TIMEOUT)
            assert not sched.thread.is_alive()
        await asyncio.sleep(0)
        return [[j.out.get_nowait() for _ in range(j.out.qsize())] for j in jobs + [behind]]

    results = asyncio.run(run())
    for events in results:
        assert terminals(events) == ["error"] and events[-1][0] == "error"
        assert str(events[-1][1]) == SHUTDOWN_MESSAGE
    assert [len(tokens(e)) > 0 for e in results] == [True, True, False, False, False]
    assert [e[0][0] for e in results[:2]] == ["start", "start"]
    assert all(e == [e[-1]] for e in results[2:])  # never admitted: the error is the only event
    assert _settled() - before < ONE_MIB


# =====================================================================================================================
# 8. engine start failure
# =====================================================================================================================

@pytest.mark.parametrize("where", ["FastModel", "SlotEngine", "warm"])
def test_engine_start_failure_answers_every_job_until_shutdown(runner, monkeypatch, caplog, where):
    import piston.graph_scheduler as gs
    from piston.slots import SlotEngine

    def boom(*a, **kw):
        raise _Boom("out of memory")

    if where == "warm":
        monkeypatch.setattr(SlotEngine, "warm", boom)
    else:
        monkeypatch.setattr(gs, where, boom)
    ids = [enc(runner, i) for i in range(3)]

    async def run():
        sched = GSched(runner)
        first = [sched.submit(i, 10) for i in ids[:2]]  # queued before the thread starts
        with caplog.at_level(logging.ERROR, logger="piston.graph_scheduler"):
            async with sched:
                a = [await collect(j) for j in first]
                later = sched.submit(ids[2], 10)  # the thread is idle, waiting for jobs, and still answers
                b = await collect(later)
                assert sched.thread.is_alive()
                sched.jobs.put(None)
                await asyncio.to_thread(sched.thread.join, JOIN_TIMEOUT)
                assert not sched.thread.is_alive()
        await asyncio.sleep(0)
        return [ev + leftover(j) for j, ev in zip(first + [later], a + [b])]

    for events in asyncio.run(run()):
        assert events == [("error", events[0][1])]  # one event, the error: no "start", no tokens
        assert str(events[0][1]) == gs.START_FAILED_MESSAGE and events[0][1].__traceback__ is None
    assert any("failed to start" in r.getMessage() and r.exc_info for r in caplog.records)


def test_start_failure_jobs_behind_the_sentinel_get_the_shutdown_error(runner, monkeypatch):
    import piston.graph_scheduler as gs
    from piston.scheduler import SHUTDOWN_MESSAGE

    monkeypatch.setattr(gs, "SlotEngine", lambda *a, **kw: (_ for _ in ()).throw(_Boom("no memory")))
    ids = [enc(runner, i) for i in range(2)]

    async def run():
        sched = GSched(runner)
        before, behind = sched.submit(ids[0], 5), None
        sched.jobs.put(None)
        behind = sched.submit(ids[1], 5)
        sched.thread.start()
        await asyncio.to_thread(sched.thread.join, JOIN_TIMEOUT)
        assert not sched.thread.is_alive()
        await asyncio.sleep(0)
        return leftover(before), leftover(behind)

    first, second = asyncio.run(run())
    assert [str(e[1]) for e in first] == [gs.START_FAILED_MESSAGE] and [str(e[1]) for e in second] == [SHUTDOWN_MESSAGE]


# =====================================================================================================================
# 9. graph recording failure
# =====================================================================================================================

def test_graph_recording_failure_at_start_up_is_a_start_failure_not_a_silent_slow_path(runner, monkeypatch, caplog):
    """Asked for graphs, cannot record them: the scheduler must not serve at the unrecorded speed under the "graph"
    label. Every job gets the start-failure error; --no-cuda-graphs (use_graphs=False) is the way to run without."""
    import piston.graph_scheduler as gs

    def refuse(*a, **kw):
        raise RuntimeError("capture refused")

    ids = [enc(runner, i) for i in range(3)]
    plan = [(i, 40) for i in ids]
    reference = asyncio.run(burst(runner, plan, use_graphs=False))  # never calls torch.cuda.graph
    assert all(terminals(ev) == ["done"] for _, ev in reference)
    monkeypatch.setattr(torch.cuda, "graph", refuse)
    with caplog.at_level(logging.INFO, logger="piston"):
        got = asyncio.run(burst(runner, plan, use_graphs=True))
    for _, events in got:
        assert terminals(events) == ["error"] and not tokens(events)
        assert str(events[-1][1]) == gs.START_FAILED_MESSAGE
    msgs = [r.getMessage() for r in caplog.records]
    assert sum("recording a CUDA graph failed" in m for m in msgs) == 1
    assert any("the slot engine failed to start" in m for m in msgs)
    assert not any("slot engine ready" in m for m in msgs)


# =====================================================================================================================
# 10. a bug escaping the loop
# =====================================================================================================================

def test_a_bug_escaping_the_loop_fails_every_held_job_with_the_crash_message(runner, spy, monkeypatch):
    import piston.graph_scheduler as gs
    from piston.scheduler import CRASH_MESSAGE

    real, state, seen = gs._intake, {"n": 0}, []

    def crashing(jobs, waiting, block):
        state["n"] += 1
        if state["n"] == 2:  # after the first turn admitted two rows; two jobs still wait
            raise _Crash("bug")
        return real(jobs, waiting, block)

    monkeypatch.setattr(gs, "_intake", crashing)
    monkeypatch.setattr(threading, "excepthook", lambda args: seen.append(args.exc_type))
    ids = [enc(runner, i) for i in range(4)]
    before = _settled()

    async def run():
        sched = GSched(runner, max_batch=2)
        jobs = [sched.submit(i, 50) for i in ids]
        sched.thread.start()
        await asyncio.to_thread(sched.thread.join, JOIN_TIMEOUT)
        assert not sched.thread.is_alive()
        await asyncio.sleep(0)
        return [leftover(j) for j in jobs]

    results = asyncio.run(run())
    assert seen == [_Crash]
    for events in results:
        assert terminals(events) == ["error"] and events[-1][0] == "error" and str(events[-1][1]) == CRASH_MESSAGE
    assert [len(tokens(e)) for e in results[:2]] == [2, 2] and [len(tokens(e)) for e in results[2:]] == [0, 0]
    assert _settled() - before < ONE_MIB


# =====================================================================================================================
# 11. over-slot requests
# =====================================================================================================================

def test_over_slot_message_boundary():
    from piston.graph_scheduler import over_slot_message, slot_tokens_for

    assert over_slot_message(100, 28, 128) is None  # exactly full fits
    msg = over_slot_message(100, 29, 128)
    assert "prompt (100 tokens) + max_tokens (29) exceeds one cache slot of 128 tokens" in msg
    assert over_slot_message(1, 1, 2) is None and over_slot_message(2, 1, 2) is not None
    assert slot_tokens_for(32, 65536, 32768) == 2048
    assert slot_tokens_for(1, 65536, 4096) == 4096  # capped at the model's context
    assert slot_tokens_for(4, 10, 4096) == 2 and slot_tokens_for(8, 10, 4096) == 1


def test_scheduler_refuses_an_over_slot_job_and_runs_one_that_exactly_fills_a_slot(runner, spy):
    prompt = runner.encode(STORY)
    slot = 128
    room = slot - len(prompt)

    async def run():
        async with GSched(runner, slot_tokens=slot) as sched:
            refused = await request(sched, prompt, room + 1)
            full = await request(sched, prompt, room)
        return refused, full

    (_, refused), (full_job, full) = asyncio.run(run())
    assert [k for k, _ in refused] == ["error"]  # no "start": it never became a row
    assert f"exceeds one cache slot of {slot} tokens" in str(refused[0][1])
    assert terminals(full) == ["done"] and full[-1][1] == "length" and len(tokens(full)) == room
    assert max(n for _, lengths in spy.steps for n in lengths) == slot - 2  # the last cached position
    assert_near_hf(runner, full_job, full)


@pytest.fixture
def stub_scheduler(monkeypatch):
    """Replaces the GPU thread's target: records its args and answers every job with one token."""
    import piston.graph_scheduler as gs

    seen = []

    def stub(*args):
        seen.append(args)
        jobs = args[1]
        args[-1].set()  # the `ready` event: the server's start-up waits for it
        while (job := jobs.get()) is not None:
            post(job, ("start", len(job.prompt_ids)))
            post(job, ("token", 7))
            post(job, ("timing", (0.01, 0.01)))
            post(job, ("done", "length"))

    monkeypatch.setattr(gs, "run_graph_scheduler", stub)
    return seen


def test_server_answers_400_before_queueing_an_over_slot_request(stub_scheduler):
    from fastapi.testclient import TestClient
    from piston.server import create_app
    from test_piston_server import BODY, FakeRunner

    runner = FakeRunner()  # encode() gives 4 tokens
    app = create_app(runner, "graph", max_batch=2, max_cache_tokens=20, cuda_graphs=False)  # 10 tokens per slot
    with TestClient(app) as client:
        for stream in (False, True):
            r = client.post("/v1/chat/completions", json={**BODY, "max_tokens": 7, "stream": stream})  # 4 + 7 > 10
            assert r.status_code == 400
            err = r.json()["error"]
            assert err["type"] == "invalid_request_error" and err["code"] == "cache_budget_exceeded"
            assert "exceeds one cache slot of 10 tokens" in err["message"]
        ok = client.post("/v1/chat/completions", json={**BODY, "max_tokens": 6})  # 4 + 6 == 10 fits
        assert ok.status_code == 200
    assert len(stub_scheduler) == 1
    args = stub_scheduler[0]
    assert args[0] is runner and args[2:4] == (2, 20) and args[-2] is False  # max_batch, cache tokens, cuda_graphs


# =====================================================================================================================
# 12. create_app / CLI validation
# =====================================================================================================================

def test_create_app_refuses_slots_smaller_than_two_tokens(stub_scheduler):
    from piston.server import create_app
    from test_piston_server import FakeRunner

    for batch, cache in ((8, 8), (3, 5), (32, 63)):
        with pytest.raises(ValueError, match="a slot needs at least 2"):
            create_app(FakeRunner(), "graph", max_batch=batch, max_cache_tokens=cache)
    create_app(FakeRunner(), "graph", max_batch=8, max_cache_tokens=16)  # 2 tokens per slot: allowed
    with pytest.raises(ValueError, match="scheduler must be one of"):
        create_app(FakeRunner(), "nope")


@pytest.fixture
def cli(monkeypatch):
    """main() with the model, the app and the server stubbed out: returns the create_app calls."""
    import uvicorn
    import piston.runner
    import piston.server as server

    calls = []
    monkeypatch.setattr(piston.runner, "Runner", lambda *a, **kw: types.SimpleNamespace(model_id="stub", args=(a, kw)))
    monkeypatch.setattr(server, "create_app", lambda *a, **kw: calls.append((a, kw)) or "app")
    monkeypatch.setattr(uvicorn, "run", lambda *a, **kw: None)

    def run(*argv):
        monkeypatch.setattr(sys, "argv", ["piston", *argv])
        server.main()
        return calls[-1]

    return run


@pytest.mark.parametrize(
    "argv",
    [
        ["--no-cuda-graphs", "--scheduler", "continuous"],
        ["--no-cuda-graphs", "--scheduler", "serial"],
        ["--mode", "naive", "--scheduler", "graph"],
        ["--mode", "naive"],  # graph is the default scheduler now
        ["--mode", "naive", "--scheduler", "continuous"],
    ],
)
def test_cli_refuses_incompatible_flags(cli, argv, capsys):
    with pytest.raises(SystemExit) as exit_:
        cli(*argv)
    assert exit_.value.code == 2
    err = capsys.readouterr().err
    assert "--no-cuda-graphs needs --scheduler graph" in err or "--mode naive needs --scheduler serial" in err


def test_cli_defaults_to_the_graph_scheduler_with_graphs_and_passes_the_flag_through(cli):
    args, _ = cli()
    assert args[1] == "graph" and args[-1] is True  # scheduler, cuda_graphs
    args, _ = cli("--no-cuda-graphs")
    assert args[1] == "graph" and args[-1] is False
    args, _ = cli("--scheduler", "continuous", "--mode", "kv")
    assert args[1] == "continuous"
    args, _ = cli("--scheduler", "serial", "--mode", "naive")  # allowed: the serial loop supports it
    assert args[1] == "serial"


# =====================================================================================================================
# 13. golden policy through run_graph_scheduler
# =====================================================================================================================

def test_20_prompts_through_the_scheduler_graph_equals_eager_and_matches_golden_within_near_ties(runner):
    """Burst of all 20 (the first turn and every later admission are deterministic), 4 slots: graphs vs no graphs is
    strict; against the golden file only near-ties may differ."""
    prompts = load_prompts(None)
    plan = [(runner.encode(p["messages"]), p["max_tokens"]) for p in prompts]
    graph = asyncio.run(burst(runner, plan, use_graphs=True))
    eager = asyncio.run(burst(runner, plan, use_graphs=False))
    for p, (_, g), (_, e) in zip(prompts, graph, eager):
        assert terminals(g) == terminals(e) == ["done"]
        assert tokens(g) == tokens(e), p["id"]
    diverged = golden_divergences(runner, [(p["id"], j, ev) for p, (j, ev) in zip(prompts, graph)])
    report("graph scheduler burst", diverged, len(prompts))
    assert not [d for d in diverged if d[2] > NEAR_TIE], diverged


def test_prompts_alone_through_the_scheduler_graph_equals_eager_and_matches_golden(runner):
    prompts = load_prompts(None)[:4]
    results = {}
    for graphs in (True, False):
        async def run():
            async with GSched(runner, use_graphs=graphs) as sched:
                return [await request(sched, runner.encode(p["messages"]), p["max_tokens"]) for p in prompts]

        results[graphs] = asyncio.run(run())
    diverged = []
    for p, (job, g), (_, e) in zip(prompts, results[True], results[False]):
        assert tokens(g) == tokens(e), p["id"]
        diverged += golden_divergences(runner, [(p["id"], job, g)])
    assert not [d for d in diverged if d[2] > NEAR_TIE], diverged


@pytest.mark.parametrize("order_seed", [0, 1])
def test_staggered_arrivals_through_threads_stay_within_near_ties_of_golden(runner, spy, order_seed):
    rng = random.Random(order_seed)
    prompts = load_prompts(None)
    rng.shuffle(prompts)
    plan = [(p, rng.choice([32, 64, 128]), rng.uniform(0, 1.5)) for p in prompts]

    async def run():
        async with GSched(runner) as sched:
            return await asyncio.gather(*(request(sched, runner.encode(p["messages"]), n, delay=t) for p, n, t in plan))

    results = asyncio.run(run())
    assert all(ev[-1][0] == "done" for _, ev in results)
    assert len(set(spy.sizes())) >= 3  # membership really changed between steps
    diverged = golden_divergences(runner, [(p["id"], job, ev) for (p, _, _), (job, ev) in zip(plan, results)])
    report(f"graph staggered seed {order_seed}", diverged, len(plan))
    assert not [d for d in diverged if d[2] > NEAR_TIE], diverged


# =====================================================================================================================
# 14, 16. batch invariance and bucket boundaries, driven turn by turn (deterministic schedule)
# =====================================================================================================================

class Driver:
    """_admit and _step called on this thread, one turn at a time, with a private event loop: the schedule depends only
    on the plan, so a graph engine and an eager engine see exactly the same one."""

    def __init__(self, runner, engine, prefix_tokens=0, max_prefill_tokens=2048):
        from piston.graph_scheduler import _Live

        self.runner, self.engine = runner, engine
        self.loop = asyncio.new_event_loop()
        self.store = PrefixStore(prefix_tokens)
        self.live, self.waiting, self.pending = _Live(), deque(), []
        self.max_prefill_tokens = max_prefill_tokens
        self.jobs, self.log = [], {}
        with torch.inference_mode():
            engine.reset()

    def submit(self, prompt, max_tokens, sampling=None, prefix_len=0):
        job = Job(prompt, max_tokens, self.loop, asyncio.Queue(), sampling or SamplingParams(), prefix_len=prefix_len)
        self.jobs.append(job)
        self.log[id(job)] = []
        self.waiting.append(job)
        return job

    def turn(self):
        from piston.graph_scheduler import _admit, _step

        with torch.inference_mode():
            _admit(self.runner, self.engine, self.waiting, self.live, self.pending, self.max_prefill_tokens, self.store)
            if self.live.rows:
                _step(self.runner, self.engine, self.live)
        self.loop.run_until_complete(asyncio.sleep(0))
        for job in self.jobs:
            self.log[id(job)] += leftover(job)

    def events(self, job):
        return self.log[id(job)]

    def idle(self):
        return not self.live.rows and not self.waiting

    def run(self, plan, max_turns=3000):
        """plan: [(prompt, max_tokens, arrival turn)]; returns each request's token list."""
        jobs, turn = [], 0
        while turn < max_turns:
            for prompt, n, at in plan:
                if at == turn:
                    jobs.append(self.submit(prompt, n))
            self.turn()
            turn += 1
            if len(jobs) == len(plan) and self.idle():
                break
        assert len(jobs) == len(plan) and self.idle(), "the plan did not finish"
        for j in jobs:
            assert terminals(self.events(j)) == ["done"]
        return [tokens(self.events(j)) for j in jobs]

    def close(self):
        self.loop.close()


@pytest.fixture(scope="module")
def engines(runner):
    from piston.model import FastModel
    from piston.slots import SlotEngine

    with torch.inference_mode():
        fast = FastModel(runner.model, 1024)
        graph = SlotEngine(fast, 8, 512, use_graphs=True)
        graph.warm()
        return graph, SlotEngine(fast, 8, 512, use_graphs=False)


def long_prompt(runner, n=250):
    return runner.encode([{"role": "user", "content": system_text(3, 40)}])[:n]  # varied text: every column matters


PLANS = {
    "batch_of_4": [(0, 30, 0), (1, 12, 0), (2, 45, 1), (3, 20, 4)],
    # 4 rows, then a 5th joins (batch bucket 4 -> 8), rows leave at different times (move), and a 250-token prompt
    # decodes across position 255 -> 256 (window 256 -> 512 for the whole batch)
    "batch_of_8_staggered": [
        (0, 40, 0), (1, 8, 0), (2, 30, 0), (3, 16, 0), (4, 35, 2), (5, 50, 3), (6, 10, 3), ("long", 30, 5), (7, 25, 9),
    ],
}


@pytest.mark.parametrize("name", list(PLANS))
def test_batched_decode_equals_eager_strictly_and_alone_within_near_ties(runner, engines, spy, name):
    graph, eager = engines
    spy.ready.set()  # these engines were warmed before the spy existed
    plan = [(long_prompt(runner) if i == "long" else enc(runner, i), n, at) for i, n, at in PLANS[name]]
    outs = {}
    for label, engine in (("graph", graph), ("eager", eager)):
        d = Driver(runner, engine)
        n0, m0 = len(spy.steps), len(spy.moves)
        outs[label] = d.run(plan)
        outs[label + "_steps"] = [s[0] for s in spy.steps[n0:]]
        outs[label + "_moves"] = len(spy.moves) - m0
        d.close()
    assert outs["graph"] == outs["eager"]  # strict: identical schedule, identical forward, with and without graphs
    assert outs["graph_steps"] == outs["eager_steps"]
    sizes = outs["graph_steps"]
    assert max(sizes) >= (5 if name == "batch_of_8_staggered" else 4) and len(set(sizes)) >= 3
    assert outs["graph_moves"] > 0  # rows left from the middle: the last row was moved into the gap
    if name == "batch_of_8_staggered":
        assert 4 in sizes and 5 in sizes  # the batch grew through the 4 -> 5 bucket boundary
        assert any(pos >= 256 for st in spy.steps for pos in st[1])  # positions beyond the first window were decoded
    for (prompt, n, _), got in zip(plan, outs["graph"]):
        d = Driver(runner, graph)
        (alone,) = d.run([(prompt, n, 0)])
        d.close()
        assert_near(runner, prompt, got, alone, f"{name} prompt of {len(prompt)}")


def test_a_row_crossing_position_255_to_256_inside_a_busy_batch_matches_the_eager_engine(runner, engines):
    graph, eager = engines
    plan = [(long_prompt(runner, 250), 40, 0), (enc(runner, 1), 40, 0), (enc(runner, 2), 40, 1)]
    got = {}
    for label, engine in (("graph", graph), ("eager", eager)):
        d = Driver(runner, engine)
        got[label] = d.run(plan)
        d.close()
    assert got["graph"] == got["eager"] and all(len(t) == 40 for t in got["graph"])
    for (prompt, n, _), tokens_ in zip(plan, got["graph"]):  # graph and eager share the window choice: check HF too
        assert_near(runner, prompt, tokens_, hf_greedy(runner, prompt, n), f"prompt of {len(prompt)}")


# =====================================================================================================================
# 17. seeded sampling
# =====================================================================================================================

def test_seeded_sampling_row_reproduces_alone_and_in_a_busy_batch(runner32, spy):
    """fp32 as in the continuous scheduler's test: in fp16 a different batch shape moves a logit by ~0.05, enough to
    flip a multinomial draw near a CDF boundary; that is rounding, not shared RNG state."""
    runner = runner32
    story = runner.encode(STORY)

    async def alone(seed):
        async with GSched(runner) as sched:
            return tokens((await request(sched, story, 24, SamplingParams(1.0, 0.9, seed)))[1])

    async def busy():
        async with GSched(runner) as sched:
            others = [request(sched, runner.encode(p["messages"]), 48, delay=0.02 * i)
                      for i, p in enumerate(load_prompts(None)[:3])]
            seeded = request(sched, story, 24, SamplingParams(1.0, 0.9, 5), delay=0.1)
            results = await asyncio.gather(seeded, *others)
            return tokens(results[0][1])

    a = asyncio.run(alone(5))
    assert len(a) >= 20
    n_alone = len(spy.steps)
    assert asyncio.run(busy()) == a
    assert max(spy.sizes()[n_alone:]) > 1  # it really ran inside a batch
    assert asyncio.run(alone(6)) != a


# =====================================================================================================================
# 18. prefix cache through the graph scheduler
# =====================================================================================================================

def _checksum(store):
    return [(float(e.layers[0].double().sum()), float(e.layers[1].double().sum())) for e in store._entries.values()]


def test_prefix_hits_are_counted_and_borrowers_do_not_mutate_the_store(runner, spy, stores):
    encs = [chat(runner, SYS_1, u) for u in LONG_USERS[:3]] + [chat(runner, SYS_2, LONG_USERS[0])]
    prefix_len = encs[0][1]

    async def run():
        out, snaps = [], []
        async with GSched(runner, slot_tokens=512) as sched:
            for ids, plen in encs:
                job = sched.submit(ids, 30, None, plen)
                out.append((job, await collect(job)))
                snaps.append(_checksum(stores[-1]))
        await asyncio.sleep(0)
        return [(j, ev + leftover(j)) for j, ev in out], snaps

    results, snaps = asyncio.run(run())
    store = stores[-1]
    assert (store.hits, store.misses, store.stored) == (2, 2, 2)
    assert store.reused_tokens == 2 * prefix_len
    # misses prefill the whole prompt; hits only the suffix, from a past
    assert [(rows, lens[0], past) for rows, lens, past in spy.prefills] == [
        (1, len(encs[0][0]), False), (1, len(encs[1][0]) - prefix_len, True),
        (1, len(encs[2][0]) - prefix_len, True), (1, len(encs[3][0]), False),
    ]
    assert snaps[0] == snaps[1] == snaps[2]  # the SYS_1 entry never changed while two borrowers decoded
    assert snaps[3][: len(snaps[0])] == snaps[0]
    for job, events in results:
        assert terminals(events) == ["done"] and len(tokens(events)) == 30
        assert_near_hf(runner, job, events)


def test_admission_charges_a_prefix_hit_for_its_suffix_only(runner, spy, stores):
    seed = chat(runner, SYS_1, LONG_USERS[0])
    hits = [chat(runner, SYS_1, u) for u in LONG_USERS[1:4]]
    suffixes = [len(ids) - plen for ids, plen in hits]
    cap = 3 * max(suffixes)  # three suffixes fit one prefill forward; three full prompts (~170 tokens each) never would
    assert cap < 2 * len(hits[0][0])
    plan = [(ids, 6, None, plen) for ids, plen in hits]

    asyncio.run(_running_then_burst(runner, spy, plan, running=seed, slot_tokens=512, max_prefill_tokens=cap))
    # prefills: the seed row (a miss), then ONE forward of three rows holding suffix tokens only, from a past
    assert spy.prefills[0][2] is False and spy.prefills[1] == (3, tuple(suffixes), True) and stores[-1].hits == 3
    spy.prefills.clear()
    asyncio.run(_running_then_burst(runner, spy, plan, running=seed, slot_tokens=512, max_prefill_tokens=cap, prefix_cache_tokens=0))
    assert len(spy.prefills) == 1 + 3 + 1 and all(p[0] == 1 and not p[2] for p in spy.prefills)  # no store: charged in full, split


def test_budget_zero_never_touches_the_store_and_outputs_agree(runner, spy, stores, monkeypatch):
    calls = []
    for name in ("peek", "put", "record", "discard"):
        real = getattr(PrefixStore, name)
        monkeypatch.setattr(PrefixStore, name, lambda self, *a, _n=name, _r=real, **k: (calls.append(_n), _r(self, *a, **k))[1])
    encs = [chat(runner, SYS_1, u) for u in LONG_USERS[:3]]
    results = asyncio.run(burst(runner, [(ids, 16, None, plen) for ids, plen in encs], prefix_cache_tokens=0, slot_tokens=512))
    assert calls == [] and stores[-1].hits == stores[-1].misses == stores[-1].stored == 0
    assert all(past is False for _, _, past in spy.prefills)
    for job, events in results:
        assert terminals(events) == ["done"] and len(tokens(events)) == 16
        assert_near_hf(runner, job, events)


# =====================================================================================================================
# 19. soak
# =====================================================================================================================

def test_200_random_requests_complete_with_one_terminal_each_and_memory_returns(runner, spy):
    rng = random.Random(4321)
    words = "the quick brown fox jumps over a lazy dog while seven wizards quietly hex".split()
    plan = []
    for k in range(200):
        text = " ".join(rng.choice(words) for _ in range(rng.randint(1, 60)))
        if rng.random() < 0.25:  # a shared system turn: prefix-cache hits and misses
            ids, plen = chat(runner, rng.choice([SYS_1, SYS_2]), text)
        else:
            ids, plen = runner.encode([{"role": "user", "content": text}]), 0
        sampling = SamplingParams(1.0, 0.9, rng.randrange(1000)) if rng.random() < 0.2 else None
        cancel_after = rng.randint(1, 4) if rng.random() < 0.1 else None
        plan.append((ids, plen, rng.randint(1, 32), sampling, cancel_after, rng.uniform(0, 4)))
    before = _settled()

    async def one(sched, ids, plen, n, sampling, cancel_after, delay):
        await asyncio.sleep(delay)
        job = sched.submit(ids, n, sampling, plen)
        return job, await collect(job, cancel_after)

    async def run():
        async with GSched(runner, max_batch=8, slot_tokens=512) as sched:
            results = await asyncio.gather(*(one(sched, *p) for p in plan))
        await asyncio.sleep(0)
        return [(j, ev + leftover(j)) for j, ev in results]

    results = asyncio.run(run())
    for (ids, plen, n, sampling, cancel_after, _), (job, events) in zip(plan, results):
        assert not any(k == "error" for k, _ in events), events[-1]
        if cancel_after is not None:
            assert len(terminals(events)) <= 1  # the client left: at most a "done" that raced it
            continue
        assert terminals(events) == ["done"] and events[-1][0] == "done"
        got, finish = len(tokens(events)), events[-1][1]
        assert got == n if finish == "length" else got < n
    assert max(spy.sizes()) > 4
    assert _settled() - before < ONE_MIB


# =====================================================================================================================
# 20. the log lines reach the real piston loggers (not only a caplog handler)
# =====================================================================================================================

def test_request_done_and_prefill_forward_lines_are_printed_by_the_real_server_logging(runner, monkeypatch, capsys):
    """Runs the real main() with the model and uvicorn stubbed. main() calls logging.basicConfig, which does nothing
    when the root logger already has handlers (pytest's caplog installs one), so the root handlers are emptied first:
    what main() sets up is then what prints, as in the real server. A caplog-only test once passed while the server
    printed nothing."""
    import uvicorn
    import piston.runner
    from fastapi.testclient import TestClient

    root = logging.getLogger()
    saved_level = root.level
    monkeypatch.setattr(root, "handlers", [])
    monkeypatch.setattr(piston.runner, "Runner", lambda *a, **kw: runner)
    seen = {}

    def fake_run(app, **kw):
        with TestClient(app) as client:
            r = client.post("/v1/chat/completions", json={
                "messages": [{"role": "user", "content": "Say hi."}], "max_tokens": 6, "seed": 1,
            })
            seen["status"] = r.status_code

    monkeypatch.setattr(uvicorn, "run", fake_run)
    monkeypatch.setattr(sys, "argv", ["piston", "--max-batch", "2", "--max-cache-tokens", "512"])
    try:
        from piston.server import main

        main()
    finally:
        root.setLevel(saved_level)
    assert seen["status"] == 200
    err = capsys.readouterr().err
    assert "piston.graph_scheduler: prefill forward: rows=1 prefilled_tokens=" in err
    assert "piston.scheduler: request done: prompt_tokens=" in err
    assert "piston.slots: slot engine ready: slots=2 slot_tokens=256 graphs=" in err
