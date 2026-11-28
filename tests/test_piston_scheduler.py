"""Continuous batching scheduler tests (Milestone 4 Stage B): need torch, CUDA, transformers and the cached model.

run_scheduler runs on its own thread with real Jobs; the test's event loop plays the HTTP side, reading Job.out
exactly as server.run_job does.
"""
import asyncio
import json
import queue
import random
import threading
from typing import NamedTuple

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

from dyno.load import load_prompts  # noqa: E402
from piston.sampling import SamplingParams  # noqa: E402
from piston.jobs import Job  # noqa: E402
from piston.prefix_cache import DEFAULT_PREFIX_CACHE_TOKENS  # noqa: E402
from test_piston_batch import first_diff, top2_margin  # noqa: E402
from test_piston_runner import GOLDEN, NEAR_TIE, run_mode  # noqa: E402

pytestmark = pytest.mark.gpu

TIMEOUT = 120  # seconds one request may wait for its next event before the test fails instead of hanging
JOIN_TIMEOUT = 10  # seconds the scheduler thread may take to exit after the shutdown sentinel
ONE_MIB = 1 << 20
DEFAULT_MAX_BATCH = 32
DEFAULT_MAX_CACHE_TOKENS = 65536
DEFAULT_MAX_PREFILL_TOKENS = 2048
STORY = [{"role": "user", "content": "Write a long story about a dragon."}]


@pytest.fixture(scope="module")
def runner():
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")
    from piston.runner import Runner

    r = Runner()

    async def warm_up():  # the first forward in a process allocates ~9 MiB of library workspace (cuBLAS) for good
        async with Sched(r) as sched:
            await request(sched, r.encode(STORY), 2)

    asyncio.run(warm_up())  # so a memory check in a test run alone (-k) does not count it as a leak
    return r


class Sched:
    """run_scheduler on a thread, fed from the running event loop."""

    def __init__(
        self, runner, max_batch=DEFAULT_MAX_BATCH, max_cache_tokens=DEFAULT_MAX_CACHE_TOKENS,
        max_prefill_tokens=DEFAULT_MAX_PREFILL_TOKENS, prefix_cache_tokens=DEFAULT_PREFIX_CACHE_TOKENS,
    ):
        from piston.scheduler import run_scheduler

        self.loop = asyncio.get_running_loop()
        self.jobs: queue.Queue = queue.Queue()
        self.thread = threading.Thread(
            target=run_scheduler, args=(runner, self.jobs, max_batch, max_cache_tokens, max_prefill_tokens, prefix_cache_tokens), name="gpu-worker", daemon=True
        )

    async def __aenter__(self):
        self.thread.start()
        return self

    async def __aexit__(self, *exc):
        self.jobs.put(None)
        await asyncio.to_thread(self.thread.join, JOIN_TIMEOUT)
        assert not self.thread.is_alive(), "scheduler thread did not exit after shutdown"

    def submit(self, prompt_ids, max_tokens, sampling=None, prefix_len=0) -> Job:
        job = Job(prompt_ids, max_tokens, self.loop, asyncio.Queue(), sampling or SamplingParams(), prefix_len=prefix_len)
        self.jobs.put(job)
        return job


async def collect(job, cancel_after=None) -> list[tuple[str, object]]:
    """Events until done/error. With cancel_after, the client "disconnects" after that many tokens."""
    events, n = [], 0
    while True:
        kind, value = await asyncio.wait_for(job.out.get(), TIMEOUT)
        events.append((kind, value))
        if kind == "token":
            n += 1
            if n == cancel_after:
                job.cancelled.set()
                return events
        if kind in ("done", "error"):
            return events


async def request(sched, prompt_ids, max_tokens, sampling=None, delay=0.0, cancel_after=None):
    await asyncio.sleep(delay)
    job = sched.submit(prompt_ids, max_tokens, sampling)
    return job, await collect(job, cancel_after)


def tokens(events):
    return [v for k, v in events if k == "token"]


class Step(NamedTuple):
    rows: int
    cache_len: int
    mask_len: int
    no_padding: bool


@pytest.fixture
def decode_spy(monkeypatch):
    """Records the batch shape of every decode step the scheduler runs."""
    import piston.scheduler as scheduler

    real = scheduler.decode_batch
    steps: list[Step] = []

    def spying(runner, toks, mask, cache):
        steps.append(Step(len(toks), cache.get_seq_length(), mask.shape[1], bool(mask.all())))
        return real(runner, toks, mask, cache)

    monkeypatch.setattr(scheduler, "decode_batch", spying)
    return steps


def _allocated():
    torch.cuda.synchronize()
    return torch.cuda.memory_allocated()


def golden_divergences(runner, results):
    """(prompt id, first diverging position, top-2 margin there) for each (pid, job, events) that differs."""
    golden = json.loads(GOLDEN.read_text())["prompts"]
    out = []
    for pid, job, events in results:
        ours = tokens(events)
        d = first_diff(ours, golden[pid]["ids"][: job.max_tokens])
        if d is not None:
            out.append((pid, d, top2_margin(runner, job.prompt_ids + ours[:d])))
    return out


def report(label, diverged, total):
    print(f"\n{label}: {len(diverged)} of {total} requests diverge from golden (id, first position, top-2 margin):")
    for d in diverged:
        print(f"  {d[0]} pos {d[1]} margin {d[2]:.4f}")


def test_single_request_equals_serial_kv(runner):
    """Strict: alone, the scheduler's batch of 1 has no padding and does the serial KV loop's maths."""
    prompts = load_prompts(None)[:4]
    serial = {p["id"]: run_mode(runner, p, "kv") for p in prompts}

    async def run():
        async with Sched(runner) as sched:
            return [await request(sched, serial[p["id"]][0].prompt_ids, p["max_tokens"]) for p in prompts]

    for p, (_, events) in zip(prompts, asyncio.run(run())):
        seq, ids = serial[p["id"]]
        assert events[0] == ("start", len(seq.prompt_ids))
        assert tokens(events) == ids, p["id"]
        assert events[-1] == ("done", seq.finish_reason)
        assert events[-2][0] == "timing"


@pytest.mark.parametrize("order_seed", [0, 1])
def test_staggered_arrivals_within_near_ties_of_golden(runner, decode_spy, order_seed):
    """20 requests, shuffled order, random arrival times and max_tokens: rows join and leave mid-flight."""
    rng = random.Random(order_seed)
    prompts = load_prompts(None)
    rng.shuffle(prompts)
    plan = [(p, rng.choice([32, 64, 128]), rng.uniform(0, 1.5)) for p in prompts]

    async def run():
        async with Sched(runner) as sched:
            return await asyncio.gather(
                *(request(sched, runner.encode(p["messages"]), n, delay=t) for p, n, t in plan)
            )

    results = asyncio.run(run())
    assert all(events[-1][0] == "done" for _, events in results)
    sizes = [s.rows for s in decode_spy]
    assert len(set(sizes)) > 3, sizes  # membership really changed between steps
    assert all(s.cache_len == s.mask_len for s in decode_spy)
    diverged = golden_divergences(runner, [(p["id"], job, ev) for (p, _, _), (job, ev) in zip(plan, results)])
    report(f"order seed {order_seed}, max batch {max(sizes)}", diverged, len(plan))
    real = [d for d in diverged if d[2] > NEAR_TIE]
    assert not real, real


@pytest.fixture
def runner32():
    """fp32 copy of the model, for this file's one test that needs rounding noise out of the way."""
    from piston.runner import Runner

    r = Runner(dtype=torch.float32)
    yield r
    del r
    torch.cuda.empty_cache()


def test_seeded_sampling_same_alone_and_in_busy_batch(runner32, decode_spy):
    """Per-row generators: a seed reproduces whatever the batch-mates. Run in fp32: in fp16 the batched logits of
    this row differ from the alone run by up to 0.059 (padding and batch shape change the summation order), which
    moved a multinomial draw across a CDF boundary at token 18 (p 0.096 vs 0.226). That is rounding, not shared
    RNG state; fp32 rounding is ~1e-6, too small to move a draw."""
    runner = runner32
    story = runner.encode(STORY)

    async def alone(seed):
        async with Sched(runner) as sched:
            return tokens((await request(sched, story, 24, SamplingParams(1.0, 0.9, seed)))[1])

    async def busy():
        async with Sched(runner) as sched:
            others = [request(sched, runner.encode(p["messages"]), 48, delay=0.02 * i)
                      for i, p in enumerate(load_prompts(None)[:6])]
            seeded = request(sched, story, 24, SamplingParams(1.0, 0.9, 5), delay=0.1)
            results = await asyncio.gather(seeded, *others)
            return tokens(results[0][1])

    a = asyncio.run(alone(5))
    assert len(a) >= 20  # long enough that two different seeds colliding is negligible
    n_alone = len(decode_spy)
    assert asyncio.run(busy()) == a
    assert max(s.rows for s in decode_spy[n_alone:]) > 1  # it really ran inside a batch
    assert asyncio.run(alone(6)) != a


class _Boom(RuntimeError):
    pass


def test_forward_error_mid_batch_fails_every_row_and_scheduler_survives(runner, decode_spy, monkeypatch):
    fail_on_call = 8  # prefills and the first decode steps succeed; by then all three rows are in the batch
    model = runner.model
    real = type(model).__call__
    calls = {"n": 0}

    def failing_once(self, *a, **kw):
        calls["n"] += 1
        if calls["n"] - 1 == fail_on_call:
            raise _Boom("forward failed")
        return real(self, *a, **kw)

    prompts = [runner.encode(p["messages"]) for p in load_prompts(None)[:3]]
    before = _allocated()
    monkeypatch.setattr(type(model), "__call__", failing_once)

    async def run():
        async with Sched(runner) as sched:
            failed = await asyncio.gather(*(collect(sched.submit(p, 40)) for p in prompts))
            after_error = await request(sched, prompts[0], 8)
            return failed, after_error

    failed, (_, after) = asyncio.run(run())
    monkeypatch.undo()
    for events in failed:
        kind, err = events[-1]
        assert kind == "error" and str(err) == "forward failed"
        assert err.__traceback__ is None  # a fresh exception: no frames that could pin cache tensors
        assert not any(k == "done" for k, _ in events)
    assert decode_spy[fail_on_call - 3].rows == 3  # the failing forward was a 3-row decode step (3 prefills before)
    assert after[-1] == ("done", "length") and len(tokens(after)) == 8
    assert _allocated() - before < ONE_MIB


def test_cancelled_row_is_evicted_at_once_and_freed(runner, decode_spy):
    ps = load_prompts(None)[:3]
    ids = [runner.encode(p["messages"]) for p in ps]
    cancel_at = {}
    before = _allocated()

    async def victim(sched):
        job = sched.submit(ids[1], 128)
        events = await collect(job, cancel_after=5)
        cancel_at["step"] = len(decode_spy)
        return job, events

    async def run():
        async with Sched(runner) as sched:
            return await asyncio.gather(request(sched, ids[0], 40), victim(sched), request(sched, ids[2], 40))

    (job0, ev0), (_, victim_events), (job2, ev2) = asyncio.run(run())
    assert len(tokens(victim_events)) == 5 and victim_events[-1][0] == "token"  # no done: the client left
    sizes = [s.rows for s in decode_spy]
    assert max(sizes) == 3
    # The step in flight when the client left may still include it; the one after must not.
    assert sizes[cancel_at["step"] + 1] == 2, (cancel_at, sizes)
    assert ev0[-1][0] == ev2[-1][0] == "done"
    diverged = golden_divergences(runner, [(ps[0]["id"], job0, ev0), (ps[2]["id"], job2, ev2)])
    report("cancel neighbours", diverged, 2)
    assert not [d for d in diverged if d[2] > NEAR_TIE], diverged
    assert _allocated() - before < ONE_MIB


def test_shutdown_fails_in_flight_and_queued_jobs_and_thread_exits(runner, decode_spy):
    from piston.scheduler import SHUTDOWN_MESSAGE

    ids = [runner.encode(p["messages"]) for p in load_prompts(None)[:4]]
    before = _allocated()

    async def run():
        async with Sched(runner, max_batch=2) as sched:
            jobs = [sched.submit(p, 200) for p in ids]  # two run, two wait for a slot
            pending = [asyncio.ensure_future(collect(j)) for j in jobs]
            while sum(s.rows == 2 for s in decode_spy) < 3:
                await asyncio.sleep(0.01)
            sched.jobs.put(None)
            await asyncio.to_thread(sched.thread.join, JOIN_TIMEOUT)
            assert not sched.thread.is_alive()
            return await asyncio.gather(*pending)

    results = asyncio.run(run())
    for events in results:
        kind, err = events[-1]
        assert kind == "error" and str(err) == SHUTDOWN_MESSAGE
    assert [len(tokens(e)) > 0 for e in results] == [True, True, False, False]
    assert _allocated() - before < ONE_MIB


def test_over_budget_request_is_refused_and_next_one_runs(runner):
    prompt = runner.encode(STORY)
    budget = 256

    async def run():
        async with Sched(runner, max_cache_tokens=budget) as sched:
            refused = await request(sched, prompt, budget)  # prompt + max_tokens > budget
            ok = await request(sched, prompt, 16)
            return refused, ok

    (_, refused), (_, ok) = asyncio.run(run())
    kind, err = refused[-1]
    assert kind == "error" and "cache budget of 256 tokens" in str(err)
    assert ok[-1] == ("done", "length") and len(tokens(ok)) == 16


def test_max_batch_respected(runner, decode_spy):
    ids = [runner.encode(p["messages"]) for p in load_prompts(None)[:8]]

    async def run():
        async with Sched(runner, max_batch=3) as sched:
            return await asyncio.gather(*(request(sched, p, 16) for p in ids))

    assert all(ev[-1][0] == "done" for _, ev in asyncio.run(run()))
    assert max(s.rows for s in decode_spy) == 3


def test_cache_budget_limits_batch_size(runner, decode_spy):
    prompt = runner.encode(STORY)
    need = len(prompt) + 16
    budget = 2 * need + need // 2  # room for 2 rows at the longest length, not 3

    async def run():
        async with Sched(runner, max_cache_tokens=budget) as sched:
            return await asyncio.gather(*(request(sched, prompt, 16) for _ in range(6)))

    assert all(ev[-1][0] == "done" for _, ev in asyncio.run(run()))
    assert max(s.rows for s in decode_spy) == 2


def test_200_random_requests_complete_and_memory_returns(runner, decode_spy):
    rng = random.Random(1234)
    words = "the quick brown fox jumps over a lazy dog while seven wizards quietly hex".split()
    plan = []
    for _ in range(200):
        text = " ".join(rng.choice(words) for _ in range(rng.randint(1, 120)))
        sampling = SamplingParams(1.0, 0.9, rng.randrange(1000)) if rng.random() < 0.2 else None
        plan.append((runner.encode([{"role": "user", "content": text}]), rng.randint(1, 32), sampling, rng.uniform(0, 5)))
    before = _allocated()

    async def run():
        async with Sched(runner) as sched:
            return await asyncio.gather(*(request(sched, p, n, s, delay=t) for p, n, s, t in plan))

    results = asyncio.run(run())
    for (_, n, _, _), (_, events) in zip(plan, results):
        kind, finish = events[-1]
        assert kind == "done"
        got = len(tokens(events))
        assert got == n if finish == "length" else got < n
    assert max(s.rows for s in decode_spy) > 8
    assert all(s.cache_len == s.mask_len for s in decode_spy)
    assert _allocated() - before < ONE_MIB


def test_cache_trimmed_when_longest_row_leaves(runner, decode_spy):
    long_prompt = runner.encode([{"role": "user", "content": " ".join(["dragon"] * 300)}])
    short_prompt = runner.encode([{"role": "user", "content": "hi"}])

    async def run():
        async with Sched(runner) as sched:
            return await asyncio.gather(request(sched, long_prompt, 4), request(sched, short_prompt, 30))

    assert all(ev[-1][0] == "done" for _, ev in asyncio.run(run()))
    together = [s for s in decode_spy if s.rows == 2]
    assert together and all(s.mask_len >= len(long_prompt) and not s.no_padding for s in together)
    alone = decode_spy[decode_spy.index(together[-1]) + 1 :]
    assert alone and all(s.rows == 1 and s.no_padding for s in alone)  # every padding column was trimmed
    assert alone[0].mask_len < len(short_prompt) + 30 < len(long_prompt)
    assert all(s.cache_len == s.mask_len for s in decode_spy)


def test_every_scheduler_forward_keeps_only_last_position_logits(runner, monkeypatch):
    """M3 finding H, scheduler paths: newcomer prefills and batched decode steps return one position only."""
    model = runner.model
    real = type(model).__call__
    shapes = []

    def spying(self, *a, **kw):
        out = real(self, *a, **kw)
        shapes.append(tuple(out.logits.shape))
        return out

    monkeypatch.setattr(type(model), "__call__", spying)  # undone on teardown, even if the test fails
    ids = [runner.encode(p["messages"]) for p in load_prompts(None)[:4]]

    async def run():
        async with Sched(runner) as sched:
            return await asyncio.gather(*(request(sched, p, 12, delay=0.05 * i) for i, p in enumerate(ids)))

    asyncio.run(run())
    assert len(shapes) > 4 and max(s[0] for s in shapes) > 1
    assert all(s[1] == 1 for s in shapes), shapes


def terminals(events):
    return [k for k, _ in events if k in ("done", "error")]


def test_step_failing_after_a_row_finished_sends_one_terminal_event_per_job(runner, monkeypatch):
    """evict raises in the step where the short row has just posted "done": that row must not also get an error."""
    import piston.scheduler as scheduler

    real = scheduler.evict
    calls = {"n": 0}

    def failing_once(*a):
        calls["n"] += 1
        if calls["n"] == 1:
            raise _Boom("evict failed")
        return real(*a)

    monkeypatch.setattr(scheduler, "evict", failing_once)
    ids = [runner.encode(p["messages"]) for p in load_prompts(None)[:2]]
    before = _allocated()

    async def run():
        async with Sched(runner) as sched:
            jobs = [sched.submit(ids[0], 3), sched.submit(ids[1], 40)]
            first = await asyncio.gather(*(collect(j) for j in jobs))
            after = await request(sched, ids[0], 4)
        await asyncio.sleep(0)  # thread joined: run any posts still scheduled on this loop
        # Anything still queued arrived after the job's terminal event: a second terminal would show up here.
        return [ev + [j.out.get_nowait() for _ in range(j.out.qsize())] for j, ev in zip(jobs, first)], after

    (short, long_), (_, after) = asyncio.run(run())
    assert terminals(short) == ["done"] and len(tokens(short)) == 3
    assert terminals(long_) == ["error"] and str(long_[-1][1]) == "evict failed"
    assert terminals(after) == ["done"]
    assert _allocated() - before < ONE_MIB


class _ExplodesOnce(threading.Event):
    """A cancelled flag whose first is_set() raises: an error escaping job selection in _admit after an earlier job
    was already selected (no real input reaches that path; this is how the test gets there)."""

    def __init__(self):
        super().__init__()
        self.armed = True

    def is_set(self):
        if self.armed:
            self.armed = False
            raise _Boom("admit failed")
        return super().is_set()


def test_admit_failure_during_selection_loses_no_job(runner):
    ids = [runner.encode(p["messages"]) for p in load_prompts(None)[:2]]

    async def run():
        sched = Sched(runner)
        loop = asyncio.get_running_loop()
        a = Job(ids[0], 20, loop, asyncio.Queue())
        b = Job(ids[1], 20, loop, asyncio.Queue(), cancelled=_ExplodesOnce())
        sched.jobs.put(a)
        sched.jobs.put(b)  # both in one turn: a is selected, then b's flag raises
        async with sched:
            return await collect(a), await collect(b)

    a, b = asyncio.run(run())
    assert terminals(a) == ["done"] and terminals(b) == ["done"]  # both were requeued and admitted on the next turn


def test_nonfinite_logits_fail_only_that_row(runner, monkeypatch):
    """On CUDA, multinomial over nan probabilities is a device-side assert that kills the process; the row must be
    failed before it is sampled, and its batch-mates must carry on unchanged."""
    import piston.scheduler as scheduler
    from piston.batch import NONFINITE_MESSAGE

    poison_seed = 99
    real = scheduler.choose_tokens

    def poisoning(logits, seqs, gens):
        bad = [i for i, s in enumerate(seqs) if s.sampling.seed == poison_seed and len(s.output_ids) >= 3]
        if bad:
            logits = logits.clone()
            logits[bad[0]] = float("nan")
        return real(logits, seqs, gens)

    monkeypatch.setattr(scheduler, "choose_tokens", poisoning)
    ps = load_prompts(None)[:3]
    ids = [runner.encode(p["messages"]) for p in ps]
    before = _allocated()

    async def run():
        async with Sched(runner) as sched:
            poisoned = request(sched, runner.encode(STORY), 40, SamplingParams(1.0, 0.9, poison_seed))
            results = await asyncio.gather(poisoned, *(request(sched, i, 40) for i in ids))
            return results, await request(sched, ids[0], 4)

    ((_, bad), *mates), (_, after) = asyncio.run(run())
    assert terminals(bad) == ["error"] and str(bad[-1][1]) == NONFINITE_MESSAGE and len(tokens(bad)) == 3
    assert all(terminals(ev) == ["done"] for _, ev in mates)
    diverged = golden_divergences(runner, [(p["id"], job, ev) for p, (job, ev) in zip(ps, mates)])
    report("nan neighbours", diverged, len(mates))
    assert not [d for d in diverged if d[2] > NEAR_TIE], diverged
    assert terminals(after) == ["done"]  # the CUDA context is still healthy
    assert _allocated() - before < ONE_MIB


class _Crash(BaseException):
    """Escapes the loop's `except Exception`: stands in for a scheduler bug."""


def test_loop_crash_fails_every_held_job(runner, monkeypatch):
    import piston.scheduler as scheduler

    def crashing(runner, batch):
        raise _Crash("bug")

    seen = []
    monkeypatch.setattr(scheduler, "_step", crashing)
    monkeypatch.setattr(threading, "excepthook", lambda args: seen.append(args.exc_type))
    ids = [runner.encode(p["messages"]) for p in load_prompts(None)[:3]]
    before = _allocated()

    async def run():
        async with Sched(runner, max_batch=1) as sched:  # one row in the batch, two left waiting
            return await asyncio.gather(*(collect(sched.submit(i, 20)) for i in ids))

    results = asyncio.run(run())
    assert seen == [_Crash]
    for events in results:
        assert terminals(events) == ["error"]
        assert str(events[-1][1]) == scheduler.CRASH_MESSAGE
    assert _allocated() - before < ONE_MIB


def test_create_app_and_cli_refuse_non_positive_limits(monkeypatch):
    import sys

    from piston.server import create_app, main
    from test_piston_server import FakeRunner

    for kw in ({"max_batch": 0}, {"max_cache_tokens": 0}, {"max_prefill_tokens": 0}):
        with pytest.raises(ValueError, match=">= 1"):
            create_app(FakeRunner(), **kw)
    for flag in ("--max-batch", "--max-cache-tokens", "--max-prefill-tokens"):
        monkeypatch.setattr(sys, "argv", ["piston", flag, "0"])
        with pytest.raises(SystemExit):
            main()  # argparse refuses before any model is loaded


def test_over_budget_request_is_400_before_queueing():
    from fastapi.testclient import TestClient
    from piston.server import create_app
    from test_piston_server import BODY, FakeRunner

    runner = FakeRunner()  # encode() gives 4 tokens; nothing may reach the scheduler (a fake cannot run it)
    with TestClient(create_app(runner, max_cache_tokens=10)) as client:
        for stream in (False, True):
            r = client.post("/v1/chat/completions", json={**BODY, "max_tokens": 7, "stream": stream})  # 4 + 7 > 10
            assert r.status_code == 400
            err = r.json()["error"]
            assert err["type"] == "invalid_request_error" and err["code"] == "cache_budget_exceeded"
            assert "cache budget of 10 tokens" in err["message"]
    assert runner.thread_names == []


# --- batched admission (M4 finding G), stall attribution ---

@pytest.fixture
def prefill_spy(monkeypatch):
    """Row count of every prefill forward the scheduler runs."""
    import piston.scheduler as scheduler

    real = scheduler.prefill_batch
    sizes: list[int] = []

    def spying(runner, ids, mask, past=None):
        sizes.append(ids.shape[0])
        return real(runner, ids, mask, past)

    monkeypatch.setattr(scheduler, "prefill_batch", spying)
    return sizes


async def burst(runner, plan, **sched_kw):
    """Queue every (prompt_ids, max_tokens, sampling) before the scheduler thread starts, so the first turn sees the
    whole burst; returns [(job, events)] in plan order."""
    sched = Sched(runner, **sched_kw)
    jobs = [sched.submit(*p) for p in plan]
    async with sched:
        return [(j, await collect(j)) for j in jobs]


def test_burst_is_prefilled_in_one_forward_and_matches_golden(runner, prefill_spy):
    prompts = load_prompts(None)[:12]
    plan = [(runner.encode(p["messages"]), 64, None) for p in prompts]
    results = asyncio.run(burst(runner, plan, max_prefill_tokens=10**6))
    assert prefill_spy == [12]
    assert all(terminals(ev) == ["done"] for _, ev in results)
    diverged = golden_divergences(runner, [(p["id"], j, ev) for p, (j, ev) in zip(prompts, results)])
    report("burst admission", diverged, len(prompts))
    assert not [d for d in diverged if d[2] > NEAR_TIE], diverged


def test_prefill_budget_splits_burst_and_still_admits_a_long_prompt(runner, prefill_spy):
    prompt = runner.encode(STORY)
    plan = [(prompt, 6, None)] * 5
    results = asyncio.run(burst(runner, plan, max_prefill_tokens=2 * len(prompt)))
    assert prefill_spy == [2, 2, 1]
    assert all(terminals(ev) == ["done"] for _, ev in results)
    prefill_spy.clear()
    results = asyncio.run(burst(runner, plan[:3], max_prefill_tokens=1))  # every prompt exceeds the budget alone
    assert prefill_spy == [1, 1, 1]
    assert all(terminals(ev) == ["done"] and len(tokens(ev)) == 6 for _, ev in results)


def test_group_forward_error_retries_alone_and_only_the_bad_prompt_fails(runner, monkeypatch):
    import piston.scheduler as scheduler

    real = scheduler.prefill_batch
    bad = runner.encode([{"role": "user", "content": "poison " * 7}])
    forwards = []

    def failing(runner, ids, mask, past=None):
        forwards.append(tuple(ids.shape))
        if ids.shape[0] > 1 or ids.shape[1] == len(bad):  # the group forward, and the bad prompt on its own
            raise _Boom("bad prompt")
        return real(runner, ids, mask)

    ps = load_prompts(None)[:3]
    good = [runner.encode(p["messages"]) for p in ps]
    before = _allocated()

    async def run():
        async with Sched(runner) as sched:
            running = sched.submit(runner.encode(STORY), 60)  # already decoding when the burst arrives
            while running.out.qsize() < 3:  # start + two tokens: it is in the decode loop
                await asyncio.sleep(0.01)
            monkeypatch.setattr(scheduler, "prefill_batch", failing)
            jobs = [sched.submit(p, 20) for p in (good[0], bad, good[1], good[2])]
            return await collect(running), [await collect(j) for j in jobs]

    run_ev, (g0, b, g1, g2) = asyncio.run(run())
    assert terminals(run_ev) == ["done"] and len(tokens(run_ev)) == 60  # the running batch never noticed
    assert terminals(b) == ["error"] and str(b[-1][1]) == "bad prompt" and b[-1][1].__traceback__ is None
    assert [terminals(e) for e in (g0, g1, g2)] == [["done"]] * 3
    assert [len(tokens(e)) for e in (g0, g1, g2)] == [20, 20, 20]
    assert any(f[0] == 1 and f[1] == len(bad) for f in forwards)
    assert _allocated() - before < ONE_MIB


def test_one_nonfinite_row_in_a_group_fails_alone(runner, prefill_spy, monkeypatch):
    import piston.scheduler as scheduler
    from piston.batch import NONFINITE_MESSAGE

    real = scheduler.choose_tokens

    def poisoning(logits, seqs, gens):
        bad = [i for i, s in enumerate(seqs) if s.sampling.seed == 99 and not s.output_ids]
        if bad:
            logits = logits.clone()
            logits[bad[0]] = float("nan")
        return real(logits, seqs, gens)

    monkeypatch.setattr(scheduler, "choose_tokens", poisoning)
    ids = [runner.encode(p["messages"]) for p in load_prompts(None)[:3]]
    plan = [(ids[0], 20, None), (ids[1], 20, SamplingParams(1.0, 0.9, 99)), (ids[2], 20, None)]
    before = _allocated()
    results = asyncio.run(burst(runner, plan))
    assert prefill_spy == [3]
    (_, a), (_, bad), (_, c) = results
    assert terminals(bad) == ["error"] and str(bad[-1][1]) == NONFINITE_MESSAGE and not tokens(bad)
    assert terminals(a) == terminals(c) == ["done"] and len(tokens(a)) == len(tokens(c)) == 20
    assert _allocated() - before < ONE_MIB


def test_cancel_during_group_prefill_drops_that_row_only(runner, decode_spy, monkeypatch):
    import piston.scheduler as scheduler

    real = scheduler.prefill_batch
    victim = {}

    def cancelling(runner, ids, mask):
        out = real(runner, ids, mask)
        victim["job"].cancelled.set()  # the client leaves while the group is being prefilled
        return out

    monkeypatch.setattr(scheduler, "prefill_batch", cancelling)
    ids = [runner.encode(p["messages"]) for p in load_prompts(None)[:3]]
    before = _allocated()

    async def run():
        sched = Sched(runner)
        jobs = [sched.submit(i, 20) for i in ids]
        victim["job"] = jobs[1]
        async with sched:
            return [await collect(j) for j in (jobs[0], jobs[2])], await collect(jobs[1], cancel_after=1)

    (a, c), v = asyncio.run(run())
    assert terminals(a) == terminals(c) == ["done"] and len(tokens(a)) == len(tokens(c)) == 20
    assert terminals(v) == []  # the client left: no terminal event
    assert decode_spy[0].rows == 3 and all(s.rows == 2 for s in decode_spy[1:])  # dropped by the first step
    assert _allocated() - before < ONE_MIB


def test_shutdown_with_a_prefilled_group_pending_gives_one_terminal_each(runner, monkeypatch):
    import piston.scheduler as scheduler

    real = scheduler.prefill_batch
    holder = {}

    def prefill_then_shutdown(runner, ids, mask):
        out = real(runner, ids, mask)
        holder["sched"].jobs.put(None)
        return out

    monkeypatch.setattr(scheduler, "prefill_batch", prefill_then_shutdown)
    ids = [runner.encode(p["messages"]) for p in load_prompts(None)[:4]]
    before = _allocated()

    async def run():
        sched = holder["sched"] = Sched(runner)
        jobs = [sched.submit(i, 200) for i in ids]
        async with sched:
            await asyncio.to_thread(sched.thread.join, JOIN_TIMEOUT)
            assert not sched.thread.is_alive()
        await asyncio.sleep(0)
        out = []
        while jobs:
            j = jobs.pop(0)
            out.append([j.out.get_nowait() for _ in range(j.out.qsize())])
        return out

    for events in asyncio.run(run()):
        assert terminals(events) == ["error"] and str(events[-1][1]) == scheduler.SHUTDOWN_MESSAGE
    assert _allocated() - before < ONE_MIB


def test_token_gap_s_has_one_entry_per_later_token_and_is_logged(runner, monkeypatch, caplog):
    import logging

    import piston.scheduler as scheduler

    seen = []
    real = scheduler._finish
    monkeypatch.setattr(scheduler, "_finish", lambda row: (seen.append(row.seq), real(row))[1])
    ids = [runner.encode(p["messages"]) for p in load_prompts(None)[:3]]
    with caplog.at_level(logging.INFO, logger="piston.scheduler"):
        asyncio.run(burst(runner, [(i, n, None) for i, n in zip(ids, (1, 9, 25))]))
    assert len(seen) == 3
    for seq in seen:
        assert len(seq.token_gap_s) == len(seq.output_ids) - 1 and all(g > 0 for g in seq.token_gap_s)
    done = [r.getMessage() for r in caplog.records if r.getMessage().startswith("request done")]
    assert len(done) == 3 and sum("token_gap_ms_max=None" in m for m in done) == 1
    assert sum("token_gap_ms_max=" in m for m in done) == 3


def test_row_construction_failure_still_gives_every_job_a_terminal_event(runner, monkeypatch):
    """Selected jobs have left `waiting`; one whose Row cannot be built must be failed, the others carry on."""
    real = SamplingParams.make_generator

    def exploding(self, device):
        if self.seed == 77:
            raise _Boom("no generator")
        return real(self, device)

    monkeypatch.setattr(SamplingParams, "make_generator", exploding)
    ids = [runner.encode(p["messages"]) for p in load_prompts(None)[:3]]
    plan = [(ids[0], 10, None), (ids[1], 10, SamplingParams(1.0, 0.9, 77)), (ids[2], 10, None)]
    before = _allocated()
    (_, a), (_, bad), (_, c) = asyncio.run(burst(runner, plan))
    assert terminals(bad) == ["error"] and str(bad[-1][1]) == "no generator"
    assert terminals(a) == terminals(c) == ["done"] and len(tokens(a)) == len(tokens(c)) == 10
    assert _allocated() - before < ONE_MIB


def test_partial_emit_failure_does_not_repeat_a_first_token(runner, monkeypatch):
    import piston.scheduler as scheduler

    real = scheduler._emit
    calls = {"n": 0}

    def failing_second(runner, row, token):
        calls["n"] += 1
        if calls["n"] == 2:  # row 0's first token is out, row 1's emit blows up
            raise _Boom("emit failed")
        return real(runner, row, token)

    monkeypatch.setattr(scheduler, "_emit", failing_second)
    ids = [runner.encode(p["messages"]) for p in load_prompts(None)[:3]]
    before = _allocated()
    results = asyncio.run(burst(runner, [(i, 10, None) for i in ids]))
    (_, a), (_, b), (_, c) = results
    assert terminals(a) == ["error"] and len(tokens(a)) == 1  # failed, not retried into a second first token
    assert terminals(b) == terminals(c) == ["done"] and len(tokens(b)) == len(tokens(c)) == 10
    assert _allocated() - before < ONE_MIB
