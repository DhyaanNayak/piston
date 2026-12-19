"""Server tests with a fake runner: no GPU, no model."""
import json
import asyncio
import threading
import time

import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

import torch  # noqa: E402
from piston.sampling import sample  # noqa: E402
from piston.sequence import Sequence  # noqa: E402
from piston.jobs import Job, post  # noqa: E402
from piston.jobs import Encoded  # noqa: E402
from piston.server import _worker, create_app  # noqa: E402


class FakeDetok:
    def feed(self, token_id: int) -> str:
        return f"t{token_id} "

    def flush(self) -> str:
        return ""


class FakeRunner:
    model_id = "fake"
    max_context = 5000

    def __init__(
        self, n_tokens: int = 3, finish: str = "stop", fail_at: int | None = None, slow: float = 0.0, timed: bool = False
    ):
        self.timed = timed  # fill in seq timings like the real runner
        self.last_seq = None
        self.n_tokens = n_tokens
        self._finish = finish
        self.fail_at = fail_at  # raise before yielding this token index
        self.slow = slow  # seconds per token
        self.thread_names: list[str] = []
        self.started = threading.Event()
        self.finished = threading.Event()
        self.yielded = 0
        self.closed = threading.Event()  # set when the consumer close()s the generator before it finished
        self.encode_error: Exception | None = None
        self.prefix_len = 0

    def encode(self, messages):
        if self.encode_error is not None:
            raise self.encode_error
        return [1, 2, 3, 4]

    def encode_with_prefix(self, messages):
        return Encoded(self.encode(messages), self.prefix_len)

    def detokenizer(self):
        return FakeDetok()

    def generate(self, seq):
        self.thread_names.append(threading.current_thread().name)
        self.started.set()
        self.last_seq = seq
        try:
            if self.timed:
                seq.prefill_s = 0.5
                seq.decode_step_s = [0.01, 0.03]
            for i in range(min(self.n_tokens, seq.max_tokens)):
                if i == self.fail_at:
                    raise RuntimeError("boom")
                if self.slow:
                    time.sleep(self.slow)
                self.yielded += 1
                seq.output_ids.append(10 + i)
                yield 10 + i
            seq.finish_reason = self._finish
        except GeneratorExit:  # only raised by close(): the server abandoning a sequence mid-stream
            self.closed.set()
            raise
        finally:
            self.finished.set()


class SamplingFakeRunner(FakeRunner):
    """Draws tokens with the real sampler from fixed logits, so seeded requests are checkable end to end."""

    LOGITS = torch.linspace(0, 3, 50)

    def generate(self, seq):
        self.started.set()
        gen = seq.sampling.make_generator("cpu")
        for _ in range(seq.max_tokens):
            token = sample(self.LOGITS, seq.sampling, gen)
            seq.output_ids.append(token)
            yield token
        seq.finish_reason = "length"


BODY = {"model": "m", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 8}


def sse_events(text: str) -> list[str]:
    return [line[len("data: ") :] for line in text.split("\n\n") if line.startswith("data: ")]


def test_stream_framing_and_usage():
    runner = FakeRunner()
    with TestClient(create_app(runner, scheduler="serial")) as client:
        r = client.post("/v1/chat/completions", json={**BODY, "stream": True, "temperature": 0.7, "top_p": 0.9})
    assert r.headers["content-type"].startswith("text/event-stream")
    events = sse_events(r.text)
    assert events[-1] == "[DONE]"
    chunks = [json.loads(e) for e in events[:-1]]
    assert chunks[0]["choices"][0]["delta"] == {"role": "assistant", "content": ""}
    content = [c["choices"][0]["delta"]["content"] for c in chunks[1:-2]]
    assert content == ["t10 ", "t11 ", "t12 "]
    assert chunks[-2]["choices"][0]["finish_reason"] == "stop"
    assert chunks[-1]["choices"] == []
    assert chunks[-1]["usage"] == {"prompt_tokens": 4, "completion_tokens": 3, "total_tokens": 7}
    assert runner.thread_names == ["gpu-worker"]


def test_non_stream_response():
    with TestClient(create_app(FakeRunner(n_tokens=5, finish="length"), scheduler="serial")) as client:
        r = client.post("/v1/chat/completions", json={**BODY, "max_tokens": 2})
    body = r.json()
    assert body["object"] == "chat.completion"
    assert body["choices"][0]["message"] == {"role": "assistant", "content": "t10 t11 "}
    assert body["choices"][0]["finish_reason"] == "length"
    assert body["usage"] == {"prompt_tokens": 4, "completion_tokens": 2, "total_tokens": 6}


def test_models():
    runner = FakeRunner()
    runner.model_revision = "test-revision"
    with TestClient(create_app(runner, scheduler="serial")) as client:
        assert client.get("/v1/models").json()["data"][0]["revision"] == runner.model_revision
        assert client.get("/v1/models").json()["data"][0]["id"] == "fake"


def test_requests_are_serialised():
    runner = FakeRunner()
    with TestClient(create_app(runner, scheduler="serial")) as client:
        results = []
        threads = [
            threading.Thread(target=lambda: results.append(client.post("/v1/chat/completions", json=BODY).status_code))
            for _ in range(4)
        ]
        [t.start() for t in threads]
        [t.join() for t in threads]
    assert results == [200] * 4
    assert runner.thread_names == ["gpu-worker"] * 4


def test_stream_error_mid_generate_is_reported_in_band():
    with TestClient(create_app(FakeRunner(fail_at=1), scheduler="serial")) as client:
        r = client.post("/v1/chat/completions", json={**BODY, "stream": True})
    assert r.status_code == 200
    events = sse_events(r.text)
    assert events[-1] == "[DONE]"
    err = json.loads(events[-2])
    assert err["error"]["type"] == "server_error" and err["error"]["message"] == "boom"


def test_non_stream_error_is_http_500():
    with TestClient(create_app(FakeRunner(fail_at=1), scheduler="serial")) as client:
        r = client.post("/v1/chat/completions", json=BODY)
        assert r.status_code == 500
        assert r.json()["error"] == {"message": "boom", "type": "server_error"}
        # worker survived the failure
        assert client.get("/v1/models").status_code == 200


def test_worker_survives_failed_job():
    runner = FakeRunner(fail_at=0)
    with TestClient(create_app(runner, scheduler="serial")) as client:
        assert client.post("/v1/chat/completions", json=BODY).status_code == 500
        runner.fail_at = None
        assert client.post("/v1/chat/completions", json=BODY).status_code == 200


def test_stream_disconnect_cancels_and_next_job_runs():
    runner = FakeRunner(n_tokens=1000, slow=0.01)
    with TestClient(create_app(runner, scheduler="serial")) as client:
        with client.stream("POST", "/v1/chat/completions", json={**BODY, "stream": True, "max_tokens": 1000}) as r:
            next(r.iter_lines())  # role chunk, then drop the connection
        assert runner.finished.wait(10), "worker kept generating after the client left"
        assert runner.yielded < 1000
        runner.n_tokens = 3
        assert client.post("/v1/chat/completions", json=BODY).status_code == 200


def test_non_stream_disconnect_cancels_job():
    runner = FakeRunner(n_tokens=1000, slow=0.01)
    app = create_app(runner, scheduler="serial")
    body = json.dumps({**BODY, "max_tokens": 1000}).encode()

    async def drive() -> None:
        async with app.router.lifespan_context(app):
            sent = False

            async def receive():
                nonlocal sent
                if not sent:
                    sent = True
                    return {"type": "http.request", "body": body, "more_body": False}
                if runner.started.is_set():  # is_disconnected() polls with a cancelled scope: answer without awaiting
                    return {"type": "http.disconnect"}
                await asyncio.sleep(0.01)
                return {"type": "http.request", "body": b"", "more_body": False}

            async def send(message):
                pass

            scope = {
                "type": "http", "method": "POST", "path": "/v1/chat/completions", "query_string": b"",
                "headers": [(b"content-type", b"application/json"), (b"content-length", str(len(body)).encode())],
                "http_version": "1.1", "scheme": "http", "server": ("t", 80), "client": ("t", 1), "root_path": "",
            }
            await asyncio.wait_for(app(scope, receive, send), 10)
            assert await asyncio.to_thread(runner.finished.wait, 10)
            assert runner.yielded < 1000

    asyncio.run(drive())


def test_job_cancelled_while_queued_is_skipped():
    import queue

    runner = FakeRunner()
    jobs: queue.Queue = queue.Queue()

    async def make() -> tuple[Job, Job]:
        loop = asyncio.get_running_loop()
        return Job([], 8, loop, asyncio.Queue()), Job([], 8, loop, asyncio.Queue())

    skipped, kept = asyncio.run(make())
    skipped.cancelled.set()
    jobs.put(skipped)
    jobs.put(kept)
    jobs.put(None)
    _worker(runner, jobs)  # runs inline until the None sentinel
    assert runner.thread_names == [threading.current_thread().name]  # only one job generated
    assert skipped.out.empty()


def test_empty_detok_text_yields_no_content_chunk():
    class EmptyDetok(FakeDetok):
        def feed(self, token_id):
            return "" if token_id == 11 else f"t{token_id} "

    runner = FakeRunner()
    runner.detokenizer = EmptyDetok
    with TestClient(create_app(runner, scheduler="serial")) as client:
        r = client.post("/v1/chat/completions", json={**BODY, "stream": True})
    chunks = [json.loads(e) for e in sse_events(r.text)[:-1]]
    content = [c["choices"][0]["delta"]["content"] for c in chunks[1:-2]]
    assert content == ["t10 ", "t12 "]


def test_worker_survives_closed_loop_post():
    import queue

    loop = asyncio.new_event_loop()
    dead = Job([], 8, loop, asyncio.Queue())
    loop.close()
    post(dead, ("token", 1))  # must not raise
    assert dead.cancelled.is_set()

    runner = FakeRunner()
    jobs: queue.Queue = queue.Queue()
    jobs.put(Job([], 8, loop, asyncio.Queue()))  # loop is closed: every post fails
    alive = asyncio.run(_make_job())
    jobs.put(alive)
    jobs.put(None)
    _worker(runner, jobs)
    assert len(runner.thread_names) == 2  # second job still ran
    assert alive.out.qsize() == 0  # call_soon_threadsafe never ran: loop already stopped, but no exception


async def _make_job() -> Job:
    return Job([], 8, asyncio.get_running_loop(), asyncio.Queue())


def test_sequence_defaults():
    seq = Sequence([1, 2], 5)
    assert seq.output_ids == [] and seq.finish_reason is None and not seq.cancelled.is_set()


def _text(client, **extra):
    r = client.post("/v1/chat/completions", json={**BODY, "max_tokens": 12, **extra})
    assert r.status_code == 200
    return r.json()["choices"][0]["message"]["content"]


def test_seeded_sampling_is_repeatable_through_server():
    with TestClient(create_app(SamplingFakeRunner(), scheduler="serial")) as client:
        sampled = {"temperature": 1.5, "top_p": 0.95}
        a, b = _text(client, seed=42, **sampled), _text(client, seed=42, **sampled)
        assert a == b
        assert _text(client, seed=43, **sampled) != a
        greedy = _text(client)  # no temperature: argmax, token 49 every time
        assert greedy == "t49 " * 12


@pytest.mark.parametrize(
    "extra",
    [{"temperature": 2.5}, {"temperature": -1}, {"top_p": 0}, {"top_p": 1.1}, {"max_tokens": 0}, {"max_tokens": -3}, {"seed": -1}, {"seed": 2**63}],
)
def test_invalid_sampling_fields_are_422(extra):
    runner = FakeRunner()
    with TestClient(create_app(runner, scheduler="serial")) as client:
        assert client.post("/v1/chat/completions", json={**BODY, **extra}).status_code == 422
        assert runner.thread_names == []  # never queued
        assert client.post("/v1/chat/completions", json={**BODY, "temperature": 2, "top_p": 1}).status_code == 200


def test_over_context_is_400_before_queueing():
    runner = FakeRunner()
    runner.max_context = 1000
    with TestClient(create_app(runner, scheduler="serial")) as client:
        for stream in (False, True):
            r = client.post("/v1/chat/completions", json={**BODY, "max_tokens": 997, "stream": stream})  # 4 + 997 > 1000
            assert r.status_code == 400
            err = r.json()["error"]
            assert err["type"] == "invalid_request_error" and err["code"] == "context_length_exceeded"
        assert runner.thread_names == []
        assert client.post("/v1/chat/completions", json={**BODY, "max_tokens": 996}).status_code == 200  # exactly fits


def test_encode_error_is_400_invalid_request():
    runner = FakeRunner()
    runner.encode_error = ValueError("bad template")
    with TestClient(create_app(runner, scheduler="serial")) as client:
        for stream in (False, True):
            r = client.post("/v1/chat/completions", json={**BODY, "stream": stream})
            assert r.status_code == 400
            assert r.json()["error"]["type"] == "invalid_request_error" and "bad template" in r.json()["error"]["message"]
        assert runner.thread_names == []
        runner.encode_error = None
        assert client.post("/v1/chat/completions", json={**BODY, "seed": 2**63 - 1}).status_code == 200


def test_usage_carries_timings_and_logs(caplog):
    caplog.set_level("INFO", logger="piston.server")
    with TestClient(create_app(FakeRunner(timed=True), scheduler="serial")) as client:
        usage = client.post("/v1/chat/completions", json=BODY).json()["usage"]
        assert usage["piston_prefill_ms"] == pytest.approx(500)
        assert usage["piston_decode_ms_mean"] == pytest.approx(20)
        r = client.post("/v1/chat/completions", json={**BODY, "stream": True})
        last = json.loads(sse_events(r.text)[-2])
        assert last["usage"]["piston_prefill_ms"] == pytest.approx(500)
        assert last["usage"]["total_tokens"] == 7
    line = next(r.getMessage() for r in caplog.records if r.getMessage().startswith("request done"))
    assert "prompt_tokens=4" in line and "completion_tokens=3" in line
    assert "prefill_ms=500.00" in line and "decode_step_ms_mean=20.00" in line


def test_stream_error_then_next_request_works():
    runner = FakeRunner(fail_at=1)
    with TestClient(create_app(runner, scheduler="serial")) as client:
        r = client.post("/v1/chat/completions", json={**BODY, "stream": True})
        assert "boom" in sse_events(r.text)[-2]
        runner.fail_at = None
        r = client.post("/v1/chat/completions", json={**BODY, "stream": True})
        assert sse_events(r.text)[-1] == "[DONE]" and '"finish_reason": "stop"' in r.text


def test_disconnect_closes_generator():
    runner = FakeRunner(n_tokens=1000, slow=0.01)
    with TestClient(create_app(runner, scheduler="serial")) as client:
        with client.stream("POST", "/v1/chat/completions", json={**BODY, "stream": True, "max_tokens": 900}) as r:
            next(r.iter_lines())
        assert runner.finished.wait(10)
        assert runner.closed.wait(10)  # _run_one closed the generator (real cache release: test_piston_runner)
        assert runner.last_seq.finish_reason is None  # cancelled, never finished
        runner.n_tokens = 3
        assert client.post("/v1/chat/completions", json=BODY).status_code == 200


def test_shutdown_lets_in_flight_job_finish_then_stops_worker():
    import queue

    runner = FakeRunner(n_tokens=5, slow=0.01)

    async def run() -> list[str]:
        job = await _make_job()
        jobs: queue.Queue = queue.Queue()
        jobs.put(job)
        jobs.put(None)  # shutdown arrives while the job is queued/in flight
        await asyncio.to_thread(_worker, runner, jobs)  # returns only because the sentinel was honoured
        await asyncio.sleep(0)  # let call_soon_threadsafe callbacks run
        kinds = []
        while not job.out.empty():
            kinds.append(job.out.get_nowait()[0])
        return kinds

    kinds = asyncio.run(run())
    assert kinds == ["start", "token", "token", "token", "token", "token", "done"]
    assert not runner.closed.is_set()  # ran to completion, not abandoned


# --- queue backpressure (max_queue): serial scheduler, so the cap is 1 + max_queue = 2 in-flight requests ---

def _post_in_thread(client, results, **extra):
    def go():
        results.append(client.post("/v1/chat/completions", json={**BODY, **extra}).status_code)

    t = threading.Thread(target=go)
    t.start()
    return t


def _fill_cap_then_refuse(client, runner, stream=False):
    """Two slow requests fill the cap; a third is refused with 503 + Retry-After before it is queued."""
    runner.n_tokens, runner.slow = 30, 0.05
    codes: list[int] = []
    threads = [_post_in_thread(client, codes) for _ in range(2)]
    assert runner.started.wait(10)
    time.sleep(0.3)  # let the second request reach the queue
    r = client.post("/v1/chat/completions", json={**BODY, "stream": stream})
    for t in threads:
        t.join(30)
    return r, codes


@pytest.mark.parametrize("stream", [False, True])
def test_503_with_retry_after_when_queue_full(stream):
    runner = FakeRunner()
    with TestClient(create_app(runner, scheduler="serial", max_queue=1)) as client:
        r, codes = _fill_cap_then_refuse(client, runner, stream)
        assert r.status_code == 503 and r.headers["retry-after"] == "1"
        err = r.json()["error"]
        assert err["type"] == "server_error" and err["code"] == "queue_full"
        assert codes == [200, 200]  # the refusal did not disturb the accepted ones
        assert client.post("/v1/chat/completions", json=BODY).status_code == 200  # space again


class ExplodingDetok(FakeDetok):
    def feed(self, token_id: int) -> str:
        raise RuntimeError("detok exploded")


def _scenario_done(client, runner):
    assert client.post("/v1/chat/completions", json=BODY).status_code == 200


def _scenario_error(client, runner):
    runner.fail_at = 0
    assert client.post("/v1/chat/completions", json=BODY).status_code == 500
    runner.fail_at = None


def _scenario_stream_disconnect(client, runner):
    runner.n_tokens, runner.slow = 1000, 0.01
    with client.stream("POST", "/v1/chat/completions", json={**BODY, "stream": True, "max_tokens": 1000}) as r:
        next(r.iter_lines())
    assert runner.finished.wait(10)
    runner.finished.clear()


def _scenario_handler_exception(client, runner):
    runner.detokenizer = ExplodingDetok  # raises inside the consumer of run_job, not in the worker
    assert client.post("/v1/chat/completions", json=BODY).status_code == 500
    del runner.detokenizer


@pytest.mark.parametrize(
    "scenario", [_scenario_done, _scenario_error, _scenario_stream_disconnect, _scenario_handler_exception]
)
def test_in_flight_counter_returns_to_zero(scenario):
    """A leaked count would shrink the cap: after the scenario two concurrent requests must both still be accepted."""
    runner = FakeRunner()
    with TestClient(create_app(runner, scheduler="serial", max_queue=1)) as client:
        scenario(client, runner)
        runner.n_tokens, runner.slow = 30, 0.02
        codes: list[int] = []
        threads = [_post_in_thread(client, codes) for _ in range(2)]
        for t in threads:
            t.join(30)
        assert codes == [200, 200]


def test_queue_and_prefill_limits_are_validated(monkeypatch):
    import sys

    from piston.server import main

    with pytest.raises(ValueError, match="max_queue must be >= 1"):
        create_app(FakeRunner(), scheduler="serial", max_queue=0)
    with pytest.raises(ValueError, match=">= 1"):
        create_app(FakeRunner(), max_prefill_tokens=0)
    for flag in ("--max-queue", "--max-prefill-tokens"):
        monkeypatch.setattr(sys, "argv", ["piston", flag, "0"])
        with pytest.raises(SystemExit):
            main()


def test_stream_burst_is_capped_exactly_and_counter_returns_to_zero():
    """Streams reach run_job only after the handler returns; the slot must be reserved in the handler, or the whole
    burst passes the check. Serial scheduler, max_queue=1: cap 2, so 5 simultaneous streams give 3 refusals."""
    runner = FakeRunner(n_tokens=30, slow=0.05)
    codes: list[int] = []
    with TestClient(create_app(runner, scheduler="serial", max_queue=1)) as client:
        threads = [_post_in_thread(client, codes, stream=True) for _ in range(5)]
        for t in threads:
            t.join(60)
        assert sorted(codes) == [200, 200, 503, 503, 503]
        codes.clear()
        threads = [_post_in_thread(client, codes) for _ in range(2)]  # a leaked slot would refuse one of these
        for t in threads:
            t.join(30)
        assert codes == [200, 200]


def test_stream_disconnect_sets_cancelled_without_gc():
    import gc

    runner = FakeRunner(n_tokens=1000, slow=0.01)
    gc.disable()
    try:
        with TestClient(create_app(runner, scheduler="serial")) as client:
            with client.stream("POST", "/v1/chat/completions", json={**BODY, "stream": True, "max_tokens": 1000}) as r:
                next(r.iter_lines())
            deadline = time.monotonic() + 5
            while not runner.last_seq.cancelled.is_set() and time.monotonic() < deadline:
                time.sleep(0.02)
            assert runner.last_seq.cancelled.is_set()
    finally:
        gc.enable()
