"""Server tests with a fake runner: no GPU, no model."""
import json
import asyncio
import threading
import time

import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from piston.server import Job, Sequence, _post, _worker, create_app  # noqa: E402


class FakeDetok:
    def feed(self, token_id: int) -> str:
        return f"t{token_id} "

    def flush(self) -> str:
        return ""


class FakeRunner:
    model_id = "fake"

    def __init__(self, n_tokens: int = 3, finish: str = "stop", fail_at: int | None = None, slow: float = 0.0):
        self.n_tokens = n_tokens
        self._finish = finish
        self.fail_at = fail_at  # raise before yielding this token index
        self.slow = slow  # seconds per token
        self.thread_names: list[str] = []
        self.started = threading.Event()
        self.finished = threading.Event()
        self.yielded = 0

    def encode(self, messages):
        return [1, 2, 3, 4]

    def detokenizer(self):
        return FakeDetok()

    def generate(self, seq):
        self.thread_names.append(threading.current_thread().name)
        self.started.set()
        try:
            for i in range(min(self.n_tokens, seq.max_tokens)):
                if i == self.fail_at:
                    raise RuntimeError("boom")
                if self.slow:
                    time.sleep(self.slow)
                self.yielded += 1
                yield 10 + i
            seq.finish_reason = self._finish
        finally:
            self.finished.set()


BODY = {"model": "m", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 8}


def sse_events(text: str) -> list[str]:
    return [line[len("data: ") :] for line in text.split("\n\n") if line.startswith("data: ")]


def test_stream_framing_and_usage():
    runner = FakeRunner()
    with TestClient(create_app(runner)) as client:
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
    with TestClient(create_app(FakeRunner(n_tokens=5, finish="length"))) as client:
        r = client.post("/v1/chat/completions", json={**BODY, "max_tokens": 2})
    body = r.json()
    assert body["object"] == "chat.completion"
    assert body["choices"][0]["message"] == {"role": "assistant", "content": "t10 t11 "}
    assert body["choices"][0]["finish_reason"] == "length"
    assert body["usage"] == {"prompt_tokens": 4, "completion_tokens": 2, "total_tokens": 6}


def test_models():
    with TestClient(create_app(FakeRunner())) as client:
        assert client.get("/v1/models").json()["data"][0]["id"] == "fake"


def test_requests_are_serialised():
    runner = FakeRunner()
    with TestClient(create_app(runner)) as client:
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
    with TestClient(create_app(FakeRunner(fail_at=1))) as client:
        r = client.post("/v1/chat/completions", json={**BODY, "stream": True})
    assert r.status_code == 200
    events = sse_events(r.text)
    assert events[-1] == "[DONE]"
    err = json.loads(events[-2])
    assert err["error"]["type"] == "server_error" and err["error"]["message"] == "boom"


def test_non_stream_error_is_http_500():
    with TestClient(create_app(FakeRunner(fail_at=1))) as client:
        r = client.post("/v1/chat/completions", json=BODY)
        assert r.status_code == 500
        assert r.json()["error"] == {"message": "boom", "type": "server_error"}
        # worker survived the failure
        assert client.get("/v1/models").status_code == 200


def test_worker_survives_failed_job():
    runner = FakeRunner(fail_at=0)
    with TestClient(create_app(runner)) as client:
        assert client.post("/v1/chat/completions", json=BODY).status_code == 500
        runner.fail_at = None
        assert client.post("/v1/chat/completions", json=BODY).status_code == 200


def test_stream_disconnect_cancels_and_next_job_runs():
    runner = FakeRunner(n_tokens=1000, slow=0.01)
    with TestClient(create_app(runner)) as client:
        with client.stream("POST", "/v1/chat/completions", json={**BODY, "stream": True, "max_tokens": 1000}) as r:
            next(r.iter_lines())  # role chunk, then drop the connection
        assert runner.finished.wait(10), "worker kept generating after the client left"
        assert runner.yielded < 1000
        runner.n_tokens = 3
        assert client.post("/v1/chat/completions", json=BODY).status_code == 200


def test_non_stream_disconnect_cancels_job():
    runner = FakeRunner(n_tokens=1000, slow=0.01)
    app = create_app(runner)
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
    with TestClient(create_app(runner)) as client:
        r = client.post("/v1/chat/completions", json={**BODY, "stream": True})
    chunks = [json.loads(e) for e in sse_events(r.text)[:-1]]
    content = [c["choices"][0]["delta"]["content"] for c in chunks[1:-2]]
    assert content == ["t10 ", "t12 "]


def test_worker_survives_closed_loop_post():
    import queue

    loop = asyncio.new_event_loop()
    dead = Job([], 8, loop, asyncio.Queue())
    loop.close()
    _post(dead, ("token", 1))  # must not raise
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
