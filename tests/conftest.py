"""In-process fake OpenAI-compatible SSE server (synthetic: built from the documented chunk shape)."""
from __future__ import annotations

import asyncio
import json
from contextlib import asynccontextmanager
from dataclasses import dataclass, field


@dataclass
class FakeServer:
    n_chunks: int = 5
    tokens_per_chunk: int = 1
    delay: float = 0.0
    usage: bool = True
    fail: bool = False
    crlf: bool = False
    coalesce: bool = False  # two SSE events per TCP write
    send_done: bool = True
    send_finish: bool = True
    junk: str | None = None  # raw payload sent as an extra event after the first content chunk
    healthy_first: int = 0  # fail/junk apply only to requests after the first N (priming/warm-up)
    slow_first: int = 0  # the first N requests wait slow_delay before streaming
    slow_delay: float = 0.0
    port: int = 0
    in_flight: int = 0
    max_in_flight: int = 0
    total_requests: int = 0
    bodies: list = field(default_factory=list)

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}/v1"

    async def handle(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            head = await reader.readuntil(b"\r\n\r\n")
            length = 0
            for line in head.decode().split("\r\n"):
                if line.lower().startswith("content-length:"):
                    length = int(line.split(":")[1])
            self.bodies.append(json.loads(await reader.readexactly(length)))
            idx = self.total_requests
            self.total_requests += 1
            self.in_flight += 1
            self.max_in_flight = max(self.max_in_flight, self.in_flight)
            try:
                if self.fail and idx >= self.healthy_first:
                    writer.write(
                        b"HTTP/1.1 500 Internal Server Error\r\nContent-Length: 4\r\nConnection: close\r\n\r\nboom"
                    )
                    await writer.drain()
                    return
                if idx < self.slow_first:
                    await asyncio.sleep(self.slow_delay)
                writer.write(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n")

                pending: list[bytes] = []
                eol = "\r\n" if self.crlf else "\n"

                async def flush() -> None:
                    if pending:
                        writer.write(b"".join(pending))
                        pending.clear()
                        await writer.drain()

                async def send(obj) -> None:
                    data = obj if isinstance(obj, str) else json.dumps(obj)
                    pending.append(f"data: {data}{eol}{eol}".encode())
                    if not self.coalesce or len(pending) == 2:
                        await flush()

                base = {"id": "x", "object": "chat.completion.chunk", "model": "fake"}
                await send({**base, "choices": [{"index": 0, "delta": {"role": "assistant", "content": ""}}]})
                for k in range(self.n_chunks):
                    await asyncio.sleep(self.delay)
                    delta = {"content": "tok " * self.tokens_per_chunk}
                    await send({**base, "choices": [{"index": 0, "delta": delta, "finish_reason": None}]})
                    if k == 0 and self.junk is not None and idx >= self.healthy_first:
                        await send(self.junk)
                if self.send_finish:
                    await send({**base, "choices": [{"index": 0, "delta": {}, "finish_reason": "length"}]})
                if self.usage:
                    n = self.n_chunks * self.tokens_per_chunk
                    await send({**base, "choices": [],
                                "usage": {"prompt_tokens": 7, "completion_tokens": n, "total_tokens": n + 7}})
                if self.send_done:
                    await send("[DONE]")
                await flush()
            finally:
                self.in_flight -= 1
        except (asyncio.IncompleteReadError, ConnectionError):
            pass
        finally:
            writer.close()


@asynccontextmanager
async def fake_server(**kw):
    fs = FakeServer(**kw)
    server = await asyncio.start_server(fs.handle, "127.0.0.1", 0)
    fs.port = server.sockets[0].getsockname()[1]
    try:
        yield fs
    finally:
        server.close()
        await server.wait_closed()
