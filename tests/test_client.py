import asyncio
import time

import pytest

import httpx

from conftest import fake_server
from dyno.client import stream_chat


def test_usage_beats_chunk_count_and_request_body():
    async def main():
        async with fake_server(n_chunks=4, tokens_per_chunk=3) as srv:
            async with httpx.AsyncClient(timeout=10) as c:
                r = await stream_chat(c, srv.base_url, "m", [{"role": "user", "content": "hi"}],
                                      max_tokens=16, t0=time.perf_counter())
            return srv, r
    srv, r = asyncio.run(main())
    assert r.error is None
    assert len(r.chunk_times) == 4
    assert r.output_tokens == 12 and r.token_count_source == "usage" and r.prompt_tokens == 7
    assert r.finish_reason == "length"
    b = srv.bodies[0]
    assert b["stream"] is True and b["stream_options"] == {"include_usage": True} and b["max_tokens"] == 16


def test_chunk_fallback():
    async def main():
        async with fake_server(n_chunks=4, usage=False) as srv:
            async with httpx.AsyncClient(timeout=10) as c:
                return await stream_chat(c, srv.base_url, "m", [], max_tokens=8, t0=time.perf_counter())
    r = asyncio.run(main())
    assert r.output_tokens == 4 and r.token_count_source == "chunks"


def test_role_only_and_empty_deltas_do_not_set_ttft():
    async def main():
        async with fake_server(n_chunks=3, delay=0.05) as srv:
            async with httpx.AsyncClient(timeout=10) as c:
                return await stream_chat(c, srv.base_url, "m", [], max_tokens=8, t0=time.perf_counter())
    r = asyncio.run(main())
    # role-only first delta arrives immediately; first content chunk follows the 50 ms delay
    assert r.t_first >= r.t_send + 0.04
    assert len(r.chunk_times) == 3  # role chunk and finish chunk not counted


def test_http_error_recorded():
    async def main():
        async with fake_server(fail=True) as srv:
            async with httpx.AsyncClient(timeout=10) as c:
                return await stream_chat(c, srv.base_url, "m", [], max_tokens=8, t0=time.perf_counter())
    r = asyncio.run(main())
    assert r.error and "500" in r.error and r.t_first is None


def one(**srv_kw):
    async def main():
        async with fake_server(**srv_kw) as srv:
            async with httpx.AsyncClient(timeout=10) as c:
                return await stream_chat(c, srv.base_url, "m", [], max_tokens=8, t0=time.perf_counter())
    return asyncio.run(main())


def test_no_done_but_finish_reason_is_ok():
    r = one(send_done=False)
    assert r.error is None and r.finish_reason == "length" and r.output_tokens == 5


def test_neither_done_nor_finish_is_error():
    r = one(send_done=False, send_finish=False)
    assert r.error and "without" in r.error


def test_zero_content_is_error():
    assert "no content" in one(n_chunks=0).error


@pytest.mark.parametrize("junk", ["[1, 2]", '{"error": {"message": "overloaded"}}', "not json",
                                  '{"usage": 5}', '{"choices": "x"}'])
def test_odd_chunks_become_error_results(junk):
    r = one(junk=junk)
    assert r.error and r.t_first is None


@pytest.mark.parametrize("kw", [dict(crlf=True), dict(coalesce=True), dict(crlf=True, coalesce=True)])
def test_crlf_and_coalesced_events_parse(kw):
    r = one(**kw)
    assert r.error is None and len(r.chunk_times) == 5 and r.output_tokens == 5 and r.finish_reason == "length"


def test_ttft_upper_bound_and_max_tokens_recorded():
    r = one(n_chunks=3, delay=0.05)
    assert 0.04 <= r.t_first - r.t_send < 1.0
    assert r.max_tokens == 8
