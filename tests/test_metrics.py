import pytest

from dyno.client import RequestResult
from dyno.metrics import percentile, request_metrics, summarize


def req(**kw):
    d = dict(prompt_id="p", client_id=0, t_send=1.0, max_tokens=16, t_first=1.5, t_last=3.5, chunk_times=[],
             output_tokens=11, prompt_tokens=3, token_count_source="usage", finish_reason="stop", error=None)
    d.update(kw)
    return RequestResult(**d)


def test_request_metrics_formulas():
    m = request_metrics(req())
    assert m["ttft_s"] == pytest.approx(0.5)
    assert m["e2e_s"] == pytest.approx(2.5)
    assert m["stream_tok_s"] == pytest.approx(10 / 2.0)


def test_stream_tok_s_none_cases():
    assert request_metrics(req(output_tokens=1))["stream_tok_s"] is None
    assert request_metrics(req(t_last=1.5))["stream_tok_s"] is None
    assert request_metrics(req(error="x", t_first=None))["ttft_s"] is None


def test_percentile():
    assert percentile([1, 2, 3, 4], 50) == pytest.approx(2.5)
    assert percentile([1, 2, 3, 4], 0) == 1
    assert percentile([1, 2, 3, 4], 100) == 4
    assert percentile([10, 20, 30, 40, 50], 90) == pytest.approx(46.0)
    assert percentile([7], 99) == 7


def test_summarize_excludes_errors():
    rs = [req(), req(t_first=2.0, t_last=4.0, output_tokens=21), req(error="boom", t_first=None, t_last=None)]
    s = summarize(rs, wall_time_s=4.0)
    assert (s["n_ok"], s["n_errors"], s["total_output_tokens"]) == (2, 1, 32)
    assert s["throughput_tok_s"] == pytest.approx(8.0)
    assert s["ttft_s"]["p50"] == pytest.approx(0.75)  # ttfts 0.5, 1.0
    assert s["token_count_sources"] == {"usage": 2}
