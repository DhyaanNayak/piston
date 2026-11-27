"""Pure metric functions: no I/O."""
from __future__ import annotations

from statistics import fmean

from .client import RequestResult


def percentile(values, p: float) -> float:
    """Linear-interpolation percentile, p in [0, 100]."""
    xs = sorted(values)
    if not xs:
        raise ValueError("percentile of empty sequence")
    k = (len(xs) - 1) * p / 100
    lo = int(k)
    hi = min(lo + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)


def request_metrics(r: RequestResult) -> dict:
    if r.error or r.t_first is None or r.t_last is None:
        return {"ttft_s": None, "e2e_s": None, "stream_tok_s": None}
    n = r.output_tokens
    span = r.t_last - r.t_first
    tok_s = (n - 1) / span if n is not None and n >= 2 and span > 0 else None
    return {"ttft_s": r.t_first - r.t_send, "e2e_s": r.t_last - r.t_send, "stream_tok_s": tok_s}


def _pcts(xs: list[float]) -> dict:
    return {f"p{p}": percentile(xs, p) if xs else None for p in (50, 90, 99)}


def summarize(requests: list[RequestResult], wall_time_s: float) -> dict:
    ok = [r for r in requests if not r.error]
    ms = [request_metrics(r) for r in ok]
    ttft = [m["ttft_s"] for m in ms if m["ttft_s"] is not None]
    e2e = [m["e2e_s"] for m in ms if m["e2e_s"] is not None]
    tps = [m["stream_tok_s"] for m in ms if m["stream_tok_s"] is not None]
    total = sum(r.output_tokens or 0 for r in ok)
    srcs: dict[str, int] = {}
    for r in ok:
        srcs[r.token_count_source] = srcs.get(r.token_count_source, 0) + 1
    return {
        "n_ok": len(ok),
        "n_errors": len(requests) - len(ok),
        "total_output_tokens": total,
        "throughput_tok_s": total / wall_time_s if wall_time_s > 0 else None,
        "ttft_s": _pcts(ttft),
        "e2e_s": _pcts(e2e),
        "stream_tok_s": {"mean": fmean(tps) if tps else None, "p50": percentile(tps, 50) if tps else None},
        "token_count_sources": srcs,
    }
