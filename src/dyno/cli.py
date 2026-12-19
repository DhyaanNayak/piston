"""dyno command line: `dyno run` and `dyno plot`."""
from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path

from .load import REQUESTS_PER_WORKER, DynoError, collect_git_info, load_prompts, prompt_file_info, run_load, write_run

DEFAULT_CONCURRENCY = "1,2,4,8,16,32"
DEFAULT_WARMUP = 3
DEFAULT_TIMEOUT = 120.0
DEFAULT_OUT_ROOT = "results"
DEFAULT_PLOT_OUT = f"{DEFAULT_OUT_ROOT}/plots"

HEADER = (
    f"{'engine':<12}{'conc':>5}{'ok':>5}{'err':>5}{'tok/s':>10}"
    f"{'ttft p50':>10}{'ttft p99':>10}{'e2e p50':>10}{'vram MiB':>10}"
)


def _f(v, fmt: str = ".2f") -> str:
    return "-" if v is None else format(v, fmt)


def _row(run: dict) -> str:
    s = run["summary"]
    return (
        f"{run['engine']:<12}{run['concurrency']:>5}{s['n_ok']:>5}{s['n_errors']:>5}"
        f"{_f(s['throughput_tok_s'], '.1f'):>10}{_f(s['ttft_s']['p50'], '.3f'):>10}"
        f"{_f(s['ttft_s']['p99'], '.3f'):>10}{_f(s['e2e_s']['p50'], '.2f'):>10}{_f(run['peak_vram_mib'], 'd'):>10}"
    )


def _warn(msg: str) -> None:
    print(f"warning: {msg}", file=sys.stderr)


def _cmd_run(a: argparse.Namespace) -> int:
    levels = [int(c) for c in a.concurrency.split(",")]
    if min(levels) < 1:
        raise ValueError("concurrency levels must be >= 1")
    if a.requests is not None and a.requests < 1:
        raise ValueError("--requests must be >= 1")
    prompts = load_prompts(a.prompts)
    warmup_prompts = load_prompts(a.warmup_prompts) if a.warmup_prompts else None
    prompt_files = {
        "prompts": prompt_file_info(a.prompts),
        "warmup_prompts": prompt_file_info(a.warmup_prompts) if a.warmup_prompts else None,
    }
    out = a.out or Path(DEFAULT_OUT_ROOT) / a.engine
    info = collect_git_info()  # once, so result files written by earlier levels cannot flip dirty
    revision = None
    if a.record_revision:
        import httpx

        response = httpx.get(f"{a.base_url.rstrip('/')}/models", timeout=10.0)
        response.raise_for_status()
        models = response.json()["data"]
        if len(models) != 1:
            raise ValueError("--record-revision requires a single-model server")
        revision = models[0].get("revision")
    failed = False
    print(HEADER)
    for i, c in enumerate(levels):
        if a.requests is not None and a.requests < REQUESTS_PER_WORKER * c:
            _warn(f"--requests {a.requests} < {REQUESTS_PER_WORKER} x concurrency {c}; tail effects dominate")
        run = asyncio.run(
            run_load(
                a.base_url, a.model, prompts, concurrency=c, num_requests=a.requests,
                max_tokens=a.max_tokens, warmup=a.warmup if i == 0 else 0, engine=a.engine,
                timeout=a.timeout, api_key=a.api_key, sample_vram=not a.no_vram, git_info=info,
                warmup_prompts=warmup_prompts, prompt_files=prompt_files,
            )
        )
        if a.record_revision:
            run["model_revision"] = revision
        write_run(run, out)
        print(_row(run), flush=True)
        n_ok, n_err = run["summary"]["n_ok"], run["summary"]["n_errors"]
        if n_err:
            _warn(f"concurrency {c}: {n_err} of {n_ok + n_err} requests failed")
        failed = failed or n_ok == 0
    return 1 if failed else 0


def _cmd_plot(a: argparse.Namespace) -> int:
    from .plot import plot_runs

    try:
        written = plot_runs(a.paths, a.output)
    except ModuleNotFoundError as e:
        if e.name and e.name.startswith("matplotlib"):
            print("matplotlib missing: install with `uv sync --extra plot`", file=sys.stderr)
            return 2
        raise
    for p in written:
        print(p)
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="dyno")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="run load levels against an endpoint")
    r.add_argument("--base-url", required=True)
    r.add_argument("--model", required=True)
    r.add_argument("--engine", required=True)
    r.add_argument("--record-revision", action="store_true", help="read the revision from a local single-model server")
    r.add_argument("--concurrency", default=DEFAULT_CONCURRENCY)
    r.add_argument("--requests", type=int, default=None, help="per level; default max(40, 4*concurrency)")
    r.add_argument("--warmup", type=int, default=DEFAULT_WARMUP)
    r.add_argument("--max-tokens", type=int, default=None)
    r.add_argument("--prompts", type=Path, default=None)
    r.add_argument("--warmup-prompts", type=Path, default=None, help="JSONL for warm-up/priming only (default: --prompts)")
    r.add_argument("--out", type=Path, default=None)
    r.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT)
    r.add_argument("--api-key", default=None)
    r.add_argument("--no-vram", action="store_true")
    r.set_defaults(fn=_cmd_run)
    p = sub.add_parser("plot", help="plot result files")
    p.add_argument("paths", nargs="+", type=Path)
    p.add_argument("-o", "--output", type=Path, default=Path(DEFAULT_PLOT_OUT))
    p.set_defaults(fn=_cmd_plot)
    a = ap.parse_args(argv)
    try:
        return a.fn(a)
    except (DynoError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
