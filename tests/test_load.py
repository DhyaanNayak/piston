import asyncio
import hashlib
import json
import subprocess
import sys
import time

import pytest

from conftest import fake_server
from dyno import DynoError, load_prompts, run_load, write_run
from dyno.cli import main

PROMPTS = [{"id": f"p{i}", "messages": [{"role": "user", "content": str(i)}], "max_tokens": 9} for i in range(3)]


def run(**kw):
    async def go():
        async with fake_server(**kw.pop("srv")) as srv:
            res = await run_load(srv.base_url, "m", PROMPTS, sample_vram=False, **kw)
            return srv, res
    return asyncio.run(go())


def test_closed_loop_concurrency_and_count():
    srv, res = run(srv=dict(delay=0.02), concurrency=4, num_requests=12)
    assert srv.max_in_flight == 4
    assert srv.total_requests == 12 + 4 and res["priming_requests"] == 4 and len(res["requests"]) == 12
    assert [r["prompt_id"] for r in res["requests"]] == [f"p{i % 3}" for i in range(12)]
    assert {r["client_id"] for r in res["requests"]} == {0, 1, 2, 3}


def test_warmup_excluded():
    srv, res = run(srv={}, concurrency=2, num_requests=5, warmup=3)
    assert srv.total_requests == 3 + 2 + 5
    assert len(res["requests"]) == 5 and res["summary"]["n_ok"] == 5 and res["warmup_requests"] == 3


def test_errors_recorded_not_fatal():
    srv, res = run(srv=dict(fail=True, healthy_first=2), concurrency=2, num_requests=4)
    s = res["summary"]
    assert (s["n_ok"], s["n_errors"], s["total_output_tokens"]) == (0, 4, 0)
    assert s["ttft_s"]["p50"] is None and all(r["error"] for r in res["requests"])


def test_max_tokens_override_and_json_roundtrip(tmp_path):
    srv, res = run(srv={}, concurrency=1, num_requests=2, max_tokens=33, engine="fake")
    assert {b["max_tokens"] for b in srv.bodies} == {33} and res["max_tokens"] == 33
    for k in ["schema_version", "engine", "model", "base_url", "concurrency", "num_requests", "warmup_requests",
              "max_tokens", "temperature", "prompts_sha256", "git_commit", "git_dirty", "started_at",
              "wall_time_s", "peak_vram_mib", "requests", "summary"]:
        assert k in res
    for k in ["n_ok", "n_errors", "total_output_tokens", "throughput_tok_s", "ttft_s", "e2e_s", "stream_tok_s",
              "token_count_sources"]:
        assert k in res["summary"]
    assert res["peak_vram_mib"] is None
    path = write_run(res, tmp_path)
    assert path.name.startswith("fake_c01_") and path.suffix == ".json"
    assert json.loads(path.read_text()) == json.loads(json.dumps(res))


def test_run_records_per_prompt_max_tokens():
    _, res = run(srv={}, concurrency=1, num_requests=1)
    assert res["max_tokens"] == 9
    mixed = PROMPTS + [{**PROMPTS[0], "id": "long", "max_tokens": 50}]
    res = asyncio.run(_run_with(mixed))
    assert res["max_tokens"] is None


async def _run_with(prompts):
    async with fake_server() as srv:
        return await run_load(srv.base_url, "m", prompts, concurrency=1, num_requests=1, sample_vram=False)


def test_packaged_prompts():
    ps = load_prompts(None)
    assert len(ps) == 20 and all(p["max_tokens"] == 128 for p in ps)
    assert len({p["id"] for p in ps}) == 20


def test_cli_run_then_plot(tmp_path, capsys):
    async def go():
        async with fake_server() as srv:
            return await asyncio.to_thread(
                main, ["run", "--base-url", srv.base_url, "--model", "m", "--engine", "fake",
                       "--concurrency", "1,2", "--requests", "4", "--warmup", "1", "--no-vram",
                       "--out", str(tmp_path / "res")])
    assert asyncio.run(go()) == 0
    assert "fake" in capsys.readouterr().out
    assert len(list((tmp_path / "res").glob("fake_c*.json"))) == 2
    assert main(["plot", str(tmp_path / "res"), "-o", str(tmp_path / "plots")]) == 0
    for n in ["throughput_vs_concurrency.png", "ttft_p50_vs_concurrency.png"]:
        assert (tmp_path / "plots" / n).stat().st_size > 0


def test_plot_keeps_two_result_sets_of_one_engine_apart(tmp_path):
    """M3: results/piston-m2 and results/piston-m3 are both engine "piston"; grouping by engine merged them."""
    from collections import Counter

    from dyno.plot import _label, collect

    for name in ("piston-m2", "piston-m3"):
        (tmp_path / name).mkdir()
        (tmp_path / name / "r.json").write_text(json.dumps({"engine": "piston", "model": "q"}))
    runs = collect([tmp_path / "piston-m2", tmp_path / "piston-m3"])
    counts = Counter({"piston": 1})
    assert {_label(r, True, counts) for r in runs} == {"piston-m2", "piston-m3"}
    assert {_label(r, False, counts) for r in runs} == {"piston"}  # one path: label stays the engine


def test_import_leaves_matplotlib_and_torch_out():
    out = subprocess.run([sys.executable, "-c",
                          "import sys, dyno; print('matplotlib' in sys.modules, 'torch' in sys.modules)"],
                         capture_output=True, text=True, check=True).stdout.split()
    assert out == ["False", "False"]


def test_warmup_excluded_from_wall_time():
    srv, res = run(srv=dict(slow_first=2, slow_delay=0.6), concurrency=1, num_requests=3, warmup=1)
    assert res["wall_time_s"] < 0.6  # priming and warm-up both slow; neither counted


def test_default_requests():
    _, res = run(srv=dict(n_chunks=1), concurrency=1, num_requests=None)
    assert res["num_requests"] == 40 and len(res["requests"]) == 40
    _, res = run(srv=dict(n_chunks=1), concurrency=12, num_requests=None)
    assert res["num_requests"] == 48


def test_junk_chunk_requests_do_not_abort_run():
    _, res = run(srv=dict(junk="[1]", healthy_first=2), concurrency=2, num_requests=4)
    assert res["summary"]["n_errors"] == 4 and len(res["requests"]) == 4


def test_fail_fast_raises_dynoerror():
    with pytest.raises(DynoError, match="500"):
        run(srv=dict(fail=True), concurrency=2, num_requests=4)
    with pytest.raises(DynoError, match="warm-up"):
        run(srv=dict(fail=True), concurrency=1, num_requests=4, warmup=1)


def test_invalid_args():
    with pytest.raises(ValueError):
        run(srv={}, concurrency=0, num_requests=4)
    with pytest.raises(ValueError):
        run(srv={}, concurrency=1, num_requests=0)


def test_bad_prompts_file_names_line(tmp_path):
    good = json.dumps(PROMPTS[0])
    f = tmp_path / "p.jsonl"
    f.write_text(good + "\n" + json.dumps({"id": "x", "messages": []}) + "\n")
    with pytest.raises(ValueError, match="line 2"):
        load_prompts(f)
    f.write_text(good + "\n\n" + json.dumps({**PROMPTS[0], "max_tokens": 0}) + "\n")
    with pytest.raises(ValueError, match="line 3"):
        load_prompts(f)


def test_cli_dead_port_returns_2(tmp_path, capsys):
    rc = main(["run", "--base-url", "http://127.0.0.1:1/v1", "--model", "m", "--engine", "x", "--concurrency", "1",
               "--warmup", "0", "--no-vram", "--out", str(tmp_path)])
    assert rc == 2 and "error:" in capsys.readouterr().err


def test_cli_warns_on_low_requests(tmp_path, capsys):
    async def go():
        async with fake_server(n_chunks=1) as srv:
            return await asyncio.to_thread(
                main, ["run", "--base-url", srv.base_url, "--model", "m", "--engine", "w", "--concurrency", "4",
                       "--requests", "4", "--warmup", "0", "--no-vram", "--out", str(tmp_path)])
    assert asyncio.run(go()) == 0
    assert "warning" in capsys.readouterr().err


WARM = [{"id": f"w{i}", "messages": [{"role": "user", "content": f"warm{i}"}], "max_tokens": 9} for i in range(2)]


def _contents(srv):
    return [b["messages"][0]["content"] for b in srv.bodies]


def test_warmup_prompts_used_only_for_warmup_and_priming():
    srv, res = run(srv={}, concurrency=2, num_requests=4, warmup=3, warmup_prompts=WARM)
    got = _contents(srv)
    assert got[:3] == ["warm0", "warm1", "warm0"]  # warm-up
    assert sorted(got[3:5]) == ["warm0", "warm1"]  # priming, one per client
    assert got[5:] == ["0", "1", "2", "0"]
    assert [r["prompt_id"] for r in res["requests"]] == ["p0", "p1", "p2", "p0"]


def test_no_warmup_prompts_reuses_measured_prompts():
    srv, res = run(srv={}, concurrency=1, num_requests=2, warmup=2)
    assert _contents(srv)[:2] == ["0", "1"] and res["prompt_files"] is None


def test_bad_warmup_prompts_file_rejected(tmp_path, capsys):
    f = tmp_path / "w.jsonl"
    f.write_text(json.dumps({"id": "x", "messages": []}) + "\n")
    rc = main(["run", "--base-url", "http://127.0.0.1:1/v1", "--model", "m", "--engine", "x",
               "--concurrency", "1", "--warmup-prompts", str(f), "--out", str(tmp_path / "o")])
    assert rc == 2 and "line 1" in capsys.readouterr().err


def test_cli_records_prompt_file_hashes(tmp_path):
    p, w = tmp_path / "p.jsonl", tmp_path / "w.jsonl"
    p.write_text(json.dumps(PROMPTS[0]) + "\n")
    w.write_text(json.dumps(WARM[0]) + "\n")

    async def go():
        async with fake_server() as srv:
            rc = await asyncio.to_thread(
                main, ["run", "--base-url", srv.base_url, "--model", "m", "--engine", "fake", "--concurrency", "1",
                       "--requests", "2", "--warmup", "1", "--no-vram", "--prompts", str(p),
                       "--warmup-prompts", str(w), "--out", str(tmp_path / "res")])
            return rc, srv
    rc, srv = asyncio.run(go())
    assert rc == 0 and _contents(srv) == ["warm0", "warm0", "0", "0"]
    (path,) = (tmp_path / "res").glob("fake_c*.json")
    pf = json.loads(path.read_text())["prompt_files"]
    assert pf["prompts"] == {"path": str(p), "sha256": hashlib.sha256(p.read_bytes()).hexdigest()}
    assert pf["warmup_prompts"] == {"path": str(w), "sha256": hashlib.sha256(w.read_bytes()).hexdigest()}


def test_cli_default_prompt_files_metadata(tmp_path):
    async def go():
        async with fake_server() as srv:
            return await asyncio.to_thread(
                main, ["run", "--base-url", srv.base_url, "--model", "m", "--engine", "fake", "--concurrency", "1",
                       "--requests", "1", "--warmup", "0", "--no-vram", "--out", str(tmp_path / "res")])
    assert asyncio.run(go()) == 0
    (path,) = (tmp_path / "res").glob("fake_c*.json")
    pf = json.loads(path.read_text())["prompt_files"]
    assert len(pf["prompts"]["sha256"]) == 64 and pf["warmup_prompts"] is None


def test_packaged_workloads_validate():
    from importlib import resources
    d = resources.files("dyno") / "workloads"
    def rows(name):
        return load_prompts(__import__("pathlib").Path(str(d / name)))
    sp, spw, sw = rows("shared_prefix.jsonl"), rows("shared_prefix_warmup.jsonl"), rows("standard_warmup.jsonl")
    assert len(sp) == 20 and len(spw) == 5 and len(sw) == 5
    assert [r["id"] for r in sp] == [f"sp{i:02d}" for i in range(1, 21)]
    system = sp[0]["messages"][0]
    assert system["role"] == "system"
    for r in sp + spw:
        assert r["messages"][0] == system and len(r["messages"]) == 2 and r["messages"][1]["role"] == "user"
        assert r["max_tokens"] == 128
    users = {r["messages"][1]["content"] for r in sp}
    assert len(users) == 20 and not users & {r["messages"][1]["content"] for r in spw}
    std = {r["messages"][0]["content"] for r in load_prompts(None)}
    assert all(len(r["messages"]) == 1 and r["messages"][0]["content"] not in std for r in sw)
