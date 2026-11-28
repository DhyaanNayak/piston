"""Runner tests: need torch, CUDA, transformers and the cached model; skipped otherwise."""
import asyncio
import json
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

from dyno.load import load_prompts  # noqa: E402
from piston.sequence import Sequence  # noqa: E402

pytestmark = pytest.mark.gpu

GOLDEN = Path(__file__).parent / "golden" / "m2_greedy.json"


@pytest.fixture(scope="module")
def runner():
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")
    from piston.runner import Runner

    return Runner()


def run_mode(runner, p, mode):
    """Run one dyno prompt greedily with the runner in `mode` ("naive" or "kv"); returns (Sequence, ids)."""
    old, runner.mode = runner.mode, mode
    try:
        seq = Sequence(runner.encode(p["messages"]), p["max_tokens"])
        ids = list(runner.generate(seq))
    finally:
        runner.mode = old
    assert ids == seq.output_ids
    return seq, ids


def run_naive(runner, p):
    return run_mode(runner, p, "naive")


def test_golden_greedy_ids(runner):
    """Regression pin of our own loop's output (written by piston.golden); not evidence of HF equivalence."""
    golden = json.loads(GOLDEN.read_text())["prompts"]
    prompts = load_prompts(None)
    assert set(golden) == {p["id"] for p in prompts}
    for p in prompts:
        _, ids = run_naive(runner, p)
        assert ids == golden[p["id"]]["ids"], p["id"]


# Largest top-2 logit gap we accept as a numerical tie. fp16 spacing is 0.0156 for logits in [16, 32), so this is
# a few ulps: a flip here comes from a different summation order, not from a bug.
NEAR_TIE = 0.0625


@pytest.fixture(scope="module")
def naive_outputs(runner):
    return {p["id"]: run_naive(runner, p) for p in load_prompts(None)}


def test_naive_loop_matches_transformers_generate_no_cache(runner, naive_outputs):
    """The correctness gate: HF greedy generate without a KV cache does the same full-sequence computation as our
    loop, so it must be token-identical on every prompt."""
    failures = compare_with_generate(runner, naive_outputs, use_cache=False)
    assert not failures, failures


def test_naive_loop_vs_cached_generate_differs_only_at_near_ties(runner, naive_outputs):
    """HF's default path uses a KV cache: different matmul shapes, different fp16 rounding. Greedy output may flip
    where the top two logits are within NEAR_TIE; anything else is a real bug."""
    failures = compare_with_generate(runner, naive_outputs, use_cache=True)
    real = [f for f in failures if f[2] > NEAR_TIE]
    assert not real, real


def compare_with_generate(runner, naive_outputs, use_cache: bool) -> list[tuple[str, int, float]]:
    """(prompt id, first diverging position, our top-2 logit margin there) for every prompt that differs."""
    failures = []
    for p in load_prompts(None):
        seq, ours = naive_outputs[p["id"]]
        prompt_ids = seq.prompt_ids
        out = runner.model.generate(
            torch.tensor([prompt_ids], device=runner.device),
            do_sample=False,
            repetition_penalty=1.0,  # the model's generation_config sets a penalty; ours is plain argmax
            max_new_tokens=p["max_tokens"],
            use_cache=use_cache,
            attention_mask=torch.ones(1, len(prompt_ids), dtype=torch.long, device=runner.device),
        )
        ref = out[0, len(prompt_ids) :].tolist()
        while ref and ref[-1] in runner.eos_ids:
            ref.pop()
        first_diff = next((i for i, (a, b) in enumerate(zip(ours, ref)) if a != b), None)
        if first_diff is None and len(ours) != len(ref):
            first_diff = min(len(ours), len(ref))
        if first_diff is not None:
            ids = torch.tensor([prompt_ids + ours[:first_diff]], device=runner.device)
            with torch.inference_mode():
                top2 = runner.model(ids).logits[0, -1].float().topk(2).values.tolist()
            failures.append((p["id"], first_diff, top2[0] - top2[1]))
    return failures


def full_decode(runner, ids):
    return runner.tokenizer.decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)


def stream_decode(runner, ids):
    detok = runner.detokenizer()
    deltas = [detok.feed(i) for i in ids]
    return deltas, "".join(deltas) + detok.flush()


@pytest.mark.parametrize("text", ["Hello, world", "你好，世界", "I love 🙂 emoji 👍🏽 ok"])
def test_incremental_detokenizer_matches_full_decode(runner, text):
    ids = runner.tokenizer.encode(text)
    deltas, joined = stream_decode(runner, ids)
    assert all("�" not in d for d in deltas)
    assert joined == text == full_decode(runner, ids)


@pytest.mark.parametrize(
    "text", ["Wait... what?! (yes) \"quoted\" it's -- a, b; c: d.\n\n  indented\t{x: [1, 2]} don't  double  space ."]
)
def test_incremental_detokenizer_punctuation(runner, text):
    ids = runner.tokenizer.encode(text)
    assert stream_decode(runner, ids)[1] == full_decode(runner, ids) == text


def test_incremental_detokenizer_matches_full_decode_on_golden_sequences(runner):
    for pid, entry in json.loads(GOLDEN.read_text())["prompts"].items():
        assert stream_decode(runner, entry["ids"])[1] == full_decode(runner, entry["ids"]), pid


def test_detokenizer_holds_back_partial_character(runner):
    ids = runner.tokenizer.encode("𒀀")  # rare character: split into byte-level tokens
    assert len(ids) >= 2
    detok = runner.detokenizer()
    assert all(detok.feed(i) == "" for i in ids[:-1])
    assert detok.feed(ids[-1]) == "𒀀"  # completes on the later token


@pytest.fixture(scope="module")
def kv_outputs(runner):
    return {p["id"]: run_mode(runner, p, "kv") for p in load_prompts(None)}


def test_default_mode_is_kv(runner):
    assert runner.mode == "kv"


def test_kv_loop_matches_transformers_generate_with_cache(runner, kv_outputs):
    """Strict gate: HF greedy generate with use_cache=True does the same maths as our cached loop."""
    failures = compare_with_generate(runner, kv_outputs, use_cache=True)
    assert not failures, failures


def test_kv_loop_vs_golden_differs_only_at_near_ties(runner, kv_outputs):
    """Cached vs uncached matmul shapes round differently in fp16, so a flip is allowed only at a near tie."""
    golden = json.loads(GOLDEN.read_text())["prompts"]
    diverged = []
    for p in load_prompts(None):
        seq, ours = kv_outputs[p["id"]]
        ref = golden[p["id"]]["ids"]
        first = next((i for i, (a, b) in enumerate(zip(ours, ref)) if a != b), None)
        if first is None and len(ours) != len(ref):
            first = min(len(ours), len(ref))
        if first is not None:
            ids = torch.tensor([seq.prompt_ids + ours[:first]], device=runner.device)
            with torch.inference_mode():
                top2 = runner.model(ids).logits[0, -1].float().topk(2).values.tolist()
            diverged.append((p["id"], first, top2[0] - top2[1]))
    print(f"\nkv vs golden: {len(diverged)} of {len(golden)} prompts diverge (id, first position, top-2 margin):")
    for d in diverged:
        print(f"  {d[0]} pos {d[1]} margin {d[2]:.4f}")
    real = [d for d in diverged if d[2] > NEAR_TIE]
    assert not real, real


def test_kv_cache_grows_one_token_per_step(runner):
    seq = Sequence(runner.encode([{"role": "user", "content": "Count to twenty."}]), 8)
    gen = runner.generate(seq)
    next(gen)  # prefill done, first token chosen
    prompt_len = len(seq.prompt_ids)
    assert seq.cache.get_seq_length() == prompt_len
    layer0 = seq.cache.layers[0]
    assert layer0.keys.shape[-2] == layer0.values.shape[-2] == prompt_len
    for k in range(1, 6):
        next(gen)
        assert seq.cache.get_seq_length() == prompt_len + k
    gen.close()
    assert seq.cache is None  # freed on close
    assert seq.prefill_s is not None and len(seq.decode_step_s) == 5


@pytest.mark.parametrize("mode", ["kv", "naive"])
def test_every_forward_keeps_only_last_position_logits(runner, mode, monkeypatch):
    """M3 finding H: without logits_to_keep=1 the prefill builds [1, prompt_len, vocab] logits (972 MiB at 3,200
    tokens). Every pass, prefill included, must return logits for one position only."""
    model = runner.model
    real = type(model).__call__
    shapes = []

    def spying(self, *a, **kw):
        out = real(self, *a, **kw)
        shapes.append(tuple(out.logits.shape))
        return out

    monkeypatch.setattr(type(model), "__call__", spying)  # undone on teardown, even if the test fails
    monkeypatch.setattr(runner, "mode", mode)
    seq = Sequence(runner.encode([{"role": "user", "content": "Write a long story about a dragon."}]), 4)
    list(runner.generate(seq))
    assert len(seq.prompt_ids) > 1 and len(shapes) >= 2
    assert all(s[1] == 1 for s in shapes), shapes


def test_sampling_through_runner_is_seeded(runner):
    from piston.sampling import SamplingParams

    def run(seed):
        seq = Sequence(runner.encode([{"role": "user", "content": "Write a long story about a dragon."}]), 24, SamplingParams(1.0, 0.9, seed))
        return list(runner.generate(seq))

    a = run(5)
    assert len(a) >= 20  # long enough that two different seeds colliding is negligible
    assert a == run(5)
    assert a != run(6)


class _Boom(RuntimeError):
    pass


def _fail_on_forward_call(runner, n):
    """Make the model's n-th forward call (0 = prefill) raise; returns a restore function."""
    model = runner.model
    calls = {"n": 0}
    real = type(model).__call__

    def patched(self, *a, **kw):
        if calls["n"] == n:
            raise _Boom("forward failed")
        calls["n"] += 1
        return real(self, *a, **kw)

    type(model).__call__ = patched
    return lambda: setattr(type(model), "__call__", real)


def _drive(runner, seen, max_tokens=40, cancel_after=None):
    """Run one request through the server's worker path (_run_one) on this thread; the Sequence it makes is
    appended to `seen` (so it is reachable even when the request raises). With cancel_after, the client
    "disconnects" (job.cancelled set) once that many tokens were produced."""
    from piston.server import Job, _run_one

    real_generate = runner.generate

    def spying(seq):
        seen.append(seq)
        for token in real_generate(seq):
            if cancel_after is not None and len(seq.output_ids) == cancel_after:
                seq.cancelled.set()
            yield token

    prompt = runner.encode([{"role": "user", "content": "Count to fifty."}])
    loop = asyncio.new_event_loop()
    runner.generate = spying  # instance attribute shadows the method; removed in finally
    try:
        _run_one(runner, Job(prompt, max_tokens, loop, asyncio.Queue()))
    finally:
        del runner.generate
        loop.close()


def _allocated(runner):
    torch.cuda.synchronize()
    return torch.cuda.memory_allocated()


def test_cache_freed_when_forward_fails_mid_decode(runner):
    before = _allocated(runner)
    seen = []
    restore = _fail_on_forward_call(runner, 3)  # prefill + 2 decode steps succeed, the 4th pass raises
    try:
        with pytest.raises(_Boom):
            _drive(runner, seen)
    finally:
        restore()
    assert len(seen[0].output_ids) == 3
    assert seen[0].cache is None
    assert _allocated(runner) - before < 1 << 20


def test_cache_freed_when_sequence_cancelled_mid_stream(runner):
    before = _allocated(runner)
    seen = []
    _drive(runner, seen, cancel_after=4)
    seq = seen[0]
    assert seq.finish_reason is None and 4 <= len(seq.output_ids) < 40  # stopped early, never finished
    assert seq.cache is None
    assert _allocated(runner) - before < 1 << 20
