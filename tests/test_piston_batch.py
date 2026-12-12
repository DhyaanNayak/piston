"""Static batching tests (Milestone 4 Stage A): need torch, CUDA, transformers and the cached model."""
import json

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

from dyno.load import load_prompts  # noqa: E402
from piston.sampling import SamplingParams  # noqa: E402
from piston.sequence import Sequence  # noqa: E402
from test_piston_runner import GOLDEN, NEAR_TIE, run_mode  # noqa: E402

pytestmark = pytest.mark.gpu

BATCH_SIZES = (4, 16)
FAIL_ON_CALL = 3  # prefill + 2 decode steps succeed, the 4th forward raises
ONE_MIB = 1 << 20


@pytest.fixture(scope="module")
def runner():
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")
    from piston.runner import Runner

    return Runner()


def make_seqs(runner, prompts):
    return [Sequence(runner.encode(p["messages"]), p["max_tokens"]) for p in prompts]


def run_static(runner, seqs):
    from piston.batch import generate_static

    steps = list(generate_static(runner, seqs))
    assert all(len(s) == len(seqs) for s in steps)
    return steps


@pytest.fixture(scope="module")
def batch_outputs(runner):
    """{B: (prompts, seqs)} for the first B default prompts (mixed prompt lengths), run as one static batch."""
    out = {}
    for b in BATCH_SIZES:
        prompts = load_prompts(None)[:b]
        seqs = make_seqs(runner, prompts)
        run_static(runner, seqs)
        out[b] = (prompts, seqs)
    return out


def top2_margin(runner, prefix):
    """Top-2 logit margin after `prefix`, batch 1, no padding."""
    ids = torch.tensor([prefix], device=runner.device)
    with torch.inference_mode():
        top2 = runner.model(ids).logits[0, -1].float().topk(2).values.tolist()
    return top2[0] - top2[1]


def first_diff(ours, ref):
    i = next((i for i, (a, b) in enumerate(zip(ours, ref)) if a != b), None)
    if i is None and len(ours) != len(ref):
        i = min(len(ours), len(ref))
    return i


def truncate(ref, eos_ids, max_tokens):
    """HF output row up to (not including) its first EOS, capped at the row's own max_tokens."""
    ref = ref[:max_tokens]
    stop = next((i for i, t in enumerate(ref) if t in eos_ids), len(ref))
    return ref[:stop]


@pytest.mark.parametrize("b", BATCH_SIZES)
def test_static_batch_matches_batched_generate(runner, batch_outputs, b):
    """Strict gate: HF generate on the same left-padded batch and mask does the same maths as our batched loop."""
    from piston.batch import left_pad

    _, seqs = batch_outputs[b]
    ids, mask = left_pad([s.prompt_ids for s in seqs], runner.tokenizer.pad_token_id, runner.device)
    out = runner.model.generate(
        input_ids=ids,
        attention_mask=mask,
        do_sample=False,
        repetition_penalty=1.0,  # the model's generation_config sets a penalty; ours is plain argmax
        use_cache=True,
        max_new_tokens=max(s.max_tokens for s in seqs),
    )
    failures = []
    for i, seq in enumerate(seqs):
        ref = truncate(out[i, ids.shape[1] :].tolist(), runner.eos_ids, seq.max_tokens)
        d = first_diff(seq.output_ids, ref)
        if d is not None:
            failures.append((i, d, top2_margin(runner, seq.prompt_ids + seq.output_ids[:d])))
    print(f"\nB={b} static vs batched generate: {len(failures)} rows diverge (row, first position, top-2 margin):")
    for f in failures:
        print(f"  row {f[0]} pos {f[1]} margin {f[2]:.4f}")
    assert not failures, failures


@pytest.mark.parametrize("b", BATCH_SIZES)
def test_static_batch_vs_golden_differs_only_at_near_ties(runner, batch_outputs, b):
    golden = json.loads(GOLDEN.read_text())["prompts"]
    prompts, seqs = batch_outputs[b]
    diverged = []
    for p, seq in zip(prompts, seqs):
        d = first_diff(seq.output_ids, golden[p["id"]]["ids"])
        if d is not None:
            diverged.append((p["id"], d, top2_margin(runner, seq.prompt_ids + seq.output_ids[:d])))
    print(f"\nB={b} static vs golden: {len(diverged)} of {b} rows diverge (id, first position, top-2 margin):")
    for d in diverged:
        print(f"  {d[0]} pos {d[1]} margin {d[2]:.4f}")
    real = [d for d in diverged if d[2] > NEAR_TIE]
    assert not real, real


def test_batch_of_one_equals_serial_kv(runner):
    for p in load_prompts(None)[:4]:
        serial, ids = run_mode(runner, p, "kv")
        (seq,) = make_seqs(runner, [p])
        run_static(runner, [seq])
        assert seq.output_ids == ids, p["id"]
        assert seq.finish_reason == serial.finish_reason


def test_finished_row_yields_none_and_stops(runner):
    short = {"messages": [{"role": "user", "content": "Reply with only the word: yes"}], "max_tokens": 40}
    long_ = {"messages": [{"role": "user", "content": "Write a long story about a dragon."}], "max_tokens": 40}
    capped = {**long_, "max_tokens": 5}
    seqs = make_seqs(runner, [short, long_, capped])
    steps = run_static(runner, seqs)
    s, long_seq, c = seqs
    assert s.finish_reason == "stop" and len(s.output_ids) < 10
    assert all(step[0] is None for step in steps[len(s.output_ids) :])
    assert [step[0] for step in steps[: len(s.output_ids)]] == s.output_ids
    assert long_seq.finish_reason == "length" and len(long_seq.output_ids) == 40 and len(steps) == 40
    assert c.finish_reason == "length" and len(c.output_ids) == 5
    assert all(step[2] is None for step in steps[5:])
    assert len(s.decode_step_s) == len(s.output_ids)  # live through the step that chose EOS, not after
    assert len(long_seq.decode_step_s) == 39 and len(c.decode_step_s) == 4
    assert s.prefill_s is not None


def test_every_batched_forward_keeps_only_last_position_logits(runner, monkeypatch):
    """M3 finding H, batched paths: prefill and every decode step return logits for one position only."""
    model = runner.model
    real = type(model).__call__
    shapes = []

    def spying(self, *a, **kw):
        out = real(self, *a, **kw)
        shapes.append(tuple(out.logits.shape))
        return out

    monkeypatch.setattr(type(model), "__call__", spying)  # undone on teardown, even if the test fails
    run_static(runner, make_seqs(runner, load_prompts(None)[:4]))
    assert len(shapes) > 2
    assert all(s[0] == 4 and s[1] == 1 for s in shapes), shapes


def test_seeded_sampling_row_reproduces_in_batch(runner):
    story = [{"role": "user", "content": "Write a long story about a dragon."}]

    def run(seed):
        seqs = make_seqs(runner, load_prompts(None)[:3])
        seqs.insert(1, Sequence(runner.encode(story), 24, SamplingParams(1.0, 0.9, seed)))
        run_static(runner, seqs)
        return seqs[1].output_ids

    a = run(5)
    assert len(a) >= 20  # long enough that two different seeds colliding is negligible
    assert a == run(5)
    assert a != run(6)


class _Boom(RuntimeError):
    pass


def _allocated():
    torch.cuda.synchronize()
    return torch.cuda.memory_allocated()


def test_batch_cache_freed_when_forward_fails(runner, monkeypatch):
    model = runner.model
    real = type(model).__call__
    calls = {"n": 0}

    def failing(self, *a, **kw):
        if calls["n"] == FAIL_ON_CALL:
            raise _Boom("forward failed")
        calls["n"] += 1
        return real(self, *a, **kw)

    seqs = make_seqs(runner, load_prompts(None)[:4])
    before = _allocated()
    monkeypatch.setattr(type(model), "__call__", failing)
    with pytest.raises(_Boom):
        run_static(runner, seqs)
    monkeypatch.undo()
    assert all(len(s.output_ids) == FAIL_ON_CALL for s in seqs)
    assert all(s.finish_reason is None for s in seqs)
    assert _allocated() - before < ONE_MIB


def test_batch_cache_freed_on_close_mid_way(runner):
    from piston.batch import generate_static

    seqs = make_seqs(runner, load_prompts(None)[:4])
    before = _allocated()
    gen = generate_static(runner, seqs)
    for _ in range(5):
        next(gen)
    assert _allocated() - before > ONE_MIB  # the batch cache is live
    gen.close()
    assert _allocated() - before < ONE_MIB  # freed while `gen` is still referenced
    assert all(len(s.output_ids) == 5 and s.finish_reason is None for s in seqs)
