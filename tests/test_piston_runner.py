"""Runner tests: need torch, CUDA, transformers and the cached model; skipped otherwise."""
import json
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

from dyno.load import load_prompts  # noqa: E402
from piston.server import Sequence  # noqa: E402

pytestmark = pytest.mark.gpu

GOLDEN = Path(__file__).parent / "golden" / "m2_greedy.json"


@pytest.fixture(scope="module")
def runner():
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")
    from piston.runner import Runner

    return Runner()


def run_naive(runner, p):
    seq = Sequence(runner.encode(p["messages"]), p["max_tokens"])
    ids = list(runner.generate(seq))
    assert ids == seq.output_ids
    return seq, ids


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
