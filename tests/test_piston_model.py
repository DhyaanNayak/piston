"""FastModel tests (Milestone 6): the hand-written Qwen2 forward against the Hugging Face model and against itself.

Need torch, CUDA, transformers and the cached model. Run in inference_mode like the GPU thread does.
"""
import types

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

from dyno.load import load_prompts  # noqa: E402
from piston.model import FastModel  # noqa: E402
from test_piston_runner import NEAR_TIE, runner  # noqa: E402,F401

pytestmark = pytest.mark.gpu

# fp16 keys/values of this model reach the hundreds, so compare with a relative term as well; logits are ~10-20.
KV_TOL = dict(atol=0.25, rtol=0.02)
LOGIT_TOL = 0.25


@pytest.fixture(scope="module", autouse=True)
def _inference_mode():
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")
    with torch.inference_mode():
        yield


@pytest.fixture(scope="module")
def fast(runner):
    return FastModel(runner.model, 1024)


def ids_of(runner, i):
    return runner.encode(load_prompts(None)[i]["messages"])


def dev(runner, x):
    return torch.tensor(x, device=runner.device)


def top2(row):
    v = row.float().topk(2).values.tolist()
    return v[0] - v[1]


def same_or_near_tie(a_logits, b_logits):
    """Same argmax, or the disagreement is within fp16 rounding: the top-2 gap of either side is <= NEAR_TIE."""
    return a_logits.argmax() == b_logits.argmax() or min(top2(a_logits), top2(b_logits)) <= NEAR_TIE


# --- construction ---

def fake_hf(model_type="qwen2", hidden_act="silu", rope=None):
    cfg = types.SimpleNamespace(model_type=model_type, hidden_act=hidden_act, rope_parameters=rope)
    return types.SimpleNamespace(config=cfg)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"model_type": "llama"},
        {"hidden_act": "gelu"},
        {"rope": {"rope_type": "yarn"}},
        {"rope": {"rope_type": "linear"}},
    ],
)
def test_unsupported_architectures_are_refused_before_any_weight_is_read(kwargs):
    with pytest.raises(ValueError, match="Qwen2 .* only"):
        FastModel(fake_hf(**kwargs), 64)  # the fake has no .model: the check must come first


def test_new_cache_is_zeroed_with_the_documented_layout(fast, runner):
    cfg = runner.model.config
    k, v = fast.new_cache(3, 40)
    shape = (cfg.num_hidden_layers, 3, cfg.num_key_value_heads, 40, cfg.hidden_size // cfg.num_attention_heads)
    assert k.shape == v.shape == shape and k.dtype == v.dtype == fast.dtype
    assert not k.any() and not v.any() and k.data_ptr() != v.data_ptr()


def test_rotary_table_equals_the_hf_one(fast, runner):
    core = runner.model.model
    pos = torch.arange(300, device=runner.device)[None]
    cos, sin = core.rotary_emb(torch.zeros(1, 1, fast.hidden, dtype=fast.dtype, device=runner.device), pos)
    assert torch.equal(cos[0], fast.cos[:300]) and torch.equal(sin[0], fast.sin[:300])


# --- prefill ---

@pytest.mark.parametrize("i", [0, 3, 8])
def test_prefill_logits_match_hf(fast, runner, i):
    ids = ids_of(runner, i)
    hf = runner.model(dev(runner, [ids])).logits[0, -1]
    logits, keys, values = fast.prefill(dev(runner, [ids]), dev(runner, [len(ids) - 1]))
    assert logits.shape == (1, runner.model.config.vocab_size)
    assert (hf.float() - logits[0].float()).abs().max() < LOGIT_TOL
    assert same_or_near_tie(hf, logits[0])
    assert keys.shape[:2] == values.shape[:2] == (runner.model.config.num_hidden_layers, 1) and keys.shape[3] == len(ids)


def test_prefill_refuses_a_prompt_beyond_the_rotary_table(runner):
    small = FastModel(runner.model, 32)
    with pytest.raises(ValueError, match="exceed the rotary table"):
        small.prefill(torch.zeros((1, 33), dtype=torch.long, device=runner.device), dev(runner, [32]))
    past = tuple(t[:, 0, :, :20].clone() for t in small.new_cache(1, 20))
    with pytest.raises(ValueError, match="exceed the rotary table"):  # the prefix counts too
        small.prefill(torch.zeros((1, 13), dtype=torch.long, device=runner.device), dev(runner, [12]), past)
    small.prefill(torch.zeros((1, 32), dtype=torch.long, device=runner.device), dev(runner, [31]))  # exactly full


@pytest.mark.parametrize("i,prefix", [(0, 16), (5, 20), (9, 30)])
def test_prefill_from_a_past_equals_the_full_prefill(fast, runner, i, prefix):
    ids = ids_of(runner, i)
    full_logits, fk, fv = fast.prefill(dev(runner, [ids]), dev(runner, [len(ids) - 1]))
    past = (fk[:, 0, :, :prefix].clone(), fv[:, 0, :, :prefix].clone())
    suffix = dev(runner, [ids[prefix:]])
    logits, k, v = fast.prefill(suffix, dev(runner, [len(ids) - prefix - 1]), past)
    n = len(ids)
    assert k.shape[3] == v.shape[3] == n
    assert same_or_near_tie(full_logits[0], logits[0])
    assert (full_logits[0].float() - logits[0].float()).abs().max() < LOGIT_TOL
    # the returned cache starts with an exact copy of the prefix ...
    assert torch.equal(k[:, 0, :, :prefix], past[0]) and torch.equal(v[:, 0, :, :prefix], past[1])
    assert k.data_ptr() != past[0].data_ptr()  # ... a copy, not the store's tensor
    # ... and the suffix columns are the full prefill's, up to rounding
    assert torch.allclose(k[:, 0, :, prefix:n].float(), fk[:, 0, :, prefix:n].float(), **KV_TOL)
    assert torch.allclose(v[:, 0, :, prefix:n].float(), fv[:, 0, :, prefix:n].float(), **KV_TOL)


def test_prefill_from_a_past_does_not_modify_it(fast, runner):
    ids = ids_of(runner, 2)
    _, fk, fv = fast.prefill(dev(runner, [ids]), dev(runner, [len(ids) - 1]))
    past = (fk[:, 0, :, :18].clone(), fv[:, 0, :, :18].clone())
    snapshot = (past[0].clone(), past[1].clone())
    fast.prefill(dev(runner, [ids[18:], ids[18:]]), dev(runner, [len(ids) - 19] * 2), past)  # two rows from one past
    assert torch.equal(past[0], snapshot[0]) and torch.equal(past[1], snapshot[1])


def test_right_padded_group_prefill_equals_each_prompt_alone(fast, runner):
    """Causal attention keeps a row's real tokens from seeing the padding after them: no mask needed."""
    prompts = [ids_of(runner, i) for i in (0, 1, 2, 3)]
    prompts = [p[: n] for p, n in zip(prompts, (21, 47, 33, 40))]  # unequal lengths
    S = max(map(len, prompts))
    batch = dev(runner, [p + [7] * (S - len(p)) for p in prompts])  # junk padding token
    last = dev(runner, [len(p) - 1 for p in prompts])
    logits, keys, values = fast.prefill(batch, last)
    assert logits.shape[0] == 4 and keys.shape[1] == 4 and keys.shape[3] == S
    for r, p in enumerate(prompts):
        alone, ak, av = fast.prefill(dev(runner, [p]), dev(runner, [len(p) - 1]))
        n = len(p)
        assert same_or_near_tie(alone[0], logits[r]), r
        assert (alone[0].float() - logits[r].float()).abs().max() < LOGIT_TOL
        assert torch.allclose(keys[:, r, :, :n].float(), ak[:, 0, :, :n].float(), **KV_TOL)
        assert torch.allclose(values[:, r, :, :n].float(), av[:, 0, :, :n].float(), **KV_TOL)


def test_padding_content_does_not_change_a_rows_real_columns(fast, runner):
    p, q = ids_of(runner, 0)[:20], ids_of(runner, 1)[:45]
    out = []
    for pad in (0, 12345):
        batch = dev(runner, [p + [pad] * (len(q) - len(p)), q])
        out.append(fast.prefill(batch, dev(runner, [len(p) - 1, len(q) - 1])))
    assert torch.equal(out[0][0][0], out[1][0][0])  # logits of the short row
    assert torch.equal(out[0][1][:, 0, :, : len(p)], out[1][1][:, 0, :, : len(p)])


# --- decode_step ---

def prefilled(fast, runner, rows, tokens=1024):
    """A cache with the given prompts loaded in rows 0.., plus each row's first generated token."""
    k, v = fast.new_cache(len(rows), tokens)
    firsts = []
    for r, p in enumerate(rows):
        logits, pk, pv = fast.prefill(dev(runner, [p]), dev(runner, [len(p) - 1]))
        k[:, r, :, : len(p)], v[:, r, :, : len(p)] = pk[:, 0], pv[:, 0]
        firsts.append(logits[0].argmax().item())
    return k, v, firsts


def test_decode_step_agrees_with_prefill_of_one_token_longer(fast, runner):
    """Internal consistency: logits after feeding token t at position n equal prefill(prompt + [t])'s last logits."""
    rows = [ids_of(runner, i) for i in (0, 4, 6)]
    k, v, firsts = prefilled(fast, runner, rows)
    logits = fast.decode_step(dev(runner, firsts), dev(runner, [len(p) for p in rows]), k, v, 256)
    for r, (p, t) in enumerate(zip(rows, firsts)):
        ref, _, _ = fast.prefill(dev(runner, [p + [t]]), dev(runner, [len(p)]))
        assert same_or_near_tie(ref[0], logits[r]), r
        assert (ref[0].float() - logits[r].float()).abs().max() < LOGIT_TOL


def test_decode_step_writes_only_its_own_column_of_its_own_rows(fast, runner):
    rows = [ids_of(runner, i) for i in (1, 2)]
    k, v, firsts = prefilled(fast, runner, rows + [ids_of(runner, 3)])  # row 2 is not part of the batch below
    k0, v0 = k.clone(), v.clone()
    pos = [len(p) for p in rows]
    fast.decode_step(dev(runner, firsts[:2]), dev(runner, pos), k, v, 256)
    changed_k = (k != k0).any(dim=(0, 2, 4))  # [rows, tokens]
    assert changed_k[0].nonzero().flatten().tolist() == [pos[0]]
    assert changed_k[1].nonzero().flatten().tolist() == [pos[1]]
    assert not changed_k[2].any()
    assert torch.equal(v[:, 2], v0[:, 2])
    assert (v != v0).any(dim=(0, 2, 4))[:2].sum() == 2  # exactly one new value column per row


def test_columns_beyond_a_rows_position_have_no_influence(fast, runner):
    """Masked columns get weight exactly 0: finite junk there changes nothing, bit for bit."""
    rows = [ids_of(runner, 0), ids_of(runner, 5)]
    pos = dev(runner, [len(p) for p in rows])
    outs = []
    for junk in (0.0, 300.0):
        k, v, firsts = prefilled(fast, runner, rows)
        for r, p in enumerate(rows):
            k[:, r, :, len(p) + 1 :] = junk
            v[:, r, :, len(p) + 1 :] = -junk
        outs.append(fast.decode_step(dev(runner, firsts), pos, k, v, 256))
    assert torch.equal(outs[0], outs[1])


def test_nan_beyond_a_rows_position_poisons_only_that_row(fast, runner):
    """The hazard FastModel.new_cache documents: 0 x NaN is NaN, so a stale NaN inside the window breaks the row that
    reads past it, and only that row."""
    rows = [ids_of(runner, 0), ids_of(runner, 5)]
    pos = dev(runner, [len(p) for p in rows])
    k, v, firsts = prefilled(fast, runner, rows)
    clean = fast.decode_step(dev(runner, firsts), pos, k, v, 256)
    k, v, firsts = prefilled(fast, runner, rows)
    v[:, 1, :, len(rows[1]) + 5] = float("nan")
    dirty = fast.decode_step(dev(runner, firsts), pos, k, v, 256)
    assert torch.isfinite(dirty[0]).all() and torch.equal(dirty[0], clean[0])
    assert not torch.isfinite(dirty[1]).all()
    k, v, firsts = prefilled(fast, runner, rows)
    k[:, 1, :, len(rows[1]) + 5] = float("nan")  # NaN keys only score NaN, and the mask replaces masked scores
    assert torch.isfinite(fast.decode_step(dev(runner, firsts), pos, k, v, 256)).all()


@pytest.mark.parametrize("window", [256, 512, 1024])
def test_attention_window_does_not_change_the_result_beyond_rounding(fast, runner, window):
    rows = [ids_of(runner, i) for i in (0, 9)]
    pos = dev(runner, [len(p) for p in rows])
    k, v, firsts = prefilled(fast, runner, rows)
    ref = fast.decode_step(dev(runner, firsts), pos, k, v, 256)
    k, v, firsts = prefilled(fast, runner, rows)
    got = fast.decode_step(dev(runner, firsts), pos, k, v, window)
    for r in range(2):
        assert same_or_near_tie(ref[r], got[r])
        assert (ref[r].float() - got[r].float()).abs().max() < LOGIT_TOL


def test_row_alone_and_in_a_batch_agree_within_rounding(fast, runner):
    rows = [ids_of(runner, i) for i in (0, 1, 2, 3, 4)]
    k, v, firsts = prefilled(fast, runner, rows)
    pos = [len(p) for p in rows]
    batch = fast.decode_step(dev(runner, firsts), dev(runner, pos), k, v, 256)
    for r in range(5):
        ka, va, fa = prefilled(fast, runner, [rows[r]])
        alone = fast.decode_step(dev(runner, fa), dev(runner, [pos[r]]), ka, va, 256)
        assert same_or_near_tie(alone[0], batch[r]), r
        assert (alone[0].float() - batch[r].float()).abs().max() < LOGIT_TOL


def test_greedy_continuation_matches_hf_generate_within_near_ties(fast, runner):
    """30 greedy tokens from decode_step, against HF's own greedy continuation: first difference (if any) is a tie."""
    from piston.sequence import Sequence

    ids = ids_of(runner, 7)
    ref = list(runner.generate(Sequence(ids, 30)))
    k, v, firsts = prefilled(fast, runner, [ids])
    out, pos = [firsts[0]], len(ids)
    margins = [None]
    while len(out) < len(ref):
        logits = fast.decode_step(dev(runner, [out[-1]]), dev(runner, [pos]), k, v, 256)
        out.append(logits[0].argmax().item())
        margins.append(top2(logits[0]))
        pos += 1
    d = next((i for i, (a, b) in enumerate(zip(out, ref)) if a != b), None)
    assert d is None or (margins[d] is not None and margins[d] <= NEAR_TIE), (d, margins[d] if d is not None else None)
