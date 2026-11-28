"""Sampling unit tests: CPU only, no model."""
import pytest

torch = pytest.importorskip("torch")

from piston.sampling import SamplingParams, sample, top_p_filter  # noqa: E402


def draws(logits, params, n=20):
    gen = params.make_generator("cpu")
    return [sample(logits, params, gen) for _ in range(n)]


def test_seed_is_repeatable():
    logits = torch.randn(1000)
    p = SamplingParams(temperature=1.0, seed=7)
    assert draws(logits, p) == draws(logits, p)


def test_different_seeds_differ():
    logits = torch.randn(1000)
    assert draws(logits, SamplingParams(temperature=1.0, seed=1)) != draws(logits, SamplingParams(temperature=1.0, seed=2))


@pytest.mark.parametrize("temperature", [0, None, 0.0])
def test_temperature_zero_is_argmax_without_rng(temperature):
    logits = torch.tensor([0.1, 3.0, -1.0, 2.9])
    p = SamplingParams(temperature=temperature, seed=3)
    assert p.make_generator("cpu") is None
    assert sample(logits, p, None) == 1


def test_tiny_top_p_keeps_only_argmax():
    logits = torch.randn(500)
    p = SamplingParams(temperature=1.0, top_p=1e-6, seed=0)
    assert set(draws(logits, p, n=50)) == {int(logits.argmax())}


def test_top_p_filter_on_unsorted_probs():
    # Unsorted on purpose. Descending: id3 0.4, id1 0.3, id4 0.2, id0 0.07, id2 0.03. cumulative before each:
    # 0, 0.4, 0.7, 0.9, 0.97. top_p 0.75 keeps those with mass-before < 0.75: ids 3, 1, 4 (0.9 total).
    probs = torch.tensor([0.07, 0.3, 0.03, 0.4, 0.2])
    out = top_p_filter(probs, 0.75)
    assert torch.allclose(out, torch.tensor([0.0, 0.3, 0.0, 0.4, 0.2]) / 0.9)
    assert out.sum().item() == pytest.approx(1.0)


def test_top_p_boundary_token_is_kept_and_top_always_kept():
    probs = torch.tensor([0.5, 0.3, 0.2])
    # mass before: 0, 0.5, 0.8. top_p 0.5: token 1 has mass-before 0.5, not < 0.5 -> cut.
    assert torch.allclose(top_p_filter(probs, 0.5), torch.tensor([1.0, 0.0, 0.0]))
    assert torch.allclose(top_p_filter(probs, 0.51), torch.tensor([0.5, 0.3, 0.0]) / 0.8)
    assert top_p_filter(probs, 1e-9)[0] == 1.0


def test_sampled_distribution_is_renormalised_nucleus():
    logits = torch.log(torch.tensor([0.07, 0.3, 0.03, 0.4, 0.2]))
    p = SamplingParams(temperature=1.0, top_p=0.75, seed=11)
    n = 4000
    counts = torch.bincount(torch.tensor(draws(logits, p, n=n)), minlength=5).float() / n
    assert counts[0] == 0 and counts[2] == 0  # cut tokens are never drawn
    assert torch.allclose(counts, torch.tensor([0.0, 0.3, 0.0, 0.4, 0.2]) / 0.9, atol=0.03)


def test_temperature_sharpens_and_flattens():
    logits = torch.tensor([2.0, 1.0, 0.0])
    low = draws(logits, SamplingParams(temperature=0.05, seed=0), n=200)
    assert set(low) == {0}
    high = draws(logits, SamplingParams(temperature=2.0, seed=0), n=200)
    assert len(set(high)) == 3


@pytest.mark.parametrize(
    "kw", [{"temperature": -0.1}, {"temperature": 2.5}, {"top_p": 0.0}, {"top_p": 1.5}, {"top_p": -1.0}]
)
def test_invalid_params_raise(kw):
    with pytest.raises(ValueError):
        SamplingParams(**kw)
