"""SamplingParams validation: no torch, no model."""
import pytest

from piston.params import SamplingParams


@pytest.mark.parametrize(
    "kw", [{"temperature": -0.1}, {"temperature": 2.5}, {"top_p": 0.0}, {"top_p": 1.5}, {"top_p": -1.0}]
)
def test_invalid_params_raise(kw):
    with pytest.raises(ValueError):
        SamplingParams(**kw)
