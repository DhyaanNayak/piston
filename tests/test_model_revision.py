"""No model download required."""
from unittest.mock import patch

import pytest

pytest.importorskip("torch")
pytest.importorskip("transformers")
from piston.runner import DEFAULT_MODEL, DEFAULT_REVISION, Runner  # noqa: E402


@pytest.mark.parametrize("name,revision", [(DEFAULT_MODEL, DEFAULT_REVISION), ("local-model", None)])
def test_runner_uses_same_revision_for_both_loaders(name, revision):
    with patch("piston.runner.AutoTokenizer") as tokenizer, patch("piston.runner.AutoModelForCausalLM") as model:
        runner = Runner(name, device="cpu")
    assert runner.model_revision == revision
    assert tokenizer.from_pretrained.call_args.kwargs["revision"] == revision
    assert model.from_pretrained.call_args.kwargs["revision"] == revision
