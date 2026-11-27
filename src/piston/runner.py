"""Model runner: owns the weights and the naive (no KV cache) greedy generation loop."""
from __future__ import annotations

from collections.abc import Iterator
from typing import TYPE_CHECKING

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedTokenizerBase

if TYPE_CHECKING:
    from .server import Sequence

DEFAULT_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
REPLACEMENT_CHAR = "�"


class IncrementalDetokenizer:
    """Turns a token stream into text deltas without re-decoding the whole output every step.

    A token can be a fragment of a multi-byte UTF-8 character, so decoding one token at a time yields garbage.
    Keep a small window: `prefix_offset:read_offset` is context already emitted (it fixes spacing and merges),
    `read_offset:` is new. Decode the window with and without the new tokens and emit the difference. A trailing
    U+FFFD means the last character is still incomplete: emit nothing and retry when a later token arrives.
    (The approach vLLM and TGI use; decode cost stays constant per token.)
    """

    def __init__(self, tokenizer: PreTrainedTokenizerBase) -> None:
        self._tokenizer = tokenizer
        self._ids: list[int] = []
        self._prefix_offset = 0
        self._read_offset = 0

    def _decode(self, ids: list[int]) -> str:
        return self._tokenizer.decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)

    def _delta(self, *, final: bool) -> str:
        prefix_text = self._decode(self._ids[self._prefix_offset : self._read_offset])
        new_text = self._decode(self._ids[self._prefix_offset :])
        if len(new_text) <= len(prefix_text) or (new_text.endswith(REPLACEMENT_CHAR) and not final):
            return ""
        self._prefix_offset = self._read_offset
        self._read_offset = len(self._ids)
        return new_text[len(prefix_text) :]

    def feed(self, token_id: int) -> str:
        self._ids.append(token_id)
        return self._delta(final=False)

    def flush(self) -> str:
        """Emit whatever is held back (a genuinely invalid trailing sequence) once the stream has ended."""
        return self._delta(final=True)


class Runner:
    """Loads the model once; `generate` re-runs the whole sequence for every new token (no KV cache), greedy."""

    def __init__(self, model_id: str = DEFAULT_MODEL, device: str = "cuda", dtype: torch.dtype = torch.float16):
        self.model_id = model_id
        self.device = device
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        self.model = AutoModelForCausalLM.from_pretrained(model_id, dtype=dtype).to(device)
        self.model.eval()
        eos = self.model.generation_config.eos_token_id
        if eos is None:
            eos = self.tokenizer.eos_token_id
        if eos is None:
            raise ValueError(f"{model_id}: no eos_token_id in generation_config or tokenizer")
        self.eos_ids: set[int] = set(eos if isinstance(eos, list) else [eos])

    def encode(self, messages: list[dict]) -> list[int]:
        ids = self.tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=True)
        return list(ids["input_ids"] if hasattr(ids, "keys") else ids)

    def detokenizer(self) -> IncrementalDetokenizer:
        return IncrementalDetokenizer(self.tokenizer)

    def generate(self, seq: Sequence) -> Iterator[int]:
        """Yield greedy token ids, appending each to seq.output_ids.

        Sets seq.finish_reason: "stop" at any EOS id (not yielded) or "length" after seq.max_tokens. All
        per-sequence state lives on `seq`, none on the Runner.
        """
        ids = torch.tensor([seq.prompt_ids], device=self.device)
        for _ in range(seq.max_tokens):
            with torch.inference_mode():
                logits = self.model(ids).logits  # full sequence, every step
            next_id = logits[0, -1].argmax()
            token = int(next_id.item())
            if token in self.eos_ids:
                seq.finish_reason = "stop"
                return
            ids = torch.cat([ids, next_id.view(1, 1)], dim=1)
            seq.output_ids.append(token)
            yield token
        seq.finish_reason = "length"
