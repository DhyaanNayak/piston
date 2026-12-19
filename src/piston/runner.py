"""Model runner: owns the weights and the generation loops (KV cache, or naive full re-run)."""
from __future__ import annotations

import threading
import time
from collections.abc import Iterator

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedTokenizerBase

from .jobs import Encoded
from .sampling import sample
from .sequence import Sequence

DEFAULT_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
DEFAULT_REVISION = "7ae557604adf67be50417f59c2c2f167def9a775"
REPLACEMENT_CHAR = "�"
MODES = ("kv", "naive")
# Only the last position's logits pick the next token. Without this the model projects EVERY prompt position onto
# the 151,936-token vocabulary: about 300 KiB per prompt token in fp16 (972 MiB peak at 3,200 tokens, more than the
# whole KV cache). HF generate passes the same value. M3 finding H.
LOGITS_TO_KEEP = 1


class IncrementalDetokenizer:
    """Turns a token stream into text deltas without re-decoding the whole output every step.

    A token can be a fragment of a multi-byte UTF-8 character, so decoding one token at a time yields garbage.
    Keep a small window: `prefix_offset:read_offset` is context already emitted (it fixes spacing and merges),
    `read_offset:` is new. Decode the window with and without the new tokens and emit the difference. A trailing
    U+FFFD means the last character is still incomplete: emit nothing and retry when a later token arrives.
    (The approach vLLM and TGI use; decode cost stays constant per token.)
    """

    def __init__(self, tokenizer: PreTrainedTokenizerBase, lock: threading.Lock) -> None:
        self._tokenizer = tokenizer
        self._lock = lock  # the Runner's tokenizer lock: HF fast tokenizers raise "Already borrowed" across threads
        self._ids: list[int] = []
        self._prefix_offset = 0
        self._read_offset = 0

    def _decode(self, ids: list[int]) -> str:
        with self._lock:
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
    """Loads the model once; `generate` produces tokens one at a time.

    mode "kv" (default): one prefill pass over the prompt, then one single-token pass per step that reuses the
    cached attention keys/values, so per-token cost stops growing with the sequence. mode "naive": re-run the whole
    sequence for every token (the Milestone 2 reference loop).
    """

    def __init__(
        self, model_id: str = DEFAULT_MODEL, device: str = "cuda", dtype: torch.dtype = torch.float16, mode: str = "kv"
    ):
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
        self.mode = mode
        self.model_id = model_id
        self.device = device
        self.model_revision = DEFAULT_REVISION if model_id == DEFAULT_MODEL else None
        self.tokenizer = AutoTokenizer.from_pretrained(model_id, revision=self.model_revision)
        self.tokenizer_lock = threading.Lock()  # encode runs on pool threads, decode on the event loop
        self.model = AutoModelForCausalLM.from_pretrained(
            model_id, dtype=dtype, revision=self.model_revision
        ).to(device)
        self.model.eval()
        self.max_context: int = self.model.config.max_position_embeddings
        eos = self.model.generation_config.eos_token_id
        if eos is None:
            eos = self.tokenizer.eos_token_id
        if eos is None:
            raise ValueError(f"{model_id}: no eos_token_id in generation_config or tokenizer")
        self.eos_ids: set[int] = set(eos if isinstance(eos, list) else [eos])

    def _render(self, messages: list[dict], add_generation_prompt: bool) -> list[int]:
        with self.tokenizer_lock:
            ids = self.tokenizer.apply_chat_template(messages, add_generation_prompt=add_generation_prompt, tokenize=True)
        return list(ids["input_ids"] if hasattr(ids, "keys") else ids)

    def encode(self, messages: list[dict]) -> list[int]:
        return self._render(messages, add_generation_prompt=True)

    def encode_with_prefix(self, messages: list[dict]) -> Encoded:
        """Prompt ids and prefix_len: prefix_len is the token length of the leading system turn when the prompt has
        more turns after it and that turn's own rendering is a strict prefix of the prompt, else 0. The prefix is
        what the scheduler may cache: it must be token-identical across requests that share the system message.
        Known limit: with no system message the template adds Qwen's default system turn, but prefix_len stays 0."""
        ids = self.encode(messages)
        if len(messages) > 1 and messages[0].get("role") == "system":
            head = self._render(messages[:1], add_generation_prompt=False)
            if len(head) < len(ids) and ids[: len(head)] == head:
                return Encoded(ids, len(head))
        return Encoded(ids)

    def detokenizer(self) -> IncrementalDetokenizer:
        return IncrementalDetokenizer(self.tokenizer, self.tokenizer_lock)

    def _now(self) -> float:
        """Wall clock after draining the GPU queue: CUDA launches are asynchronous, so time only means something
        once the device has caught up."""
        if self.device.startswith("cuda"):
            torch.cuda.synchronize()
        return time.perf_counter()

    def generate(self, seq: Sequence) -> Iterator[int]:
        """Yield token ids, appending each to seq.output_ids.

        Sets seq.finish_reason: "stop" at any EOS id (not yielded) or "length" after seq.max_tokens. All
        per-sequence state (cache, RNG, timings) lives on `seq` or in this frame, none on the Runner. Timings:
        seq.prefill_s covers the first pass plus choosing the first token; each later step is appended to
        seq.decode_step_s (the whole step: input tensor creation, forward,
        sampling, and the host read of the token id).
        """
        return self._generate_kv(seq) if self.mode == "kv" else self._generate_naive(seq)

    def _generate_kv(self, seq: Sequence) -> Iterator[int]:
        gen = seq.sampling.make_generator(self.device)
        token = -1
        try:
            for step in range(seq.max_tokens):
                t0 = self._now()
                ids = torch.tensor([seq.prompt_ids if step == 0 else [token]], device=self.device)
                with torch.inference_mode():
                    if step == 0:  # prefill: the whole prompt, builds the cache
                        out = self.model(ids, use_cache=True, logits_to_keep=LOGITS_TO_KEEP)
                        seq.cache = out.cache
                    else:  # decode: ONLY the newest token; the cache holds everything before it
                        out = self.model(ids, cache=seq.cache, use_cache=True, logits_to_keep=LOGITS_TO_KEEP)
                    token = sample(out.logits[0, -1], seq.sampling, gen)
                dt = self._now() - t0
                if step == 0:
                    seq.prefill_s = dt
                else:
                    seq.decode_step_s.append(dt)
                if token in self.eos_ids:
                    seq.finish_reason = "stop"
                    return
                seq.output_ids.append(token)
                yield token
            seq.finish_reason = "length"
        finally:
            seq.cache = None  # free the KV memory when the sequence ends, is cancelled, or fails

    def _generate_naive(self, seq: Sequence) -> Iterator[int]:
        gen = seq.sampling.make_generator(self.device)
        for step in range(seq.max_tokens):
            t0 = self._now()
            ids = torch.tensor([seq.prompt_ids + seq.output_ids], device=self.device)
            with torch.inference_mode():
                logits = self.model(ids, logits_to_keep=LOGITS_TO_KEEP).logits  # full sequence, every step
                token = sample(logits[0, -1], seq.sampling, gen)
            dt = self._now() - t0
            if step == 0:
                seq.prefill_s = dt
            else:
                seq.decode_step_s.append(dt)
            if token in self.eos_ids:
                seq.finish_reason = "stop"
                return
            seq.output_ids.append(token)
            yield token
        seq.finish_reason = "length"
