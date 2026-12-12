"""Static batching: many sequences share each forward pass (Milestone 4 Stage A).

Decode is memory-bound: every step reads all the weights to produce one token. A batch of B rows reads them once
and produces B tokens, so throughput rises almost B-fold until the GPU's compute becomes the limit.

Prompts have different lengths, so they are LEFT-padded to a common length: every row's newest token then sits in
the last column, which is the only position whose logits we keep. An attention mask (1 = real token, 0 = padding)
stops real tokens attending to padding, and explicit position_ids count each row's real tokens only, so a row's
rotary positions are the same as if it ran alone. The primitives here (padding, positions, one decode step,
per-row token choice) are what the continuous scheduler (Stage B) reuses.
"""
from __future__ import annotations

from collections.abc import Iterator
from typing import TYPE_CHECKING

import torch

from .runner import LOGITS_TO_KEEP
from .sampling import sample

if TYPE_CHECKING:
    from transformers.cache_utils import DynamicCache

    from .runner import Runner
    from .sequence import Sequence

NONFINITE_MESSAGE = "non-finite logits (nan or inf); this row cannot pick a token"
# Position given to padding columns. Any value works (the mask hides those columns); it only has to be a valid
# rotary index, which the raw cumsum (-1) is not.
PAD_POSITION = 1


def left_pad(prompts: list[list[int]], pad_id: int, device: str) -> tuple[torch.Tensor, torch.Tensor]:
    """(input_ids, attention_mask), both [B, max_len] long, each prompt right-aligned after pad_id padding."""
    width = max(len(p) for p in prompts)
    ids = [[pad_id] * (width - len(p)) + p for p in prompts]
    mask = [[0] * (width - len(p)) + [1] * len(p) for p in prompts]
    return torch.tensor(ids, device=device), torch.tensor(mask, device=device)


def position_ids(mask: torch.Tensor) -> torch.Tensor:
    """Each column's index among its row's real tokens (what HF generate computes from the mask)."""
    return (mask.cumsum(-1) - 1).masked_fill(mask == 0, PAD_POSITION)


def prefill_batch(
    runner: Runner, ids: torch.Tensor, mask: torch.Tensor, past: DynamicCache | None = None
) -> tuple[torch.Tensor, DynamicCache]:
    """One forward over the padded prompts; returns (last-column logits [B, vocab], cache).

    With `past` (prefix caching): the cache already holds the shared prefix's P columns for every row, `ids` is only
    the left-padded suffix [B, S], and `mask` covers [cache columns | suffix columns] = [B, P + S]. Positions come
    from the full mask and are sliced to the suffix columns, so they continue after the prefix (cached keys are
    post-RoPE at 0..P-1). `past` is extended in place and returned.
    """
    positions = position_ids(mask)[:, -ids.shape[1] :]
    extra = {} if past is None else {"cache": past}
    out = runner.model(
        ids, attention_mask=mask, position_ids=positions, use_cache=True, logits_to_keep=LOGITS_TO_KEEP, **extra
    )
    return out.logits[:, -1], out.cache


def decode_batch(
    runner: Runner, tokens: list[int], mask: torch.Tensor, cache: DynamicCache
) -> tuple[torch.Tensor, torch.Tensor]:
    """One decode step: feed each row's newest token ([B, 1]) against the cache.

    `mask` covers the cached columns; the new token adds a column of ones. Its position is the row's count of real
    tokens so far (the last column of position_ids over the extended mask). Returns (logits [B, vocab], new mask);
    the cache grows in place.
    """
    mask = torch.cat([mask, mask.new_ones(mask.shape[0], 1)], dim=-1)
    ids = torch.tensor(tokens, device=runner.device).unsqueeze(-1)
    out = runner.model(
        ids,
        attention_mask=mask,
        position_ids=position_ids(mask)[:, -1:],
        cache=cache,
        use_cache=True,
        logits_to_keep=LOGITS_TO_KEEP,
    )
    return out.logits[:, -1], mask


def choose_tokens(
    logits: torch.Tensor, seqs: list[Sequence], generators: list[torch.Generator | None]
) -> list[int | None]:
    """Next token per row from logits [B, vocab]; None for a row whose logits are not finite.

    Greedy rows: one batched argmax. Sampled rows: sampling.sample with the row's own generator, so a seed
    reproduces whatever the batch-mates. The argmax (skipped when no row is greedy) and a per-row finiteness flag
    come back in one host transfer. The flag matters: on CUDA, multinomial over a nan/inf distribution is a
    device-side assert that poisons the whole process, so a bad row must be caught before it is sampled.
    """
    flat = logits.float()
    bad = ~torch.isfinite(flat).all(-1)
    if any(s.sampling.greedy for s in seqs):
        picked, bad_rows = torch.stack([flat.argmax(-1), bad.long()]).tolist()
    else:
        picked, bad_rows = [0] * len(seqs), bad.tolist()
    tokens: list[int | None] = []
    for i, seq in enumerate(seqs):
        if bad_rows[i]:
            tokens.append(None)
        elif seq.sampling.greedy:
            tokens.append(picked[i])
        else:
            tokens.append(sample(logits[i], seq.sampling, generators[i]))
    return tokens


def generate_static(runner: Runner, seqs: list[Sequence]) -> Iterator[list[int | None]]:
    """Run a fixed batch to completion; yield one list per step, len == len(seqs).

    Entry i is row i's new token, or None if the row is finished (it hit EOS this step or earlier, or reached its
    max_tokens). A finished row keeps computing (the batch shape is fixed) and its output is discarded. Appends to
    each seq.output_ids and sets finish_reason "stop" (EOS, not appended) or "length". Timings per row: prefill_s
    is the batched prefill plus the first token choice; decode_step_s gets each later step the row was still live
    for. The batch cache is dropped in `finally`, so it is freed on normal end, error, and close().
    """
    generators = [s.sampling.make_generator(runner.device) for s in seqs]
    live = [True] * len(seqs)
    cache = mask = logits = None
    try:
        for step in range(max(s.max_tokens for s in seqs)):
            t0 = runner._now()
            with torch.inference_mode():
                if step == 0:
                    ids, mask = left_pad([s.prompt_ids for s in seqs], runner.tokenizer.pad_token_id, runner.device)
                    logits, cache = prefill_batch(runner, ids, mask)
                    del ids
                else:
                    # tokens was bound by choose_tokens on step 0; ruff cannot see the loop-carried binding
                    logits, mask = decode_batch(runner, tokens, mask, cache)  # noqa: F821
                tokens = choose_tokens(logits, seqs, generators)
                if None in tokens:  # a static batch has no way to drop one row
                    raise FloatingPointError(NONFINITE_MESSAGE)
            dt = runner._now() - t0
            emitted: list[int | None] = []
            for i, (seq, token) in enumerate(zip(seqs, tokens)):
                if not live[i]:
                    emitted.append(None)
                    continue
                if step == 0:
                    seq.prefill_s = dt
                else:
                    seq.decode_step_s.append(dt)
                if token in runner.eos_ids:
                    seq.finish_reason = "stop"
                    live[i] = False
                    emitted.append(None)
                    continue
                seq.output_ids.append(token)
                emitted.append(token)
                if len(seq.output_ids) == seq.max_tokens:
                    seq.finish_reason = "length"
                    live[i] = False
            yield emitted
            if not any(live):
                return
    finally:
        # Drop every reference to batch tensors: an exception's traceback keeps this frame (and its locals) alive.
        cache = mask = logits = None
