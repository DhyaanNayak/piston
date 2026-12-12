"""Next-token selection: greedy, temperature and top-p (nucleus) sampling.

The model produces logits (one score per vocabulary token). Greedy takes the largest. Sampling turns them into a
probability distribution and draws from it: temperature rescales the logits first (low = peaked, high = flat), and
top-p then drops the unlikely tail so a rare junk token cannot be drawn.
"""
from __future__ import annotations

import torch

from .params import SEED_LIMIT, TEMPERATURE_MAX, TOP_P_MAX, SamplingParams

__all__ = ["SEED_LIMIT", "TEMPERATURE_MAX", "TOP_P_MAX", "SamplingParams", "sample", "top_p_filter"]


def top_p_filter(probs: torch.Tensor, top_p: float) -> torch.Tensor:
    """Nucleus filter on a 1-D distribution in vocabulary order; returns a renormalised distribution, same order.

    Sort descending, take the cumulative sum, and keep a token while the probability mass *before* it is still
    below top_p (so the token that crosses the threshold stays, and the top token always stays). The cut is made
    in sorted order, then scattered back to the original token ids.
    """
    sorted_probs, order = probs.sort(descending=True)
    mass_before = sorted_probs.cumsum(0) - sorted_probs
    kept = sorted_probs * (mass_before < top_p)
    out = torch.zeros_like(probs)
    out[order] = kept / kept.sum()
    return out


def sample(logits: torch.Tensor, params: SamplingParams, generator: torch.Generator | None) -> int:
    """Pick the next token id from 1-D logits. Computed in fp32 (fp16 softmax over 150k tokens loses mass)."""
    logits = logits.float()
    if params.greedy:
        return int(logits.argmax().item())
    probs = torch.softmax(logits / params.temperature, dim=-1)
    if params.top_p is not None and params.top_p < TOP_P_MAX:
        probs = top_p_filter(probs, params.top_p)
    return int(torch.multinomial(probs, 1, generator=generator).item())
