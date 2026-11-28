"""Next-token selection: greedy, temperature and top-p (nucleus) sampling.

The model produces logits (one score per vocabulary token). Greedy takes the largest. Sampling turns them into a
probability distribution and draws from it: temperature rescales the logits first (low = peaked, high = flat), and
top-p then drops the unlikely tail so a rare junk token cannot be drawn.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch


TEMPERATURE_MAX = 2.0  # accepted range is [0, TEMPERATURE_MAX]
TOP_P_MAX = 1.0  # accepted range is (0, TOP_P_MAX]; TOP_P_MAX means no cut
SEED_LIMIT = 2**63  # accepted seeds are [0, SEED_LIMIT): torch.Generator.manual_seed takes a signed 64-bit value


@dataclass(frozen=True)
class SamplingParams:
    """temperature None or 0 means greedy (argmax, no randomness). top_p None or 1.0 means no cut."""

    temperature: float | None = None
    top_p: float | None = None
    seed: int | None = None

    def __post_init__(self) -> None:
        if self.temperature is not None and not 0.0 <= self.temperature <= TEMPERATURE_MAX:
            raise ValueError(f"temperature must be in [0, {TEMPERATURE_MAX}], got {self.temperature}")
        if self.top_p is not None and not 0.0 < self.top_p <= TOP_P_MAX:
            raise ValueError(f"top_p must be in (0, {TOP_P_MAX}], got {self.top_p}")

    @property
    def greedy(self) -> bool:
        return not self.temperature

    def make_generator(self, device: str | torch.device) -> torch.Generator | None:
        """One RNG per sequence (never shared), so a seed reproduces a sequence regardless of other requests.
        None for greedy. An unset seed draws a fresh random one."""
        if self.greedy:
            return None
        gen = torch.Generator(device=device)
        if self.seed is None:
            gen.seed()
        else:
            gen.manual_seed(self.seed)
        return gen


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
