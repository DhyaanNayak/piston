"""Request sampling parameters and their accepted ranges.

Torch-free on purpose: piston.jobs, piston.sequence and the server import SamplingParams at module level, and none
of them should load torch for it. piston.sampling re-exports everything here, and holds the torch code that uses it.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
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
        None for greedy. An unset seed draws a fresh random one. Called once per sequence, so the import here
        costs nothing on the decode path."""
        if self.greedy:
            return None
        import torch

        gen = torch.Generator(device=device)
        if self.seed is None:
            gen.seed()
        else:
            gen.manual_seed(self.seed)
        return gen
