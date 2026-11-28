"""Per-generation state, shared by the runner, the server and (from Milestone 4) the scheduler."""
from __future__ import annotations

import threading
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from .sampling import SamplingParams

if TYPE_CHECKING:
    from transformers.cache_utils import DynamicCache


@dataclass
class Sequence:
    """One generation's state, owned by whoever drives the runner (the worker thread), not by the Runner.

    Keeping per-sequence state here, not on the Runner, is what lets a batching scheduler hold many at once.
    `finish_reason` stays None until the runner sets "stop" (EOS) or "length" (max_tokens); a cancelled
    sequence never gets one.
    """

    prompt_ids: list[int]
    max_tokens: int
    sampling: SamplingParams = field(default_factory=SamplingParams)
    output_ids: list[int] = field(default_factory=list)
    finish_reason: str | None = None
    cancelled: threading.Event = field(default_factory=threading.Event)
    cache: DynamicCache | None = None  # the KV cache while generating (set and cleared by the runner)
    prefill_s: float | None = None  # first pass over the prompt, incl. choosing the first token
    decode_step_s: list[float] = field(default_factory=list)  # one entry per later token
    # Continuous scheduler only: rows in the batch at each decode step, parallel to decode_step_s.
    batch_sizes: list[int] = field(default_factory=list)
    # Continuous scheduler only: wall time between consecutive token emissions (first entry: first to second token),
    # so it includes any prefill stall that decode_step_s (the forward alone) hides.
    token_gap_s: list[float] = field(default_factory=list)
