"""The hand-off between the HTTP side and the GPU thread: a Job and the events posted back on it.

Torch-free on purpose: the server imports it at module level, and both GPU loops (server's serial worker and
piston.scheduler) post through it, so neither loop depends on the other's module.
"""
from __future__ import annotations

import asyncio
import threading
from dataclasses import dataclass, field

from .sampling import SamplingParams


@dataclass
class Encoded:
    """A rendered prompt and the length of its cacheable leading system turn (0 = none)."""

    ids: list[int]
    prefix_len: int = 0


@dataclass
class Job:
    prompt_ids: list[int]
    max_tokens: int
    loop: asyncio.AbstractEventLoop
    # items: ("start", prompt_len) | ("token", id) | ("timing", (prefill_s, decode_step_s)) | ("done", finish_reason)
    #        | ("error", exception)
    out: asyncio.Queue
    sampling: SamplingParams = field(default_factory=SamplingParams)
    cancelled: threading.Event = field(default_factory=threading.Event)
    prefix_len: int = 0  # leading prompt tokens (the system turn) the scheduler may serve from its prefix cache; 0 = none


def post(job: Job, event: tuple[str, object]) -> None:
    """Hand an event to the request's event loop. A closed loop means the server is shutting down: cancel."""
    try:
        job.loop.call_soon_threadsafe(job.out.put_nowait, event)
    except RuntimeError:  # "Event loop is closed": nobody is listening any more
        job.cancelled.set()
