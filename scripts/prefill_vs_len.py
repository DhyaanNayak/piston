"""Prefill time vs prompt length, KV-cache decode step vs cache length, and the naive full pass for comparison."""
import statistics, time
import torch
from piston.runner import Runner

r = Runner()
m = r.model


def timed(fn, reps=10):
    ts = []
    for _ in range(reps):
        torch.cuda.synchronize(); t = time.perf_counter(); fn(); torch.cuda.synchronize()
        ts.append(time.perf_counter() - t)
    return statistics.median(ts) * 1e3


def prefill(n):
    ids = torch.randint(0, 1000, (1, n), device="cuda")
    with torch.inference_mode():
        return timed(lambda: m(ids, use_cache=True).logits[0, -1].argmax().item())


def decode_step(n):
    """One-token pass with n tokens already cached (cache is cropped back each time so length stays n)."""
    ids = torch.randint(0, 1000, (1, n), device="cuda")
    tok = torch.randint(0, 1000, (1, 1), device="cuda")
    with torch.inference_mode():
        cache = m(ids, use_cache=True).past_key_values
        def step():
            m(tok, cache=cache, use_cache=True).logits[0, -1].argmax().item()
            cache.crop(-1)  # drop the token just added
        step()
        return timed(step)


def naive(n):
    ids = torch.randint(0, 1000, (1, n), device="cuda")
    with torch.inference_mode():
        return timed(lambda: m(ids).logits[0, -1].argmax().item())


print(f"{'len':>6} {'prefill ms':>11} {'kv decode ms':>13} {'naive step ms':>14}")
for n in (50, 100, 200, 400, 800, 1500, 1600, 3200):
    print(f"{n:6d} {prefill(n):11.2f} {decode_step(n):13.2f} {naive(n):14.2f}")
