"""Time one full forward pass vs sequence length (naive loop's per-token cost)."""
import time, statistics, torch
from piston.runner import Runner
r = Runner()
m = r.model
for n in (1, 50, 100, 200, 400, 800, 1600, 3200):
    ids = torch.randint(0, 1000, (1, n), device="cuda")
    with torch.inference_mode():
        for _ in range(3): m(ids)
        ts = []
        for _ in range(15):
            torch.cuda.synchronize(); t = time.perf_counter(); m(ids).logits[0, -1].argmax().item(); torch.cuda.synchronize()
            ts.append(time.perf_counter() - t)
    print(f"seq {n:5d}  fwd p50 {statistics.median(ts)*1e3:7.2f} ms")
# CPU-side: how much is Python/launch? time with tiny input and check GPU kernel time via profiler-free proxy
print("attn impl:", m.config._attn_implementation)
