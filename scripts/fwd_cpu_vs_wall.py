"""CPU time to issue one forward pass vs wall time incl. sync, seq 100. If they match, the pass is CPU-bound.

torch.profiler CUDA columns read 0 under WSL2 (CUPTI); only the timing lines are trusted."""
import time, torch
from torch.profiler import profile, ProfilerActivity
from piston.runner import Runner
m = Runner().model
ids = torch.randint(0, 1000, (1, 100), device="cuda")
with torch.inference_mode():
    for _ in range(5): m(ids)
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as p:
        for _ in range(10): m(ids)
        torch.cuda.synchronize()
ev = p.key_averages()
gpu_us = sum(e.self_device_time_total for e in ev) / 10
launches = sum(e.count for e in ev if e.key in ("cudaLaunchKernel", "cuLaunchKernel", "cudaLaunchKernelExC")) / 10
print(f"GPU busy per pass: {gpu_us/1e3:.2f} ms; kernel launches per pass: {launches:.0f}")
with torch.inference_mode():
    torch.cuda.synchronize(); t=time.perf_counter()
    for _ in range(20): m(ids)
    t_cpu=(time.perf_counter()-t)/20; torch.cuda.synchronize(); t_all=(time.perf_counter()-t)/20
print(f"CPU issue time per pass {t_cpu*1e3:.2f} ms, wall per pass {t_all*1e3:.2f} ms")
