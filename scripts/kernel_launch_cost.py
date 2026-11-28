"""CPU cost of issuing one GPU operation, with and without a kernel launch (M6 finding A).

Usage: .venv/bin/python scripts/kernel_launch_cost.py
"""
import time, torch
def bench(name, fn, n=5000):
    for _ in range(200): fn()
    torch.cuda.synchronize(); t=time.perf_counter()
    for _ in range(n): fn()
    t1=time.perf_counter(); torch.cuda.synchronize(); t2=time.perf_counter()
    print(f"{name:42s} issue {1e6*(t1-t)/n:6.2f} us/op   drained {1e6*(t2-t)/n:6.2f} us/op")
with torch.inference_mode():
    x=torch.zeros(8,device='cuda',dtype=torch.float16); c=torch.zeros(8)
    big=torch.zeros(1,896,device='cuda',dtype=torch.float16); w=torch.zeros(896,896,device='cuda',dtype=torch.float16)
    bench("cpu add_ (8 elems, no GPU)", lambda: c.add_(1))
    bench("gpu view (no kernel launch)", lambda: x.view(2,4))
    bench("gpu add_ (8 elems, 1 launch)", lambda: x.add_(1))
    bench("gpu add out-of-place (alloc + launch)", lambda: x+1)
    bench("gpu linear 896x896 B=1 (addmm)", lambda: torch.nn.functional.linear(big,w))
    bench("gpu x.float() cast", lambda: big.float())
