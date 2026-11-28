"""Replayed decode step at batch 1, 4 and 32, split into input upload, replay call and wait/read-back (M6 findings
C and D). Run with nothing else on the GPU.

Usage: .venv/bin/python scripts/graph_step_time.py
"""
import time, torch, statistics as st
from piston.runner import Runner
from piston.model import FastModel
from piston.slots import SlotEngine
r = Runner()
def sync(): torch.cuda.synchronize(); return time.perf_counter()
with torch.inference_mode():
    eng = SlotEngine(FastModel(r.model, 2048), 32, 2048); eng.warm()
    for B in (1, 4, 32):
        ids = [[1000 + i] * 50 for i in range(B)]
        lg, sm, k, v = eng.prefill(ids)
        for i in range(B): eng.load(i, k, v, i, 50)
        toks, n = sm[0].tolist(), 50
        full, up, rep, rd = [], [], [], []
        for i in range(150):
            t0 = sync()
            inputs = eng._step_in[:, :B]
            inputs.copy_(torch.tensor([toks, [n] * B])); t1 = time.perf_counter()
            g = eng._graphs[("step", B, 256)]; g[0].replay(); t2 = time.perf_counter()
            toks, bad = g[1][1][:, :B].tolist(); t3 = time.perf_counter()
            n += 1
            if i >= 20: up.append(t1 - t0); rep.append(t2 - t1); rd.append(t3 - t2); full.append(t3 - t0)
        m = lambda x: st.median(x) * 1e3
        print(f"B={B}: step {m(full):.3f} ms = upload {m(up):.3f} + replay call {m(rep):.3f} + wait/readback {m(rd):.3f}")
