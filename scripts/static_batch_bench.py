"""Static-batch throughput: fixed batches of 1, 4, 8, 16 over dyno's default prompts (Milestone 4 Stage A).

One read of the weights per decode step serves every row, so total tok/s should rise sharply with B while per-row
tok/s falls slowly. EOS is ignored by default (on a copy of the runner, production paths untouched) so every row
runs MAX_TOKENS and every B does the same work per row. Timing uses torch.cuda.synchronize (Runner._now).
"""
import argparse
import copy
import itertools
import statistics

from dyno.load import load_prompts
from piston.batch import generate_static
from piston.runner import Runner
from piston.sequence import Sequence

BATCH_SIZES = (1, 4, 8, 16)
MAX_TOKENS = 128
WARMUP_BATCH = 4

ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument("--stop-at-eos", action="store_true", help="let rows stop at EOS (default: ignore EOS)")
args = ap.parse_args()

runner = Runner()
if not args.stop_at_eos:
    runner = copy.copy(runner)  # shallow: same weights, own eos_ids
    runner.eos_ids = set()
prompts = [runner.encode(p["messages"]) for p in load_prompts(None)]


def run(b):
    seqs = [Sequence(ids, MAX_TOKENS) for ids in itertools.islice(itertools.cycle(prompts), b)]
    t0 = runner._now()
    for _ in generate_static(runner, seqs):
        pass
    return seqs, runner._now() - t0


run(WARMUP_BATCH)  # discarded: CUDA context, kernel selection, allocator warm-up
print(f"{'B':>3} {'tokens':>7} {'wall s':>7} {'total tok/s':>12} {'per-row tok/s':>14} {'prefill ms':>11} {'step med ms':>12}")
for b in BATCH_SIZES:
    seqs, wall = run(b)
    tokens = sum(len(s.output_ids) for s in seqs)
    per_row = statistics.mean(len(s.output_ids) / wall for s in seqs)
    step = statistics.median(max((s.decode_step_s for s in seqs), key=len)) * 1e3  # the longest-lived row saw every step
    print(f"{b:3d} {tokens:7d} {wall:7.2f} {tokens / wall:12.1f} {per_row:14.1f} {seqs[0].prefill_s * 1e3:11.1f} {step:12.2f}")
