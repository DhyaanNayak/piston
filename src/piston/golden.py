"""Write the golden file: greedy token ids from the naive loop for every dyno prompt.

Usage: uv run python -m piston.golden [output_path]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from dyno.load import load_prompts

from .runner import DEFAULT_MODEL, Runner
from .sequence import Sequence

GOLDEN_PATH = Path(__file__).resolve().parents[2] / "tests" / "golden" / "m2_greedy.json"


def main() -> None:
    parser = argparse.ArgumentParser(description="Write the golden file")
    parser.add_argument("path", nargs="?", type=Path, default=GOLDEN_PATH, help="output file")
    path: Path = parser.parse_args().path
    runner = Runner(DEFAULT_MODEL, mode="naive")  # the M2 reference loop
    dtype = str(runner.model.dtype).removeprefix("torch.")
    golden = {"model": DEFAULT_MODEL, "dtype": dtype, "prompts": {}}
    for p in load_prompts(None):
        seq = Sequence(runner.encode(p["messages"]), p["max_tokens"])
        ids = list(runner.generate(seq))
        golden["prompts"][p["id"]] = {"max_tokens": p["max_tokens"], "ids": ids}
        print(p["id"], len(ids), seq.finish_reason)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(golden, indent=1) + "\n")


if __name__ == "__main__":
    main()
