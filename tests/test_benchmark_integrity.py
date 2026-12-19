"""Failures must never turn into published benchmark numbers."""
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def test_incomplete_grid_has_no_summary(tmp_path):
    proc = subprocess.run([sys.executable, "scripts/m6_summary.py", str(tmp_path)],
                          cwd=ROOT, capture_output=True, text=True)
    assert proc.returncode != 0
    assert "tok/s" not in proc.stdout


@pytest.mark.parametrize("fault", ["dirty", "short", "error", "revision", "missing", "throughput"])
def test_rejects_invalid_measurements(fault):
    from scripts.m6_summary import validate_group

    files = sorted((ROOT / "results/m6/standard/piston-m6").glob("*_c01_*.json"))
    runs = [json.loads(path.read_bytes()) for path in files]
    validate_group(runs, 1, "piston-m6")
    first = runs[0]
    if fault == "dirty":
        first["git_dirty"] = True
    elif fault == "short":
        first["requests"][0]["output_tokens"] -= 1
    elif fault == "error":
        first["requests"][0]["error"] = "timeout"
    elif fault == "revision":
        first["git_commit"] = "a" * 40
    elif fault == "missing":
        runs.pop()
    else:
        first["summary"]["throughput_tok_s"] *= 2
    with pytest.raises(ValueError):
        validate_group(runs, 1, "piston-m6")
