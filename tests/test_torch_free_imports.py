"""The modules the HTTP side imports at start-up must not load torch (it is in the `engine` extra only)."""
import importlib.util
import subprocess
import sys

import pytest

NO_FASTAPI = pytest.mark.skipif(importlib.util.find_spec("fastapi") is None, reason="fastapi not installed")


@pytest.mark.parametrize(
    "module",
    ["piston.params", "piston.jobs", "piston.sequence", "piston.prefix_cache", pytest.param("piston.server", marks=NO_FASTAPI)],
)
def test_module_imports_without_loading_torch(module):
    code = f"import sys, {module}; sys.exit(1 if 'torch' in sys.modules else 0)"
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=60)
    assert done.returncode == 0, done.stderr or f"importing {module} loaded torch"
