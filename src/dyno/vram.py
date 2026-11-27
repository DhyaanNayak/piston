"""Peak GPU memory sampler backed by `nvidia-smi -l 1`."""
from __future__ import annotations

import shutil
import subprocess
import threading

CMD = ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits", "-l", "1"]
STOP_TIMEOUT_S = 5


class VramSampler:
    """Context manager; `peak_mib` is None if nvidia-smi is absent or produced no samples."""

    def __init__(self) -> None:
        self.peak_mib: int | None = None
        self._proc: subprocess.Popen | None = None
        self._thread: threading.Thread | None = None

    def _read(self, proc: subprocess.Popen) -> None:
        for line in proc.stdout:
            try:
                used = max(int(v) for v in line.split() if v.isdigit())
            except ValueError:
                continue  # blank or non-numeric line
            self.peak_mib = used if self.peak_mib is None else max(self.peak_mib, used)

    def __enter__(self) -> "VramSampler":
        if shutil.which("nvidia-smi"):
            self._proc = subprocess.Popen(CMD, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
            self._thread = threading.Thread(target=self._read, args=(self._proc,), daemon=True)
            self._thread.start()
        return self

    def __exit__(self, *exc) -> None:
        proc = self._proc
        if proc is None:
            return
        proc.terminate()
        try:
            proc.wait(timeout=STOP_TIMEOUT_S)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
        self._thread.join(timeout=STOP_TIMEOUT_S)
        proc.stdout.close()
