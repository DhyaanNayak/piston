# Measurements

Every memory and latency figure used in this project, measured on this machine. One row per measurement.

| Date | What | Value | Command | Model / precision | Notes |
|------|------|-------|---------|-------------------|-------|
| 2026-11-27 | Idle VRAM baseline (desktop + WSL, no engine running) | 747 MiB used, 7064 MiB free of 8151 MiB | `nvidia-smi --query-gpu=memory.used,memory.free,memory.total --format=csv` | none | torch.cuda.mem_get_info: 6.78 / 7.96 GiB free/total |
