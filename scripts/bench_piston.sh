#!/usr/bin/env bash
# Benchmark piston: 3 runs x concurrency 1/4/16, server restarted before every run (CLAUDE.md protocol).
# Usage: [LEVELS="1 4 16"] scripts/bench_piston.sh <log_dir> <results_dir>   e.g. LEVELS=1 scripts/bench_piston.sh /tmp/logs results/piston-m3
# One loop at a time (flock); aborts if port 8000 is busy before a level or the server dies during startup.
# Processes are tracked by the PID we started and by the port, never by matching command text (M1 finding 11, M3 finding F).
set -u
[ $# -eq 2 ] || { echo "usage: $0 <log_dir> <results_dir>"; exit 2; }
mkdir -p "$1"
exec 9>"$1/bench.lock"; flock -n 9 || { echo "another bench.sh holds the lock"; exit 1; }
cd /home/user/code/piston
up() { curl -s -o /dev/null http://127.0.0.1:8000/v1/models; }
for run in 1 2 3; do for c in ${LEVELS:-1 4 16}; do
  if up; then echo "ABORT: port 8000 busy before c$c r$run"; exit 1; fi
  .venv/bin/piston --port 8000 > "$1/server_c${c}_r${run}.log" 2>&1 &
  pid=$!
  for i in $(seq 1 120); do up && break; kill -0 $pid 2>/dev/null || break; sleep 1; done
  if ! kill -0 $pid 2>/dev/null; then echo "ABORT: server died c$c r$run"; tail -3 "$1/server_c${c}_r${run}.log"; exit 1; fi
  echo "== c$c r$run server pid $pid"
  .venv/bin/dyno run --base-url http://127.0.0.1:8000/v1 --model qwen2.5-0.5b --engine piston --concurrency $c --warmup 3 --timeout 600 --out "$2" 2>&1 | tail -3
  kill $pid; wait $pid 2>/dev/null
  while up; do sleep 1; done; sleep 3
done; done
echo BENCH DONE
