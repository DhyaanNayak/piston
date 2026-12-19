#!/usr/bin/env bash
# Benchmark one engine: RUNS x LEVELS, engine restarted before every run (docs/benchmarking.md), one engine on the GPU.
# Usage: ENGINE=piston|vllm|llamacpp [WORKLOAD=standard|shared_prefix] [LEVELS="1 4 16 32"] [RUNS=3]
#        [PISTON_SRC=<worktree>/src] [LABEL=<engine label>] [EXTRA="<extra server flags>"]
#        scripts/bench_engine.sh <log_dir> <results_dir>
# Engine locations: VLLM_BIN, LLAMA_SERVER and LLAMA_GGUF override the defaults under ~/.local (see README).
# PISTON_SRC runs piston from another checkout (an older milestone's worktree) with this repo's venv.
# Processes are tracked by the PID we started and by the port, never by matching command text (M1 #11, M3 F).
set -uo pipefail
[ $# -eq 2 ] || { echo "usage: $0 <log_dir> <results_dir>"; exit 2; }
ENGINE=${ENGINE:?set ENGINE}; WORKLOAD=${WORKLOAD:-standard}; RUNS=${RUNS:-3}; LEVELS=${LEVELS:-1 4 16 32}
read -r -a extra_args <<< "${EXTRA:-}"
LABEL=${LABEL:-$ENGINE}
REPO=$(cd "$(dirname "$0")/.." && pwd); HF_MODEL=Qwen/Qwen2.5-0.5B-Instruct
mkdir -p "$1" "$2"; LOGS=$(realpath "$1"); OUT=$(realpath "$2")
exec 9>"$LOGS/bench.lock"; flock -n 9 || { echo "another bench holds the lock"; exit 1; }
cd "$REPO" || exit 1
case $WORKLOAD in
  standard) PROMPTS=(--warmup-prompts src/dyno/workloads/standard_warmup.jsonl) ;;
  shared_prefix) PROMPTS=(--prompts src/dyno/workloads/shared_prefix.jsonl --warmup-prompts src/dyno/workloads/shared_prefix_warmup.jsonl) ;;
  *) echo "unknown WORKLOAD $WORKLOAD"; exit 2 ;;
esac
metadata=()
case $ENGINE in
  piston) metadata=(--record-revision); PORT=8000; MODEL=qwen2.5-0.5b; WAIT=120 ;;
  vllm) PORT=8001; MODEL=$HF_MODEL; WAIT=600 ;;
  llamacpp) PORT=8002; MODEL=qwen2.5-0.5b; WAIT=120 ;;
  *) echo "unknown ENGINE $ENGINE"; exit 2 ;;
esac
start() {  # $1 = server log; sets pid
  case $ENGINE in
    piston) PYTHONPATH=${PISTON_SRC:-} .venv/bin/piston --port $PORT "${extra_args[@]}" > "$1" 2>&1 & ;;
    # --gpu-memory-utilization 0.35: 1.37 GiB KV is >20 slots x 4096 tokens; the plan's 0.7 is not needed for 0.5B.
    vllm) "${VLLM_BIN:-$HOME/.local/vllm-venv/bin/vllm}" serve $HF_MODEL --dtype float16 --gpu-memory-utilization 0.35 \
            --max-model-len 4096 --port $PORT "${extra_args[@]}" > "$1" 2>&1 & ;;
    # -c is shared across slots: 32 slots x 2048 tokens (prompt <= ~1100 + 128 new). --cache-ram 0: the default
    # 8 GiB host prompt cache does not fit next to a 9.9 GB WSL2 VM; per-slot prompt reuse (cache_prompt) stays on.
    llamacpp) "${LLAMA_SERVER:-$HOME/.local/llama.cpp/llama-b12823/llama-server}" \
            -m "${LLAMA_GGUF:-$HOME/.local/models/qwen2.5-0.5b-instruct-f16.gguf}" \
            -ngl 99 -np 32 -c 65536 --cache-ram 0 --port $PORT "${extra_args[@]}" > "$1" 2>&1 & ;;
  esac
  pid=$!
}
up() { curl -s -o /dev/null -f http://127.0.0.1:$PORT/v1/models; }
busy() { curl -s -o /dev/null http://127.0.0.1:$PORT/; }  # any HTTP answer at all means something holds the port
pid=""
cleanup() {
  [[ -n "$pid" ]] || return 0
  local kids k parent=$pid
  kids=$(pgrep -P "$pid" || true)  # by parent PID, not command text: vLLM's EngineCore child holds the GPU memory
  kill "$pid" 2>/dev/null || true
  wait "$pid" 2>/dev/null || true
  pid=""
  for _ in $(seq 1 60); do busy || break; sleep 1; done
  if busy; then echo "ABORT: port $PORT still busy after stopping pid $parent"; exit 1; fi
  for k in $kids; do for _ in $(seq 1 60); do kill -0 "$k" 2>/dev/null || break; sleep 1; done
    if kill -0 "$k" 2>/dev/null; then echo "ABORT: child $k of $parent still alive"; exit 1; fi; done
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
for run in $(seq 1 "$RUNS"); do for c in $LEVELS; do
  if busy; then echo "ABORT: port $PORT busy before c$c r$run"; exit 1; fi
  log="$LOGS/server_c${c}_r${run}.log"; start "$log"
  for _ in $(seq 1 $WAIT); do up && break; kill -0 $pid 2>/dev/null || break; sleep 1; done
  if ! kill -0 $pid 2>/dev/null || ! up; then echo "ABORT: server not up c$c r$run"; tail -3 "$log"; exit 1; fi
  echo "== $LABEL $WORKLOAD c$c r$run pid $pid"
  .venv/bin/dyno run "${metadata[@]}" --base-url http://127.0.0.1:$PORT/v1 --model $MODEL --engine "$LABEL" --concurrency "$c" \
    --warmup 3 --timeout 600 "${PROMPTS[@]}" --out "$OUT" 2>&1 | tee "$LOGS/dyno_c${c}_r${run}.log" | tail -3
  status=$?
  cleanup
  if (( status != 0 )); then echo "ABORT: Dyno failed c$c r$run"; exit "$status"; fi
  sleep 3
done; done
echo BENCH DONE
