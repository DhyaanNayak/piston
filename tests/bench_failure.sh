#!/usr/bin/env bash
# Run the real launcher against a disposable server and a failing Dyno.
set -eu
root=$(mktemp -d)
trap 'rm -rf "$root"' EXIT
mkdir -p "$root/scripts" "$root/.venv/bin"
cp scripts/bench_engine.sh "$root/scripts/"
cd "$root"
cat > .venv/bin/piston <<'EOF'
#!/usr/bin/env bash
echo $$ > server.pid
exec sleep 120
EOF
printf '%s\n' '#!/usr/bin/env bash' 'echo "test failure"' 'exit 17' > .venv/bin/dyno
chmod +x .venv/bin/*
# Simulate the readiness probe without binding a port.
curl() { [[ -f server.pid ]] && kill -0 "$(cat server.pid)" 2>/dev/null; }
export -f curl
status=0
ENGINE=piston LEVELS=1 RUNS=1 bash scripts/bench_engine.sh logs out > output || status=$?
[[ $status == 17 ]]
! grep -q 'BENCH DONE' output || exit 1
grep -q 'test failure' logs/dyno_c1_r1.log
if kill -0 "$(cat server.pid)" 2>/dev/null; then exit 1; fi
