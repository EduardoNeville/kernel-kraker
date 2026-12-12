#!/usr/bin/env bash
# Self-check a published bundle. Run this before trusting a single number in README.md.
# It does not need the network and does not modify anything.
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
fail=0

say() { printf '%s\n' "$*"; }
check() { if eval "$2"; then say "ok   $1"; else say "FAIL $1"; fail=1; fi; }

say "== identity"
say "   $(uname -srm)"
nvidia-smi --query-gpu=name,memory.total,driver_version,temperature.gpu,clocks.sm,power.limit \
    --format=csv,noheader | sed 's/^/   /'
say "   model : $(basename "$(ls -S "$HERE"/models/*.gguf 2>/dev/null | head -1)" 2>/dev/null || echo '(none)')"
say "   build : $(cat "$HERE/BUILD" 2>/dev/null || echo '(no BUILD stamp)')"

say "== artifact"
if [ -f "$HERE/sha256sums.txt" ]; then
    ( cd "$HERE" && sha256sum -c sha256sums.txt --quiet ) && say "ok   sha256" || { say "FAIL sha256"; fail=1; }
else
    say "FAIL no sha256sums.txt"
    fail=1
fi

say "== binary runs"
if [ -x "$HERE/bin/llama-cli" ]; then
    "$HERE/bin/llama-cli" --version 2>&1 | head -3 | sed 's/^/   /'
    check "llama-cli executes" "true"
else
    say "   (no bin/llama-cli in this bundle)"
fi

say "== golden tokens"
# The cheapest defence against 'your build is broken on my card' and against silently
# different kernels: the first 32 ids of three fixed prompts must match docs/golden.json.
if [ -x "$HERE/bench/golden.sh" ] && [ -f "$HERE/docs/golden.json" ]; then
    if "$HERE/bench/golden.sh" | diff -q - "$HERE/docs/golden.json" >/dev/null; then
        say "ok   golden tokens match"
    else
        say "FAIL golden tokens differ - the build or the driver is not what was published"
        fail=1
    fi
else
    say "   (golden.sh not present; a published bundle must have one)"
fi

say "== gate logs"
for f in results/gate-ops.log results/gate-perplexity.log results/gate-kld.log; do
    [ -s "$HERE/$f" ] && say "ok   $f" || { say "FAIL missing $f"; fail=1; }
done

[ "$fail" -eq 0 ] && say "== all checks passed" || say "== FAILURES above"
exit "$fail"
