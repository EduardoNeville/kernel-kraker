#!/usr/bin/env bash
# A/B the MTP sidecar against the plain target, with llama-server as the instrument.
#
# Why server and not llama-bench: this tree's llama-bench has no --spec-* flags at all
# (tools/llama-bench/llama-bench.cpp), so an MTP arm cannot be expressed there. See
# combos/p40-qwen4-35b-a3b/docs/MTP-RUNBOOK.md section 1.
#
# Why the first request of each process is discarded: it is systematically slow (measured 25.34 t/s
# first vs 31.25 second on the same server, same prompt) because clocks ramp and the graph is captured
# on the first eval. Comparing a first request against a steady one is how you invent a +28% win.
#
# Order is A,B,B,A,A,B so a thermal ramp cannot favour one arm.
set -uo pipefail
cd "$(dirname "$0")/.."
B=${BIN:-$HOME/pkgs/src/llama.cpp-p40/build/bin}
M=${MODEL:-$HOME/models/qwen4-35b-a3b/Qwen4-35B-A3B-Q2_K-00001-of-00003.gguf}
MD=${SIDECAR:-$HOME/models/qwen4-35b-a3b-mtp/mtp-Qwen4-35B-A3B-Q8_0.gguf}
ARGS=${ENGINE_ARGS:--ngl 999 -fa on -ot per_layer_token_embd=CPU}
PORT=${PORT:-8095}
NTOK=${NTOK:-256}
REQS=${REQS:-3}
OUT=${OUT:-results/mtp-ab.log}
export LD_LIBRARY_PATH="$B"

PROMPT='{"messages":[{"role":"user","content":"Explain how a GPU memory hierarchy works, 300 words of prose."}],"max_tokens":'"$NTOK"',"temperature":0,"ignore_eos":true,"cache_prompt":false}'
say() { printf '%s %s\n' "$(date -u +%H:%M:%S)" "$*" | tee -a "$OUT"; }

run_arm() { # arm pass
    local arm=$1 pass=$2 log=/tmp/mtp-ab-$1-$2.log
    local extra=(); [ "$arm" = mtp ] && extra=(-md "$MD" --spec-type draft-mtp)
    say "pass $pass arm $arm: starting"
    "$B/llama-server" -m "$M" "${extra[@]}" $ARGS -c 4096 -np 1 \
        --host 127.0.0.1 --port "$PORT" -v >"$log" 2>&1 &
    local pid=$!
    for _ in $(seq 1 60); do grep -q "listening on" "$log" 2>/dev/null && break; sleep 5; done
    if ! grep -q "listening on" "$log" 2>/dev/null; then
        say "pass $pass arm $arm: FAILED to start"; kill "$pid" 2>/dev/null; return 1
    fi
    local i
    for i in $(seq 1 "$REQS"); do
        curl -s -m 900 "localhost:$PORT/v1/chat/completions" -H 'content-type: application/json' \
             -d "$PROMPT" -o /dev/null
    done
    kill "$pid" 2>/dev/null; wait "$pid" 2>/dev/null
    local acc
    acc=$(grep -oE "draft acceptance = [0-9.]+ \([^)]*\)" "$log" | tail -1)
    say "pass $pass arm $arm: done  ${acc:-no draft line}"
    cp "$log" "/tmp/mtp-ab-keep-$arm-$pass.log"
}

say "MTP A/B: model $(basename "$M"), sidecar $(basename "$MD"), $REQS requests of $NTOK tokens, first discarded"
pass=0
for arm in base mtp mtp base base mtp; do
    pass=$((pass + 1))
    run_arm "$arm" "$pass"
done
say "done; logs /tmp/mtp-ab-keep-*.log, summary in $OUT"
