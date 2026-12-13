#!/usr/bin/env bash
# Stock upstream vs the P40 fork, and what MTP adds to each.
#
# Four arms, one session, llama-server as the instrument (this tree's llama-bench has no --spec-* flags,
# so the MTP arms cannot be expressed there - docs/MTP-RUNBOOK.md §1):
#
#   stock        upstream at ca89968a2 + patches/01 (the 6-line loader; without it stock cannot load
#                this model at all, so it is a prerequisite, not an optimisation)
#   fork         the P40 fork at 810c9b821 + patches/01
#   fork+mtp     the published configuration
#   stock+mtp    does MTP pay on stock too? If yes, the MTP delta is not ours - it is upstream
#
# Protocol: 3 requests of 256 tokens per arm, the FIRST DISCARDED (it is systematically slow - clock
# ramp plus graph capture: the same server read 25.34 then 31.25 t/s on identical requests), temps
# recorded, order ABBA-ish so a thermal ramp cannot favour one arm.
set -uo pipefail
cd "$(dirname "$0")/.."
STOCK=${STOCK:-$HOME/pkgs/src/llama.cpp-base/build/bin}
FORK=${FORK:-$HOME/pkgs/src/llama.cpp-p40/build/bin}
MODEL=${MODEL:-$HOME/models/qwen4-35b-a3b/Qwen4-35B-A3B-Q2_K-00001-of-00003.gguf}
SIDECAR=${SIDECAR:-$HOME/models/qwen4-35b-a3b-mtp/mtp-Qwen4-35B-A3B-Q8_0.gguf}
ARGS=${ENGINE_ARGS:--ngl 999 -fa on -ot per_layer_token_embd=CPU}
PORT=${PORT:-8120}
NTOK=${NTOK:-256}
REQS=${REQS:-3}
OUT=${OUT:-results/vs-stock.log}
PROMPT='{"messages":[{"role":"user","content":"Explain how a GPU memory hierarchy works, 300 words of prose."}],"max_tokens":'"$NTOK"',"temperature":0,"ignore_eos":true,"cache_prompt":false}'

say() { printf '%s %s\n' "$(date -u +%H:%M:%S)" "$*" | tee -a "$OUT"; }

run_arm() { # label bindir with_mtp pass
    local label=$1
    local bin=$2
    local mtp=$3
    local pass=$4
    local log=/tmp/vs-stock-$label-$pass.log
    local extra=(); [ "$mtp" = yes ] && extra=(-md "$SIDECAR" --spec-type draft-mtp)
    local t0; t0=$(nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader)
    say "pass $pass  $label  (bin $bin, mtp=$mtp, start ${t0} C)"
    LD_LIBRARY_PATH="$bin" "$bin/llama-server" -m "$MODEL" "${extra[@]}" $ARGS -c 4096 -np 1 \
        --host 127.0.0.1 --port "$PORT" -v >"$log" 2>&1 &
    local pid=$!
    for _ in $(seq 1 90); do grep -q "listening on" "$log" 2>/dev/null && break; sleep 4; done
    if ! grep -q "listening on" "$log" 2>/dev/null; then
        say "   FAILED to start (see $log)"; kill "$pid" 2>/dev/null; return 1
    fi
    local i
    for i in $(seq 1 "$REQS"); do
        curl -s -m 900 "localhost:$PORT/v1/chat/completions" -H 'content-type: application/json' -d "$PROMPT" -o /dev/null
    done
    local t1; t1=$(nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader)
    kill "$pid" 2>/dev/null; wait "$pid" 2>/dev/null
    # per-request generation speed, parsed from the server's own timing lines
    local rates; rates=$(grep -oE "eval time =.*?/\s*[0-9]+ tokens \([^)]*([0-9.]+) tokens per second" "$log" \
                         | grep -oE "[0-9.]+ tokens per second" | awk '{print $1}' | paste -sd, -)
    local acc; acc=$(grep -oE "draft acceptance = [0-9.]+ \([^)]*\)" "$log" | tail -1)
    say "   $label: rates [$rates]  end ${t1} C  ${acc:-no-draft-line}"
    cp "$log" "/tmp/vs-stock-keep-$label-$pass.log"
}

say "vs-stock: model $(basename "$MODEL"), $REQS requests of $NTOK tokens, first discarded"
run_arm stock     "$STOCK" no  1
run_arm fork      "$FORK"  no  2
run_arm fork+mtp  "$FORK"  yes 3
run_arm stock+mtp "$STOCK" yes 4
run_arm fork      "$FORK"  no  5
run_arm stock     "$STOCK" no  6
say "done; see $OUT and /tmp/vs-stock-keep-*.log"
