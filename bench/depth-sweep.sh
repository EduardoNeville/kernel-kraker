#!/usr/bin/env bash
# Depth x KV sweep for one combo: 4 depths x 3 KV types, sequential, one process at a time.
#
# Why it is a script and not a swarm task: it is 12 mechanical invocations of bench/run.sh and the card
# can only serve one at a time. The agents that mattered here designed the roofline model and wrote the
# table; this part just has to run without supervision and without a tool timeout killing it.
#
# --max-temp 45, not 26: <=26 C is unreachable between runs on a passively cooled P40 (a burn-in leaves
# it at 88 C and the 600 s cooling timeout expires - docs/CALIBRATION.md). Every pass is therefore
# labelled pass_cold=false and the numbers carry the ~15% end-to-end resolution; compare within a depth
# and across depths for the trend, never for a <15% claim.
set -uo pipefail
cd "$(dirname "$0")/.."
REPO=$PWD
BIN=${BIN:-$HOME/pkgs/src/llama.cpp-p40/build/bin}
MODEL=${MODEL:-$HOME/models/qwen4-35b-a3b/Qwen4-35B-A3B-Q2_K-00001-of-00003.gguf}
COMBO=${COMBO:-p40-qwen4-35b-a3b}
OUT=${OUT:-results/depth-sweep-2026-12-12.md}
LOG=${LOG:-results/depth-sweep.log}
BASE=$(awk -F': ' '!/^#/ && NF==2 {print $2; exit}' "combos/$COMBO/engine-args.txt")

[ -n "$BASE" ] || { echo "no engine args for $COMBO" >&2; exit 2; }

say() { printf '%s %s\n' "$(date -u +%H:%M:%S)" "$*" | tee -a "$LOG"; }

say "sweep start: base args '$BASE'"
say "bin $BIN"; say "model $MODEL"

rows=()
for depth in 0 4096 16384 32768; do
    for kv in f16 q8_0 q4_0; do
        arm="d${depth}-kv${kv}"
        say "== $arm"
        t0=$(date +%s)
        ./bench/run.sh --combo "$COMBO" --engine llama.cpp --bin "$BIN" --model "$MODEL" \
            --arm-name "$arm" --engine-args "$BASE -ctk $kv -ctv $kv" \
            --depths "$depth" --reps 3 --max-temp 45 >>"$LOG" 2>&1
        rc=$?
        t1=$(date +%s)
        say "   rc=$rc  $((t1 - t0))s"
        rows+=("$depth|$kv|$arm|$rc|$((t1 - t0))")
    done
done

# drift check: re-run the first and last config, in reverse order, so a thermal ramp shows up as a
# difference between the two readings of the same config rather than as a fake KV-type effect.
for arm_args in "0 f16" "0 q4_0"; do
    set -- $arm_args
    depth=$1; kv=$2; arm="drift-d${depth}-kv${kv}"
    say "== $arm (drift re-run)"
    ./bench/run.sh --combo "$COMBO" --engine llama.cpp --bin "$BIN" --model "$MODEL" \
        --arm-name "$arm" --engine-args "$BASE -ctk $kv -ctv $kv" \
        --depths "$depth" --reps 3 --max-temp 45 >>"$LOG" 2>&1
    say "   rc=$?"
done

say "sweep done; ledger files: $(ls results/raw/*.jsonl | wc -l)"
printf '%s\n' "${rows[@]}" > results/depth-sweep.runs
say "run summary -> results/depth-sweep.runs"
