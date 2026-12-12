#!/usr/bin/env bash
# bench/golden.sh (p40-qwen4-35b-a3b) -- this combo's model + binary for the repo-root fingerprint.
#   combos/p40-qwen4-35b-a3b/bench/golden.sh            # JSON on stdout, diffable
#   combos/p40-qwen4-35b-a3b/bench/golden.sh --write    # also results/golden.json in the repo root
# Env: MODEL_DIR (default ../models), BIN (default ../bin). Works from the combo dir or the repo
# root: every path is resolved from this file, never from the cwd.
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)          # combos/<combo>/bench
COMBO_DIR=$(dirname "$HERE")
REPO=$(cd "$COMBO_DIR/../.." && pwd)
export GATE_COMBO=${GATE_COMBO:-$(basename "$COMBO_DIR")}
MODEL_DIR=${MODEL_DIR:-$COMBO_DIR/models}
BIN=${BIN:-$COMBO_DIR/bin}
say() { printf '%s\n' "$*" >&2; }

[ -x "$REPO/bench/golden.sh" ] || { say "golden.sh: missing $REPO/bench/golden.sh"; exit 2; }
[ -x "$BIN/llama-cli" ] || { say "golden.sh: no llama-cli in $BIN (set BIN=<build>/bin)"; exit 2; }
MODEL=$(ls "$MODEL_DIR"/*-00001-of-*.gguf 2>/dev/null | head -1)
[ -n "$MODEL" ] || { say "golden.sh: no *-00001-of-*.gguf in $MODEL_DIR (set MODEL_DIR=...)"; exit 2; }

# Engine args come from engine-args.txt, but the root script fixes -ngl 99 -fa on and takes no flag
# for them: name the arm and say what the fingerprint does not apply, rather than implying it does.
ARM=$(sed -n 's/^\([^#[:space:]][^:]*\):.*/\1/p' "$COMBO_DIR/engine-args.txt" 2>/dev/null | head -1)
ARGS=$(sed -n "s/^[[:space:]]*${ARM:-x}[[:space:]]*:[[:space:]]*//p" "$COMBO_DIR/engine-args.txt" 2>/dev/null | head -1)
say "golden.sh: arm ${ARM:-?} = ${ARGS:-<no engine-args.txt>}"
say "golden.sh: WARNING '-ngl 99 -fa on' is fixed in bench/golden.sh; other flags in the arm above"
say "golden.sh:         are not part of this fingerprint."

"$REPO/bench/golden.sh" --bin "$BIN" --model "$MODEL" "$@"
