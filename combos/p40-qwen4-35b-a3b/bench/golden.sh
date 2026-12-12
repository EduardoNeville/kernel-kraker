#!/usr/bin/env bash
# bench/golden.sh (p40-qwen4-35b-a3b) -- this combo's model, binary and engine args for the
# repo-root fingerprint. Every path comes from this file, so the cwd does not matter.
#   combos/p40-qwen4-35b-a3b/bench/golden.sh [--write] [--dry-run]   # --write: results/golden.json
# Env: MODEL_DIR (default ../models), BIN (default ../bin), ARM (default first arm in the file).
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)          # combos/<combo>/bench
COMBO_DIR=$(dirname "$HERE")
REPO=$(cd "$COMBO_DIR/../.." && pwd)
export GATE_COMBO=${GATE_COMBO:-$(basename "$COMBO_DIR")}
MODEL_DIR=${MODEL_DIR:-$COMBO_DIR/models}
BIN=${BIN:-$COMBO_DIR/bin}
die() { printf 'golden.sh: %s\n' "$*" >&2; exit 2; }

[ -x "$REPO/bench/golden.sh" ] || die "missing $REPO/bench/golden.sh"
[ -x "$BIN/llama-cli" ] || die "no llama-cli in $BIN (set BIN=<build>/bin)"
MODEL=$(ls "$MODEL_DIR"/*-00001-of-*.gguf 2>/dev/null | head -1)
[ -n "$MODEL" ] || die "no *-00001-of-*.gguf in $MODEL_DIR (set MODEL_DIR=...)"

# Pass the arm's args explicitly: the root script's own combo-file fallback resolves against the cwd.
ARM=${ARM:-$(sed -n 's/^\([^#[:space:]][^:]*\):.*/\1/p' "$COMBO_DIR/engine-args.txt" 2>/dev/null | head -1)}
ARGS=$(awk -F': ' -v arm="$ARM" '!/^#/ && $1 == arm {print $2; exit}' "$COMBO_DIR/engine-args.txt" 2>/dev/null)
[ -n "$ARGS" ] || die "no arm '$ARM' with args in engine-args.txt (ARM=... to choose another)"
printf 'golden.sh: arm %s = %s\n' "$ARM" "$ARGS" >&2

exec "$REPO/bench/golden.sh" --bin "$BIN" --model "$MODEL" --engine-args "$ARGS" "$@"
