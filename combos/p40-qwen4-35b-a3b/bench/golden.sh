#!/usr/bin/env bash
# bench/golden.sh (p40-qwen4-35b-a3b) -- this combo's model path, binary and engine args for the
# repo-root fingerprint. Works from the combo dir or the repo root: every path comes from this file.
#   combos/p40-qwen4-35b-a3b/bench/golden.sh            # JSON on stdout, diffable
#   combos/p40-qwen4-35b-a3b/bench/golden.sh --write    # also results/golden.json in the repo root
# Env: MODEL_DIR (default ../models), BIN (default ../bin), ARM (default: first arm in the file).
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)          # combos/<combo>/bench
COMBO_DIR=$(dirname "$HERE")
REPO=$(cd "$COMBO_DIR/../.." && pwd)
export GATE_COMBO=${GATE_COMBO:-$(basename "$COMBO_DIR")}
MODEL_DIR=${MODEL_DIR:-$COMBO_DIR/models}
BIN=${BIN:-$COMBO_DIR/bin}
ARGFILE=$COMBO_DIR/engine-args.txt
die() { printf 'golden.sh: %s\n' "$*" >&2; exit 2; }

[ -x "$REPO/bench/golden.sh" ] || die "missing $REPO/bench/golden.sh"
[ -x "$BIN/llama-cli" ] || die "no llama-cli in $BIN (set BIN=<build>/bin)"
MODEL=$(ls "$MODEL_DIR"/*-00001-of-*.gguf 2>/dev/null | head -1)
[ -n "$MODEL" ] || die "no *-00001-of-*.gguf in $MODEL_DIR (set MODEL_DIR=...)"

# Pass the arm's args explicitly: the root script's own combo-file fallback resolves against the cwd.
ARM=${ARM:-$(sed -n 's/^\([^#[:space:]][^:]*\):.*/\1/p' "$ARGFILE" 2>/dev/null | head -1)}
ARGS=$(awk -F': ' -v arm="$ARM" '!/^#/ && $1 == arm {print $2; exit}' "$ARGFILE" 2>/dev/null)
[ -n "$ARGS" ] || die "no arm '$ARM' with args in $ARGFILE (GRID_ARM=... to choose another)"
printf 'golden.sh: arm %s = %s\n' "$ARM" "$ARGS" >&2

exec "$REPO/bench/golden.sh" --bin "$BIN" --model "$MODEL" --engine-args "$ARGS" "$@"
