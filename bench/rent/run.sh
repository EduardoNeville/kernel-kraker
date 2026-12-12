#!/usr/bin/env bash
# run.sh - the on-instance half: clone/pull, fingerprint the card, lock the clock, run the protocol.
# Writes only results/raw/<combo>-<utc>.jsonl (through bench/run.sh), so bench/report.py reads a
# rented run exactly like a local one.
#
# THE CLOCK LOCK IS A PRECONDITION, NOT A NICETY (docs/PROTOCOL.md §2). `nvidia-smi -lgc` is
# supported on Volta+ only (research/07-runpod-ops.md §3.2); a P40/P100 cannot be locked, which is
# why this box measures at +-15% (docs/CALIBRATION.md). A rented card gives us the choice, so this
# REFUSES the A/B unlocked instead of repeating the P40 compromise at $0.22/h. The outcome is
# recorded either way in results/clock-lock-<combo>.json.
#
#   run.sh --combo C --model <shard1.gguf> [--repo DIR] [--bin DIR] [--arm-name baseline]
#          [--depths 0,4096] [--reps 5] [--sm-clock MHz] [--pull] [--shape-args "--base D --new D"]
#          [--gate] [--push DEST] [--dry-run]
# Env: KK_GIT (clone URL, needed when --pull has no repo yet), PROBE_SRC, KRAKER_PARTNER_ARGS.
# Exit: 0 ran, 1 protocol aborted (bench/run.sh's own exit), 2 refused / missing input.
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
die() { printf 'run.sh: %s\n' "$*" >&2; exit 2; }
COMBO= REPO=$(cd "$HERE/../.." && pwd) MODEL= BIN= ARM=baseline DEPTHS=0,4096 REPS=5 SM= SHAPE_ARGS=
GATE=0 PULL=0 PUSH= DRY=0
while [ $# -gt 0 ]; do
    case $1 in
        --combo|--repo|--model|--bin|--arm-name|--depths|--reps|--sm-clock|--shape-args|--push)
            k=${1#--}; shift; [ $# -gt 0 ] || die "--$k needs a value"
            case $k in combo) COMBO=$1 ;; repo) REPO=$1 ;; model) MODEL=$1 ;; bin) BIN=$1 ;;
                arm-name) ARM=$1 ;; depths) DEPTHS=$1 ;; reps) REPS=$1 ;; sm-clock) SM=$1 ;;
                shape-args) SHAPE_ARGS=$1 ;; push) PUSH=$1 ;; esac
            shift ;;
        --gate) GATE=1; shift ;;
        --pull) PULL=1; shift ;;
        --dry-run) DRY=1; shift ;;
        -h|--help) sed -n '2,16p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
        *) die "unknown argument '$1'" ;;
    esac
done
[ -n "$COMBO" ] || die "--combo required - nothing run, nothing spent"
[ -n "$MODEL" ] || die "--model required (shard 1 of the GGUF; the pod cannot guess it)"
[ -f "$MODEL" ] || [ "$DRY" = 1 ] || die "no model file at $MODEL"
BIN=${BIN:-$REPO/build/bin}
step() { printf '+ %s\n' "$*"; [ "$DRY" = 1 ] || "$@"; }
command -v nvidia-smi >/dev/null || die "no nvidia-smi: not a GPU pod, refusing"
[ -n "$SM" ] || SM=$(nvidia-smi --query-gpu=clocks.max.sm --format=csv,noheader | head -1 | tr -dc '0-9')
[ -n "$SM" ] || die "could not read clocks.max.sm; pass --sm-clock MHz"
CARD=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)
[ "$DRY" = 1 ] || nvidia-smi -pm 1 >/dev/null 2>&1 || true   # Auto Boost needs it
if [ "$DRY" = 1 ]; then echo "+ nvidia-smi -lgc $SM   # $CARD"; LGC=not-attempted
elif nvidia-smi -lgc "$SM" >/dev/null 2>&1; then LGC=locked
else LGC=unsupported
fi
[ "$LGC" = unsupported ] && die "$CARD cannot lock its clock (nvidia-smi -lgc $SM failed).
Refusing the A/B: an unlocked rented card is the P40 problem (docs/CALIBRATION.md, +-15%) at a
price, not a measurement. Use a Volta-or-newer card, or record the run as UNMEASURABLE
(docs/PROTOCOL.md §2)."
echo "rent: clock lock $LGC at ${SM} MHz on $CARD"
[ "$DRY" = 1 ] || printf '{"combo":"%s","card":"%s","lgc":"%s","sm_clock":%s,"gpu_list":"%s","ts":"%s"}\n' \
    "$COMBO" "$CARD" "$LGC" "$SM" "$(nvidia-smi -L | tr '\n' ';' | tr -d '"')" \
    "$(date -u +%Y%m%dT%H%M%SZ)" > "$REPO/results/clock-lock-$COMBO.json" ||
    echo "run.sh: WARNING could not write results/clock-lock-$COMBO.json" >&2
if [ "$PULL" = 1 ]; then
    if [ -d "$REPO/.git" ]; then step git -C "$REPO" pull --ff-only
    else
        [ -n "${KK_GIT:-}" ] || die "--pull but $REPO is not a git tree and KK_GIT is unset"
        step git clone --depth 1 "$KK_GIT" "$REPO"
    fi
fi
[ -d "$REPO/bench" ] || die "no bench/ under $REPO - clone the repo first (--pull + KK_GIT)"
export PROBE_SRC=${PROBE_SRC:-$REPO/tools/p40-matvec/probe.cu}
echo "+ PROBE_SRC=$PROBE_SRC $REPO/tools/probe.sh --json > results/card.json"
[ "$DRY" = 1 ] || "$REPO/tools/probe.sh" --json > "$REPO/results/card.json" ||
    die "probe.sh failed (needs nvcc and \$PROBE_SRC - docs/HARNESS.md §0)"
if [ -n "$SHAPE_ARGS" ]; then
    # shellcheck disable=SC2086  # word-split is the point: --base DIR --new DIR
    step "$REPO/bench/shape.sh" $SHAPE_ARGS || exit $?
else
    echo "# shape A/B skipped: pass --shape-args '--base DIR --new DIR' to run bench/shape.sh"
fi
step "$REPO/bench/run.sh" --combo "$COMBO" --engine llama.cpp --bin "$BIN" --model "$MODEL" \
    --arm-name "$ARM" --depths "$DEPTHS" --reps "$REPS" || exit $?
if [ "$GATE" = 1 ]; then step "$REPO/bench/gate.sh" --bin "$BIN" --model "$MODEL" --skip-ops || exit $?; fi
# raw jsonl only: report.py reads it unchanged, so a rented run needs no converter
if [ -n "$PUSH" ]; then step rsync -av "$REPO/results/" "$PUSH"; fi
