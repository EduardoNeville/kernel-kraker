#!/usr/bin/env bash
# bench/run-suite.sh - the CANONICAL suite for one combo: one command, sequential, one card.
#
# Why this exists: bench/run.sh measures one shape, bench/depth-sweep.sh, bench/mtp-ab.sh and
# bench/vs-stock.sh each answer one question with their own idea of what is canonical. This file
# decides WHICH shapes are the suite (three profiles) and calls those tools in order, so a run is
# repeatable and the ledger gets a comparable set. It reimplements nothing: the engine flags come
# from combos/<combo>/engine-args.txt (read by run.sh itself), every number is written by run.sh or
# vs-stock.sh, and this script writes no results of its own.
#
# Cooling: the suite refuses to start if a llama process is resident or the card is above 45 C, and
# hands --max-temp 45 to every pass (the sweep's setting). NOT 26: <=26 C is unreachable between
# passes on this passively cooled P40 (a burn-in leaves it at 88 C and the 600 s cooling timeout
# expires - docs/CALIBRATION.md), so a 26 C gate would abandon every run. Consequence: passes that
# start above 45 C are refused by the gate, the rest are labelled pass_cold and carry the ~15%
# end-to-end resolution (docs/CALIBRATION.md), which is why the policy says what it says.
#
# Usage: bench/run-suite.sh --combo <id> [--profile minimal|standard|full] [--write]
#                           [--dry-run] [--json]
#   --combo <id>     combos/<id>/engine-args.txt must exist; its FIRST arm is the baseline arm
#   --profile        minimal  (~4 min)  baseline arm at depth 0, llama-bench, 3 reps
#                    standard (~25 min) minimal + pp512 + depth 32768 + the vs-stock server arms
#                    full     (~90 min) standard + depth x KV sweep (4 depths x 3 KV + 2 drift)
#   --write          publish at the end: bench/publish.py --write (BENCHMARKS.md) and
#                    bench/report.py --write <combo> (combos/<id>/RESULTS.md)
#   --dry-run        print every command in order with its estimate and the total; run nothing
#   --json           one JSON document on stdout (the plan with --dry-run, else the result);
#                    human output then goes to stderr, so a systemd unit or cron can parse stdout
#   env: BIN (engine build dir), MODEL (first shard). Defaults match bench/depth-sweep.sh.
#
# Exit: 0 all steps measured, 1 refused / abandoned (nothing useful measured), 2 the suite ran but
# at least one pass started hot (numbers are in the ledger labelled pass_cold=false, not publishable).
set -euo pipefail

HERE=$(cd "$(dirname "$0")" && pwd)
REPO=$(cd "$HERE/.." && pwd)
. "$HERE/lib.sh"

die() { echo "run-suite.sh: $*" >&2; exit 2; }
refuse() { echo "REFUSED: $*" >&2; exit 1; }
usage() { sed -n '2,32p' "$0" | sed 's/^# \{0,1\}//'; }
say() { if [ "$JSONOUT" = 1 ]; then echo "$@" >&2; else echo "$@"; fi; }

COMBO= PROFILE=standard WRITE=0 DRY=0 JSONOUT=0
BIN=${BIN:-$HOME/pkgs/src/llama.cpp-p40/build/bin}
MODEL=${MODEL:-$HOME/models/qwen4-35b-a3b/Qwen4-35B-A3B-Q2_K-00001-of-00003.gguf}
MAXTEMP=45            # see the cooling note above: 26 C is unreachable between passes here

while [ $# -gt 0 ]; do
    case $1 in
        --combo) COMBO=$2; shift 2 ;;
        --profile) PROFILE=$2; shift 2 ;;
        --write) WRITE=1; shift ;;
        --dry-run) DRY=1; shift ;;
        --json) JSONOUT=1; shift ;;
        -h|--help) usage; exit 0 ;;
        *) die "unknown argument: $1 (see --help)" ;;
    esac
done

case $PROFILE in minimal|standard|full) ;; *) die "--profile must be minimal|standard|full" ;; esac
[ -n "$COMBO" ] || die "--combo required"
ARGSFILE="$REPO/combos/$COMBO/engine-args.txt"
[ -f "$ARGSFILE" ] || die "no such combo: $ARGSFILE"
ARM=$(sed -n 's/^\([^#[:space:]][^:]*\):.*/\1/p' "$ARGSFILE" | head -1)
[ -n "$ARM" ] || die "$ARGSFILE has no arm line"
[ -x "$BIN/llama-bench" ] || [ "$DRY" = 1 ] || die "no llama-bench in $BIN (set BIN)"
[ -f "$MODEL" ] || [ "$DRY" = 1 ] || die "no such model: $MODEL (set MODEL)"

preflight() { # "dry" = report what it would refuse on and keep going (nothing is executed)
    local dry=${1:-} t procs
    procs=$(pgrep -af 'llama-(bench|cli|server)' 2>/dev/null || true)
    t=$(kraker_nvsmi temperature.gpu)
    if [ -n "$dry" ]; then
        printf '# preflight: card %s C, %s resident llama process(es) (refuses if > %s C or any is resident)\n' \
            "${t:-no-reading}" "$(printf '%s' "$procs" | grep -c .)" "$MAXTEMP" >&2
        return 0
    fi
    [ -z "$procs" ] || { printf '%s\n' "$procs" >&2
        refuse "a llama process is on the card (a foreign tenant voids the session)"; }
    [ -n "$t" ] || refuse "no nvidia-smi temperature reading; cannot prove the card is idle"
    [ "$t" -le "$MAXTEMP" ] || refuse "card is at ${t} C (> ${MAXTEMP} C); let it cool, then re-run"
}

TOTAL=0
PLAN=()   # tab-separated: est_min, label, rc, secs, command
step() { # est_min label argv...
    local est=$1 label=$2 rc=0 secs=0 t0=$SECONDS cmd
    shift 2
    printf -v cmd '%q ' "$@"
    TOTAL=$((TOTAL + est))
    if [ "$DRY" != 1 ]; then
        echo "== $label (est ${est} min)" >&2
        if [ "$JSONOUT" = 1 ]; then "$@" >&2 || rc=$?; else "$@" || rc=$?; fi
        secs=$((SECONDS - t0))
        # run.sh: 2 = measured, but a pass started hot -> in the ledger labelled, not publishable.
        # 1 (or anything else) = gate timeout or a contended card -> nothing useful was measured, so
        # stop: more load makes the card hotter, not the data better.
        if [ "$rc" != 0 ] && [ "$rc" != 2 ]; then
            PLAN+=("$est"$'\t'"$label"$'\t'"$rc"$'\t'"$secs"$'\t'"${cmd% }")
            emit_plan
            echo "run-suite.sh: step failed (rc=$rc): $label - stopping, nothing further was run" >&2
            exit 1
        fi
        if [ "$rc" = 2 ]; then HOT_STEP=1; fi
    fi
    PLAN+=("$est"$'\t'"$label"$'\t'"$rc"$'\t'"$secs"$'\t'"${cmd% }")
}

emit_plan() { # PLAN -> text table, or one JSON document when --json
    local line est label rc secs cmd
    if [ "$JSONOUT" = 1 ]; then
        printf '%s\n' "${PLAN[@]}" | python3 -c 'import json, sys
steps = []
for line in sys.stdin:
    est, label, rc, secs, cmd = line.rstrip("\n").split("\t")
    dry = sys.argv[3] == "1"   # nothing ran on a plan: rc and secs are unknown, not 0
    steps.append({"est_min": int(est), "label": label, "command": cmd,
                  "rc": None if dry else int(rc), "secs": None if dry else int(secs)})
print(json.dumps({"combo": sys.argv[1], "profile": sys.argv[2], "dry_run": sys.argv[3] == "1",
                  "est_minutes": int(sys.argv[4]), "steps": steps}, sort_keys=True))' \
            "$COMBO" "$PROFILE" "$DRY" "$TOTAL"
        return
    fi
    [ "$DRY" = 1 ] && say "plan: combo $COMBO, profile $PROFILE"
    for line in "${PLAN[@]}"; do
        # tab is IFS whitespace, so an empty field would shift every column: keep rc/secs filled
        IFS=$'\t' read -r est label rc secs cmd <<<"$line"
        if [ "$DRY" = 1 ]; then
            say "$(printf '%4s min  %s' "$est" "$label")"
        else
            say "$(printf '%4s min  %s (rc=%s %ss)' "$est" "$label" "$rc" "$secs")"
        fi
        say "          $cmd"
    done
    if [ "$DRY" = 1 ]; then say "total estimate: ${TOTAL} min"; else say "estimated ${TOTAL} min"; fi
}

# --- the suite ------------------------------------------------------------------------------------
# --arm-name is the combo's first arm so the engine flags are read from engine-args.txt by run.sh
# itself (never restated here). 3 reps: a sweep point, not a claim - a claim needs 5 (PROTOCOL §3),
# which is bench/run.sh run by hand.
RS=( "$HERE/run.sh" --combo "$COMBO" --engine llama.cpp --bin "$BIN" --model "$MODEL"
     --reps 3 --max-temp "$MAXTEMP" --cool-timeout 600 )

if [ "$DRY" = 1 ]; then preflight dry; else preflight; fi
MARK=$(mktemp)   # only used to list what this session wrote; nothing is recorded in it
trap 'rm -f "$MARK"' EXIT
step 4  "baseline arm $ARM, depth 0" "${RS[@]}" --arm-name "$ARM" --depths 0

if [ "$PROFILE" != minimal ]; then
    step 3  "prefill pp512, arm $ARM" env KRAKER_PP=512 KRAKER_TG=0 \
        "${RS[@]}" --arm-name pp512 --depths 0
    step 6  "baseline arm $ARM, depth 32768" "${RS[@]}" --arm-name "$ARM" --depths 32768
    # The MTP arms are llama-server arms: this tree's llama-bench has no --spec-* flags at all
    # (combos/p40-qwen4-35b-a3b/docs/MTP-RUNBOOK.md §1). bench/vs-stock.sh already runs all four
    # server arms in one session (stock, fork, fork+mtp, stock+mtp, first request discarded), so the
    # suite calls it rather than duplicating that parsing; its numbers land in results/vs-stock.log,
    # which is a log, not the jsonl ledger - the server prints its own timing lines.
    VSTOCK_ARGS=$(kraker_combo_args "$COMBO" "$ARM") || exit 2
    step 12 "vs-stock server arms (stock, fork, fork+mtp, stock+mtp)" env \
        ENGINE_ARGS="$VSTOCK_ARGS" MODEL="$MODEL" OUT=results/vs-stock.log "$HERE/vs-stock.sh"
fi

if [ "$PROFILE" = full ]; then
    # 12 configs + 2 drift re-runs of the first and last config, in reverse order, so a thermal ramp
    # reads as drift/twin < 1 instead of as a KV-type effect.
    step 65 "depth x KV sweep (4 depths x 3 KV, + 2 drift re-runs)" env \
        COMBO="$COMBO" BIN="$BIN" MODEL="$MODEL" \
        OUT="results/depth-sweep-$(date -u +%F).md" "$HERE/depth-sweep.sh"
fi

if [ "$DRY" = 1 ]; then
    emit_plan
    say ""
    say "dry run: nothing was executed and nothing was written."
    exit 0
fi

NEW=$(find "$REPO/results/raw" -maxdepth 1 -name '*.jsonl' -newer "$MARK" 2>/dev/null | sort)
say ""
say "suite $PROFILE done. Ledger files written by this session:"
if [ -n "$NEW" ]; then say "$(printf '%s\n' "$NEW" | sed 's/^/  /')"; else say "  (none)"; fi
if [ "$PROFILE" != minimal ]; then
    say "  results/vs-stock.log        server arms (not jsonl: llama-server prints its own timings)"
fi
if [ "$PROFILE" = full ]; then
    say "  results/depth-sweep.log     sweep log; per-config rc in results/depth-sweep.runs"
fi
if [ "${HOT_STEP:-0}" = 1 ]; then
    say "WARNING: at least one pass started hot (pass_cold=false); those lines are in the ledger"
    say "         labelled and are NOT publishable (docs/BENCHMARKING.md §3)."
fi
say ""
if [ "$WRITE" = 1 ]; then
    if [ -f "$HERE/publish.py" ]; then
        python3 "$HERE/publish.py" --write          # BENCHMARKS.md
    else
        say "WARNING: bench/publish.py is not in this tree yet; BENCHMARKS.md was not written."
    fi
    python3 "$HERE/report.py" --write "$COMBO"      # combos/<id>/RESULTS.md
else
    say "next: python3 bench/publish.py --write && python3 bench/report.py --write $COMBO"
    say "      # <- BENCHMARKS.md and combos/$COMBO/RESULTS.md, from the ledger only"
fi
emit_plan
if [ "${HOT_STEP:-0}" = 1 ]; then exit 2; fi
exit 0
