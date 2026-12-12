#!/usr/bin/env bash
# gate.sh -- correctness gate for one combo build (docs/PROTOCOL.md §6). Three gates, in order:
#   1 ops         test-backend-ops test        full suite by default (--fast is NOT the gate)
#   2 perplexity  llama-perplexity on the pinned corpus, compared with bench/expected.json
#   3 kld         llama-perplexity --kl-divergence vs results/kl-base.bin, when a base exists
#
# Why the corpus is pinned AND hashed: the fork's band belongs to one file, p100-handoff/ppl-orig.txt.
# A different corpus reads 2.7566 on ANY build, stock included, and two sessions reverted good work
# after gating on it by hand -- so a drifted corpus fails here instead of looking like a bad build.
# Why the stray-process check: one process owns the card; a second steals VRAM and heats the GPU,
# and a hot-card reading looks exactly like a 20% regression.
# Why ops run first (as specified): perplexity is then a post-load number -- fine as a correctness
# gate, never quotable as a speed number (docs/PROTOCOL.md §2).
#
#   bench/gate.sh --bin <bindir> --model <shard1.gguf> [--corpus <file>] [--chunks N] \
#                 [--full] [--fast] [--write-kl-base] [--skip-ops] [--dry-run]
#   --skip-ops       do not re-run the op suite (use only when the suite already passed on this exact
#                    build and the logs are still in results/gate-ops.log; the verdict says SKIPPED)
#   --full           the default; accepted so a caller can say it out loud
#   --fast           -o MUL_MAT,FLASH_ATTN_EXT only: ~1% of the suite, NOT the gate
#   --chunks N       perplexity chunks (default: all, which is what the band means)
#   --write-kl-base  save the KLD reference logits, then set kld_max; use --chunks 1..3 (~0.6 GB/chunk)
#   --dry-run        print the exact commands, touch nothing
# Env: GATE_COMBO (expected.json key, default p40-qwen4-35b-a3b), GATE_CORPUS, GATE_ARM (arm in
# combos/<combo>/engine-args.txt, default its first arm) or GATE_ARGS (extra engine flags for both
# perplexity runs, word-split -- e.g. -ngl 999 -ot per_layer_token_embd=CPU; overrides the file).
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
REPO=$(dirname "$HERE")
. "$HERE/lib.sh"
RESULTS="$REPO/results"
EXPECTED="$HERE/expected.json"
COMBO=${GATE_COMBO:-p40-qwen4-35b-a3b}
CORPUS=${GATE_CORPUS:-$HOME/pkgs/src/llama.cpp-p40/p100-handoff/ppl-orig.txt}
KL_BASE="$RESULTS/kl-base.bin"
CTX=4096
BIN="" MODEL="" CHUNKS="" FAST=0 DRY=0 WRITE_KL=0

usage() { sed -n '15,24p' "$0" | sed 's/^# \{0,1\}//'; }
die() { printf 'gate.sh: %s\n' "$*" >&2; exit 2; }

while [ $# -gt 0 ]; do
    case $1 in
        --bin)          BIN=${2:-};        shift 2 ;;
        --model)        MODEL=${2:-};      shift 2 ;;
        --corpus)       CORPUS=${2:-};     shift 2 ;;
        --chunks)       CHUNKS=${2:-};     shift 2 ;;
        --full)         FAST=0;            shift ;;
        --fast)         FAST=1;            shift ;;
        --write-kl-base) WRITE_KL=1;       shift ;;
        --skip-ops)      SKIP_OPS=1;       shift ;;
        --dry-run)      DRY=1;             shift ;;
        -h|--help)      usage; exit 0 ;;
        *)              die "unknown argument: $1 (try --help)" ;;
    esac
done

[ -n "$BIN" ]   || die "--bin is required (e.g. ~/pkgs/src/llama.cpp-p40/build/bin)"
[ -n "$MODEL" ] || die "--model is required (shard 1 of the split GGUF)"
[ -d "$BIN" ]   || die "no such bin dir: $BIN"
OPS="$BIN/test-backend-ops"
PPL="$BIN/llama-perplexity"
[ -x "$OPS" ] || die "missing $OPS"
[ -x "$PPL" ] || die "missing $PPL"
[ -f "$MODEL" ] || die "no such model: $MODEL"
[ -f "$CORPUS" ] || die "missing gate corpus: $CORPUS"
[ -f "$EXPECTED" ] || die "missing $EXPECTED"

# Engine flags are the benchmark's, not the gate's own: one arm from the combo file unless GATE_ARGS
# overrides it. A gate on a config nobody benchmarks is the trap this file exists to close.
if [ -n "${GATE_ARGS:-}" ]; then
    ENGINE_ARGS=$GATE_ARGS
    [ -f "$REPO/combos/$COMBO/engine-args.txt" ] &&
        echo "WARNING: GATE_ARGS overrides combos/$COMBO/engine-args.txt" >&2
else
    ENGINE_ARGS=$(kraker_combo_args "$COMBO" "${GATE_ARM:-}") || exit 2
fi

# The binaries' RUNPATH points at the tree they were built in; without this a copied build
# silently runs another tree's libggml-cuda.
export LD_LIBRARY_PATH="$(cd "$BIN" && pwd)${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

jget() { # jget <field> -- "" when null or absent, so null means "unbaselined"
    python3 -c 'import json,sys
try:
    v = json.load(open(sys.argv[1]))[sys.argv[2]].get(sys.argv[3])
except Exception:
    v = None
print("" if v is None else v)' "$EXPECTED" "$COMBO" "$1"
}
EXP_PPL=$(jget ppl) EXP_BAND=$(jget band) EXP_SHA=$(jget corpus_sha256)
EXP_OPS_MIN=$(jget ops_min) EXP_KLD_MAX=$(jget kld_max)

stray=$(pgrep -f 'llama-(cli|perplexity|bench|server|quantize)' | wc -l)
if [ "$stray" -gt 0 ]; then
    pgrep -af 'llama-(cli|perplexity|bench|server|quantize)' | sed 's/^/   /' >&2
    [ "$DRY" = 1 ] && echo "WARNING: $stray llama process(es) running; a real run would refuse" >&2 \
                   || die "refusing to run: $stray llama process(es) already own the card"
fi

say()     { printf '%s\n' "$*"; }
verdict() { printf 'GATE %-10s %-11s %s\n' "$1" "$2" "$3"; }
fail=0
bad() { verdict "$1" FAIL "$2"; fail=1; }

# runlog <logfile> <cmd...>: tee the run into results/, return the command's status
runlog() {
    local log=$1; shift
    if [ "$DRY" = 1 ]; then printf '$ %s\n' "$*"; return 0; fi
    mkdir -p "$RESULTS"
    # Archive any previous log first: a second gate run must never destroy the evidence of the first.
    # (It did once: a re-run truncated a passing 20,062-case ops log to 376 KB mid-session, and the
    # verdict had to be taken from the transcript instead.)
    if [ -s "$log" ]; then
        mkdir -p "$RESULTS/archive"
        cp -p "$log" "$RESULTS/archive/$(date -u +%Y%m%dT%H%M%SZ)-$(basename "$log")" 2>/dev/null || true
    fi
    { printf '$ %s\n' "$*"; "$@" 2>&1; } | tee "$log"
    return "${PIPESTATUS[0]}"
}

corpus_sha=$(sha256sum "$CORPUS" | awk '{print $1}')
say "combo   : $COMBO"
say "bin     : $BIN"
say "model   : $MODEL"
say "engine  : $ENGINE_ARGS"
say "corpus  : $CORPUS"
say "sha256  : $corpus_sha"
[ -n "$EXP_SHA" ] && [ "$corpus_sha" != "$EXP_SHA" ] && [ "$DRY" = 0 ] &&
    die "corpus drifted: expected $EXP_SHA -- the band belongs to the pinned file, do not gate on this one"

# ---------------------------------------------------------------- 1. op suite
if [ "${SKIP_OPS:-0}" = 1 ]; then
    say "ops     : SKIPPED (--skip-ops), reusing $RESULTS/gate-ops.log"
    ops_rc=0
elif [ "$FAST" = 1 ]; then
    say "ops     : FAST -o MUL_MAT,FLASH_ATTN_EXT -- NOT the full suite, never quote this as the gate"
    runlog "$RESULTS/gate-ops.log" "$OPS" test -o MUL_MAT,FLASH_ATTN_EXT; ops_rc=$?
else
    say "ops     : full suite (~16k tests, ~25 min)"
    runlog "$RESULTS/gate-ops.log" "$OPS" test; ops_rc=$?
fi
read -r ops_ok ops_total < <(awk '/[0-9]+\/[0-9]+ tests passed/ {split($1,a,"/"); ok+=a[1]; tot+=a[2]}
                                   END {print ok+0, tot+0}' "$RESULTS/gate-ops.log" 2>/dev/null)
if [ "$DRY" = 1 ]; then
    verdict ops SKIP "dry run"
elif [ "${SKIP_OPS:-0}" = 1 ]; then
    verdict ops SKIPPED "--skip-ops: reuse the previous results/gate-ops.log"
elif [ "$ops_rc" -ne 0 ]; then
    bad ops "test-backend-ops exited $ops_rc (see results/gate-ops.log)"
elif [ "$FAST" = 0 ] && [ -n "$EXP_OPS_MIN" ] && [ "${ops_total:-0}" -lt "$EXP_OPS_MIN" ]; then
    bad ops "$ops_total tests < ops_min $EXP_OPS_MIN: a filtered run is not the suite"
else
    verdict ops PASS "$ops_ok/${ops_total:-?} tests, exit 0"
fi

# ---------------------------------------------------------------- 2. perplexity
ppl_args=(-m "$MODEL" -f "$CORPUS" -c "$CTX" $ENGINE_ARGS)
[ -n "$CHUNKS" ] && ppl_args+=(--chunks "$CHUNKS")
runlog "$RESULTS/gate-perplexity.log" "$PPL" "${ppl_args[@]}"; ppl_rc=$?
ppl=$(awk '/Final estimate/ {sub(/.*= */, ""); print $1}' "$RESULTS/gate-perplexity.log" 2>/dev/null)
if [ "$DRY" = 1 ]; then
    verdict perplexity SKIP "dry run"
elif [ "$ppl_rc" -ne 0 ] || [ -z "$ppl" ]; then
    bad perplexity "no 'Final estimate' in results/gate-perplexity.log (exit $ppl_rc)"
elif [ -z "$EXP_PPL" ]; then
    verdict perplexity UNBASELINED "ppl=$ppl -- record this number as the band"
elif [ -z "$EXP_BAND" ]; then
    bad perplexity "expected.json has ppl=$EXP_PPL but no band"
else
    inband=$(awk -v p="$ppl" -v e="$EXP_PPL" -v b="$EXP_BAND" \
                 'BEGIN { d = p - e; if (d < 0) d = -d; print (d <= b) ? 1 : 0 }')
    [ "$inband" = 1 ] && verdict perplexity PASS "ppl=$ppl (band $EXP_PPL +/- $EXP_BAND)" \
                      || bad perplexity "ppl=$ppl outside $EXP_PPL +/- $EXP_BAND"
fi

# ---------------------------------------------------------------- 3. KLD
if [ "$WRITE_KL" = 1 ]; then
    [ -e "$KL_BASE" ] && die "refusing to overwrite the KLD reference $KL_BASE; move it first"
    kl_args=(-m "$MODEL" -f "$CORPUS" -c "$CTX" $ENGINE_ARGS --save-all-logits "$KL_BASE")
    [ -n "$CHUNKS" ] && kl_args+=(--chunks "$CHUNKS")
    runlog "$RESULTS/gate-kld.log" "$PPL" "${kl_args[@]}"; kl_rc=$?
    if [ "$DRY" = 1 ] || [ "$kl_rc" -ne 0 ]; then
        [ "$DRY" = 1 ] && verdict kld SKIP "dry run" || bad kld "reference write failed (exit $kl_rc)"
    else
        verdict kld REFERENCE "wrote $KL_BASE ($(du -h "$KL_BASE" 2>/dev/null | cut -f1)) -- set kld_max, compare with the same --chunks"
    fi
elif [ ! -f "$KL_BASE" ]; then
    verdict kld SKIP "no $KL_BASE; create it once with --write-kl-base --chunks 1..3 (~0.6 GB/chunk)"
    printf '$ (skipped)\n'
else
    kl_args=(-m "$MODEL" -f "$CORPUS" -c "$CTX" $ENGINE_ARGS
             --kl-divergence --kl-divergence-base "$KL_BASE")
    [ -n "$CHUNKS" ] && kl_args+=(--chunks "$CHUNKS")
    runlog "$RESULTS/gate-kld.log" "$PPL" "${kl_args[@]}"; kl_rc=$?
    kld=$(awk '/Mean +KLD:/ {sub(/.*KLD: */, ""); print $1}' "$RESULTS/gate-kld.log" 2>/dev/null)
    if [ "$DRY" = 1 ]; then
        verdict kld SKIP "dry run"
    elif [ -z "$kld" ]; then
        bad kld "no 'Mean KLD' in results/gate-kld.log (exit $kl_rc; -c/--chunks must match the base)"
    elif [ -z "$EXP_KLD_MAX" ]; then
        verdict kld UNBASELINED "mean KLD=$kld -- record kld_max in expected.json"
    else
        ok=$(awk -v k="$kld" -v m="$EXP_KLD_MAX" 'BEGIN { print (k <= m) ? 1 : 0 }')
        [ "$ok" = 1 ] && verdict kld PASS "mean KLD=$kld <= $EXP_KLD_MAX" \
                      || bad kld "mean KLD=$kld > $EXP_KLD_MAX"
    fi
fi

say "logs    : $RESULTS/gate-{ops,perplexity,kld}.log"
[ "$DRY" = 1 ] && { say "== DRY RUN (nothing executed)"; exit 0; }
[ "$fail" -eq 0 ] && say "== GATE PASSED" || say "== GATE FAILED"
exit "$fail"
