#!/usr/bin/env bash
# bench/run.sh - the protocol wrapper: one (model, card) run, one jsonl ledger line per result.
#
# COLD CARD (docs/PROTOCOL.md §2): a P40 loses ~10% SM clock after a few minutes of load, so a hot
# reading looks exactly like a 20% regression. The harness refuses to start if another llama process
# is resident and, before EVERY pass, waits for the card to fall to --max-temp (default 26 C): model
# load alone heats it ~4 C per pass, so a start-only gate is not enough. Timeout = abandon the run.
# INTERLEAVE (§3): card state drifts within minutes, so arms are only comparable as an A,B,B,A
# ratio taken inside ONE session. Absolute t/s from two sessions is an anecdote, never a comparison.
#
# Usage:
#   bench/run.sh --combo p40-qwen4-35b-a3b --engine llama.cpp --bin <bindir> --model <first-shard.gguf> \
#                --arm-name baseline --engine-args "-fa on -ctk q4_0 -ctv q4_0 -ot per_layer_token_embd=CPU -ngl 999" \
#                --depths "0" --reps 5 [--interleave other-arm-name] [--quant Q2_K]
#                [--max-temp 26] [--cool-timeout 600] [--dry-run]
#   bench/run.sh --self-test
#
# --engine-args goes to llama-bench verbatim (word-split); when absent it comes from
# combos/<combo>/engine-args.txt, the arm named by --arm-name (the first arm if no such line).
# That file is the single source of truth for engine flags: bench/gate.sh reads the same file, so a
# gate cannot pass on a configuration nobody benchmarks. -r/-p/-n are added only when absent
# (KRAKER_PP / KRAKER_TG override the default -p 0 / -n 128). --depths "0,4096,16384" = one
# invocation per depth; depth never comes from --engine-args. --interleave NAME runs A,B,B,A with
# the B arm from KRAKER_PARTNER_ARGS (+ optional KRAKER_PARTNER_BIN); the arm name and the order go
# into every line, so the ratio is computable from the log alone.
# Writes only results/raw/<combo>-<utcstamp>.jsonl. --dry-run prints the exact commands and the
# JSON template, then exits 0 touching nothing.
set -euo pipefail

HERE=$(cd "$(dirname "$0")" && pwd)
. "$HERE/lib.sh"

die() { echo "run.sh: $*" >&2; exit 2; }
usage() { sed -n '2,27p' "$0" | sed 's/^# \{0,1\}//'; }
has_flag() { local f=$1 t; shift; for t in "$@"; do [ "$t" = "$f" ] && return 0; done; return 1; }
or_null() { if [ "${1:-}" -gt 0 ] 2>/dev/null; then printf '%s' "$2"; else printf 'null'; fi; }
snap() { printf '%s|%s' "$(kraker_nvsmi temperature.gpu)" "$(kraker_nvsmi clocks.sm)"; }

self_test() { # parse the captured llama-bench -o json fixture (bench/fixtures) and assert t/s
    local got
    got=$(kraker_bench_rows < "$HERE/fixtures/llama-bench-qwen4-p40.json")
    diff <(printf '%s\n' "$got") \
        <(printf '0\t0\t16\t33.968297\tper_layer_token_embd=CPU\t0\n') >&2 ||
        die "self-test FAIL: parsed row above, want tg=33.968297 @d0 with -ot per_layer_token_embd=CPU"
    # a jsonl-shaped single object (no array wrapper, missing optional fields) must parse too
    got=$(printf '%s' '{"n_prompt":512,"n_gen":0,"n_depth":0,"avg_ts":686.5}' | kraker_bench_rows)
    [ "$got" = "$(printf '0\t512\t0\t686.5\t\t')" ] || die "self-test FAIL on jsonl object: $got"
    echo "self-test OK: tg 33.968297 @d0 (fixture), pp512 686.5 (bare object)"
}

COMBO= ENGINE= BIN= MODEL= ARMNAME= ENGINE_ARGS= DEPTHS= REPS=5 INTERLEAVE= QUANT= NOTES= DRY=0 SELF=
MAXTEMP=26 COOLTIMEOUT=600 NOTCOLD=0
while [ $# -gt 0 ]; do
    case $1 in
        --combo) COMBO=$2; shift 2 ;;
        --engine) ENGINE=$2; shift 2 ;;
        --bin) BIN=$2; shift 2 ;;
        --model) MODEL=$2; shift 2 ;;
        --arm-name) ARMNAME=$2; shift 2 ;;
        --engine-args) ENGINE_ARGS=$2; shift 2 ;;
        --depths) DEPTHS=$2; shift 2 ;;
        --reps) REPS=$2; shift 2 ;;
        --interleave) INTERLEAVE=$2; shift 2 ;;
        --quant) QUANT=$2; shift 2 ;;
        --max-temp) MAXTEMP=$2; shift 2 ;;
        --cool-timeout) COOLTIMEOUT=$2; shift 2 ;;
        --dry-run) DRY=1; shift ;;
        --self-test) SELF=1; shift ;;
        -h|--help) usage; exit 0 ;;
        *) die "unknown argument: $1 (see --help)" ;;
    esac
done

if [ -n "$SELF" ]; then self_test; exit 0; fi
for r in "combo:$COMBO" "engine:$ENGINE" "bin:$BIN" "model:$MODEL" "arm-name:$ARMNAME" "depths:$DEPTHS"; do
    [ -n "${r#*:}" ] || die "--${r%%:*} required"
done
[ -x "$BIN/llama-bench" ] || die "no llama-bench in $BIN"
[ -f "$MODEL" ] || die "no such model: $MODEL"
if [ -n "$INTERLEAVE" ] && [ -z "${KRAKER_PARTNER_ARGS:-}" ]; then
    die "--interleave needs KRAKER_PARTNER_ARGS (and KRAKER_PARTNER_BIN for another build)"
fi
if [ -n "$ENGINE_ARGS" ]; then
    [ -f "$(dirname "$HERE")/combos/$COMBO/engine-args.txt" ] &&
        echo "WARNING: --engine-args overrides combos/$COMBO/engine-args.txt" >&2
else
    ENGINE_ARGS=$(kraker_combo_args "$COMBO" "$ARMNAME") || exit 2
fi

mapfile -t SHARDS < <(kraker_shards "$MODEL")
[ -n "$QUANT" ] || QUANT=$(basename "$MODEL" | sed -E 's/-0000[0-9]-of-[0-9]+\.gguf$//; s/.*-([^-]+)$/\1/')
TS=$(date -u +%Y%m%dT%H%M%SZ)
OUT=$(kraker_rawfile "$COMBO" "$TS")
ECOMMIT=$(kraker_engine_commit "$(git -C "$BIN" rev-parse --show-toplevel 2>/dev/null || echo "$BIN")")
ORDER=A
if [ -n "$INTERLEAVE" ]; then ORDER="A,B,B,A"; fi
mapfile -t LABELS < <(tr ',' '\n' <<<"$ORDER")

argv_for() { # bindir "engine args" depth -> ARGV[]; our -r/-p/-n only when the arm did not set them
    local ea=()
    read -r -a ea <<<"$2" || true
    has_flag -d "${ea[@]}" && die "pass depth via --depths, not --engine-args"
    ARGV=( "$1/llama-bench" -m "$MODEL" -o json -d "$3" )
    has_flag -r "${ea[@]}" || ARGV+=( -r "$REPS" )
    has_flag -p "${ea[@]}" || ARGV+=( -p "${KRAKER_PP:-0}" )
    has_flag -n "${ea[@]}" || ARGV+=( -n "${KRAKER_TG:-128}" )
    ARGV+=( "${ea[@]}" )
}

MSHA= MBYTES=0 alsha=
if [ "$DRY" = 1 ]; then
    echo "# dry run, nothing written; lines would go to $OUT"
    echo "# shards to hash at run time: ${SHARDS[*]}"
else
    kraker_cold_check || exit 1
    mkdir -p "$(dirname "$OUT")"
    msum=$(kraker_model_sha "${SHARDS[@]}")
    MSHA=$(awk '!/^total/{s = s (s ? "," : "") $1} END{print s}' <<<"$msum")
    MBYTES=$(awk '/^total/{print $2}' <<<"$msum")
    kraker_fingerprint kind=fingerprint when=start ts="$TS" combo="$COMBO" arm="$ARMNAME" \
        engine="$ENGINE" engine_commit="$ECOMMIT" bin_path="$BIN" lib_sha="$(kraker_lib_sha "$BIN")" \
        model="$MODEL" model_sha="$MSHA" model_bytes="$MBYTES" hot=false >>"$OUT"
fi

pass=0
for label in "${LABELS[@]}"; do
    pass=$((pass + 1))
    if [ "$label" = A ]; then abin=$BIN; aargs=$ENGINE_ARGS; aname=$ARMNAME
    else abin=${KRAKER_PARTNER_BIN:-$BIN}; aargs=${KRAKER_PARTNER_ARGS:-}; aname=$INTERLEAVE; fi
    if [ "$DRY" = 1 ]; then
        printf '# pass %s: wait for <= %s C first (kraker_wait_cool, timeout %ss)\n' "$pass" "$MAXTEMP" "$COOLTIMEOUT"
    else
        # thermal symmetry: every pass starts from the same card state, else the last arm is punished
        kraker_wait_cool "$MAXTEMP" "$COOLTIMEOUT" || exit 1
        pstart=$(kraker_nvsmi temperature.gpu)
        if [ "${pstart:-999}" -le "$MAXTEMP" ] 2>/dev/null; then pcold=true; else pcold=false; NOTCOLD=1; fi
        echo "pass $pass/${#LABELS[@]} $aname: starts at ${pstart} C ($([ "$pcold" = true ] && echo cold || echo NOT-COLD))" >&2
        alsha=$(kraker_lib_sha "$abin")
    fi
    for depth in ${DEPTHS//,/ }; do
        argv_for "$abin" "$aargs" "$depth"
        if [ "$DRY" = 1 ]; then
            printf 'LD_LIBRARY_PATH=%q ' "$abin"
            printf '%q ' "${ARGV[@]}"
            printf '  # pass %s, arm %s\n' "$pass" "$aname"
            continue
        fi
        b=$(snap)
        out=$("${ARGV[@]}")
        a=$(snap)
        rows=$(printf '%s' "$out" | kraker_bench_rows) || die "could not parse llama-bench json"
        while IFS=$'\t' read -r d pp tg tps ot ncmoe; do
            [ -n "$d" ] || continue
            kraker_record "$OUT" \
                ts="$TS" combo="$COMBO" arm="$aname" pass="$pass" order="$ORDER" \
                engine="$ENGINE" engine_commit="$ECOMMIT" bin_path="$abin" lib_sha="$alsha" \
                model="$MODEL" model_shards="${#SHARDS[@]}" model_sha="$MSHA" model_bytes="$MBYTES" \
                quant="$QUANT" argv="${ARGV[*]}" depth="$d" pp="$pp" tg="$tg" reps="$REPS" \
                shard="$(basename "$MODEL")" ot="$ot" n_cpu_moe="$ncmoe" \
                tps_pp="$(or_null "$pp" "$tps")" tps_tg="$(or_null "$tg" "$tps")" \
                temp_start="${b%|*}" temp_end="${a%|*}" clocks_sm_start="${b#*|}" clocks_sm_end="${a#*|}" \
                pass_cold="$pcold" \
                hot="$([ "$HOT" = 1 ] && echo true || echo false)" notes="$NOTES"
            printf 'pass %s/%s %s d%s: %s -> %s C, %s -> %s MHz, pp %s tg %s t/s%s\n' \
                "$pass" "${#LABELS[@]}" "$aname" "$d" "${b%|*}" "${a%|*}" "${b#*|}" "${a#*|}" \
                "$(or_null "$pp" "$tps")" "$(or_null "$tg" "$tps")" \
                "$([ "$pcold" = true ] || echo '  << NOT COLD, not publishable')" >&2
        done <<<"$rows"
    done
done

if [ "$DRY" = 1 ]; then
    echo "# one JSON line per llama-bench test result, e.g.:"
    kraker_json ts="<utc>" combo="$COMBO" arm="$ARMNAME" pass=1 order="$ORDER" engine="$ENGINE" \
        engine_commit="<short sha>" bin_path="$BIN" lib_sha="<sha256 libggml-cuda.so>" \
        model="$MODEL" model_shards="${#SHARDS[@]}" model_sha="<sha256,...>" model_bytes="<sum>" \
        quant="$QUANT" argv="${ARGV[*]}" depth="<n_depth>" pp="<n_prompt>" tg="<n_gen>" \
        shard="$(basename "$MODEL")" ot="<tensor_buft_overrides>" n_cpu_moe="<n_cpu_moe>" \
        tps_pp="<avg_ts|null>" tps_tg="<avg_ts|null>" temp_start="<C>" temp_end="<C>" \
        clocks_sm_start="<MHz>" clocks_sm_end="<MHz>" pass_cold=true hot=false notes="$NOTES"
    exit 0
fi

kraker_fingerprint kind=fingerprint when=end ts="$TS" combo="$COMBO" arm="$ARMNAME" \
    engine="$ENGINE" engine_commit="$ECOMMIT" bin_path="$BIN" \
    hot="$([ "$HOT" = 1 ] && echo true || echo false)" >>"$OUT"
echo "wrote $OUT"
if [ "$NOTCOLD" = 1 ]; then
    echo "WARNING: at least one pass started hotter than ${MAXTEMP} C, so the arms were not measured from the same card state." >&2
    echo "WARNING: this A/B is NOT publishable (PROTOCOL §2); the numbers stay in $OUT labelled pass_cold=false." >&2
    exit 2
fi
