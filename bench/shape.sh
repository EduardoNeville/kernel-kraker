#!/usr/bin/env bash
# bench/shape.sh - one ggml_mul_mat at an exact shape, A/B between two library sets.
#
# WHAT THIS IS FOR: llama-bench answers "is this build faster" in minutes; p40-matvec times a single
# mul_mat launch in about a second. The geometry work is decided shape by shape
# (combos/p40-qwen4-35b-a3b/docs/proposals/01-mmvq-geometry.md §6), so this is the bisection tool:
# same binary, same shape, two libggml-cuda.so, alternating, ratio per shape.
#
# RATIO ONLY. p40-matvec syncs once at the end of `iters` calls, so its number carries host
# submission and per-call overhead, and card state moves it 15-20%: the same binary and shape read
# 86.5 GB/s at one moment and 72.1 GB/s later (2026-12-12). An absolute GB/s is not a result;
# base/new at the SAME shape inside ONE session is. The controls in the default shape list cannot
# move unless the comparison itself is broken - that is what they are for.
#
# WHY LD_LIBRARY_PATH IS ENOUGH (checked, not assumed): ggml_backend_load_all() looks for a
# libggml-cuda.so next to the *executable*, so the RUNPATH trap is real in general - but this build
# has GGML_BACKEND_DL=OFF and libggml.so.0 lists libggml-cuda.so.0 in DT_NEEDED, so the kernel is
# mapped at process start by the dynamic loader, where LD_LIBRARY_PATH beats a DT_RUNPATH. ldcheck()
# proves it per arm with `ldd` and refuses otherwise; the resolved paths land in the JSON.
#
# Usage:
#   bench/shape.sh --base <libdir> --new <libdir> [--shapes FILE] [--reps N] [--json]
#   bench/shape.sh --list [--shapes FILE]        # print "type K M ncols" lines, run nothing
#   bench/shape.sh --dry-run --base D --new D    # print the exact commands, touch nothing
#   bench/shape.sh --self-test                   # fake matvec, crafted WIN/LOSS/TIE, no GPU
#
# --reps N rounds per shape; odd rounds run base then new, even rounds new then base, so N=2 is
# base,new,new,base and N=3 is b,n,n,b,b,n (default 3: a median of three, per docs/PROTOCOL.md §3).
# --shapes FILE is one "type K M [ncols]" per line, # comments, ncols defaults to 1.
# --no-guard skips the card and ldd guards; only the self-test uses it (a busy card is normal then).
# Exits 0 with verdicts, 2 on refusal (contended card, warm card, wrong library set, failed launch).
set -euo pipefail

HERE=$(cd "$(dirname "$0")" && pwd)
. "$HERE/lib.sh"

die() { echo "shape.sh: $*" >&2; exit 2; }
usage() { sed -n '2,31p' "$0" | sed 's/^# \{0,1\}//'; }

MATVEC=${KRAKER_MATVEC:-$HOME/pkgs/src/llama.cpp-p40/build/bin/p40-matvec}
BASE= NEW= SHAPES_FILE= REPS=3 MODE=table GUARD=1 DRY=0 LIST=0 SELF=0

# The shapes that matter for p40-qwen4-35b-a3b Q2_K. The "(control)" entries keep the geometry the
# fork already tuned, so they must come back ~flat: a moving control means the run is not comparable.
DEFAULT_SHAPES=(
    "q8_0 2048 2048"      # 45% of GPU time in the profile: attention/SSM projections
    "q8_0 2048 4096"      # the shape P2 in proposal 01 has to move
    "q8_0 2048 8192"      # tail-insensitive version of the same
    "q8_0 5120 17408"     # (control) the fork's tuned FFN shape
    "q2_K 2048 512"       # expert gate/up, short row: geometry defect is provable here
    "q2_K 2048 1536"      # expert gate/up, the launch that runs half its warps empty
    "q2_K 2048 5120"      # (control) small_m off - warps/rows must not move
    "q4_K 512 2048"       # expert down, short K row
    "q4_K 2048 1536"      # expert down, worst fixed-cost-per-byte bucket (84 GB/s)
    "q4_K 5120 17408"     # (control) rows must stay 4
    "bf16 2048 2048"      # shared expert, no native bf16 on sm_61
    "f32 2048 2048"       # clean ceiling: no dequant work at all
)

# ---------------------------------------------------------------- shapes

shapes() { # -> "type K M ncols" per line; --shapes FILE overrides the defaults
    if [ -z "$SHAPES_FILE" ]; then printf '%s 1\n' "${DEFAULT_SHAPES[@]}"; return 0; fi
    [ -r "$SHAPES_FILE" ] || die "cannot read --shapes file: $SHAPES_FILE"
    local line t k m n
    while IFS= read -r line || [ -n "$line" ]; do
        line=${line%%#*}
        t= k= m= n=
        read -r t k m n <<<"$line" || :
        [ -n "${t:-}" ] || continue
        [ -n "${m:-}" ] || die "$SHAPES_FILE: want 'type K M [ncols]', got: $line"
        printf '%s %s %s %s\n' "$t" "$k" "$m" "${n:-1}"
    done <"$SHAPES_FILE"
}

# ---------------------------------------------------------------- guards

ldcheck() { # libdir -> the libggml-cuda path the loader really opened; dies if LD_LIBRARY_PATH lost
    local got dir
    [ -d "$1" ] || die "not a libdir: $1"
    [ -x "$MATVEC" ] || die "no matvec binary at $MATVEC (set KRAKER_MATVEC)"
    dir=$(cd "$1" && pwd -P)   # absolute, but NOT resolved through the libs' own symlinks
    got=$(LD_LIBRARY_PATH=$dir ldd "$MATVEC" 2>/dev/null | awk '/libggml-cuda\.so/ {print $3; exit}')
    [ -n "$got" ] || die "ldd found no libggml-cuda.so for $MATVEC - is it linked to libggml?"
    case $got in
        "$dir"/*) printf '%s' "$got" ;;
        *) die "LD_LIBRARY_PATH=$dir did not win: libggml-cuda comes from $got.
       Either that dir has no libggml-cuda.so, or the build is GGML_BACKEND_DL=ON and loads the
       backend from the executable's own directory. Point --base/--new at a bin dir that has the
       full lib set (docs/SHAPES.md has the /tmp/bin-base recipe)." ;;
    esac
}

coldcheck() { # refuses a card that is in use or above 30 C (docs/PROTOCOL.md §2)
    kraker_cold_check || die "another llama process is on the card"
    if [ "$HOT" = 1 ]; then
        die "card is at $(kraker_nvsmi temperature.gpu) C; shapes only compare on a cold card (<= 30 C)"
    fi
}

snap() { # -> "temp_c<TAB>clocks_sm", empty fields when nvidia-smi is absent
    local s t c
    s=$(kraker_nvsmi 'temperature.gpu,clocks.sm')
    t=${s%%,*}; t=${t//[!0-9]/}
    c=${s##*,}; c=${c//[!0-9]/}
    printf '%s\t%s' "$t" "$c"
}

parse_gbs() { # matvec stdout -> "us GB/s", empty when the line did not parse
    awk '{for(i=1;i<=NF;i++){if($i=="us")u=$(i-1); if($i=="GB/s")g=$(i-1)}}
         END{if(u!=""&&g!="")print u, g}'
}

# ---------------------------------------------------------------- scoring

score() { # mode meta raw.tsv -> table or JSON on stdout (the only place verdicts are computed)
    python3 - "$1" "$2" "$3" <<'PY'
import json, statistics, sys

mode, meta, path = sys.argv[1], json.loads(sys.argv[2]), sys.argv[3]
shapes, order = {}, []
for line in open(path):
    idx, ty, k, m, nc, arm, rnd, us, gbs, t1, c1, t2, c2 = line.rstrip("\n").split("\t")
    key = (int(idx), ty, int(k), int(m), int(nc))
    if key not in shapes:
        shapes[key] = {"type": ty, "k": int(k), "m": int(m), "ncols": int(nc), "runs": [], "s": {}}
        order.append(key)
    e = shapes[key]
    e["s"].setdefault(arm, []).append(float(gbs))
    e["runs"].append({"round": int(rnd), "arm": arm, "us": float(us), "gbs": float(gbs),
                      "before": {"temp_c": int(t1) if t1.isdigit() else None,
                                 "clocks_sm": int(c1) if c1.isdigit() else None},
                      "after": {"temp_c": int(t2) if t2.isdigit() else None,
                                "clocks_sm": int(c2) if c2.isdigit() else None}})

out = []
for key in order:
    e = shapes[key]
    st, med = {}, {}
    for arm in ("base", "new"):
        v = sorted(e["s"][arm])
        med[arm] = statistics.median(v)
        st[arm] = {"median_gbs": round(med[arm], 2), "samples_gbs": v,
                   "spread_pct": round((v[-1] - v[0]) / med[arm] * 100, 1) if med[arm] else None}
    ratio = med["new"] / med["base"] if med["base"] else 0.0
    bs, ns = st["base"]["spread_pct"], st["new"]["spread_pct"]
    flat = bs is not None and ns is not None and bs < 5 and ns < 5
    # A WIN has to survive the noise floor on both arms; a LOSS is reported as-is (docs/SHAPES.md).
    verdict = "WIN" if ratio >= 1.05 and flat else ("LOSS" if ratio <= 0.95 else "TIE")
    out.append({"type": e["type"], "k": e["k"], "m": e["m"], "ncols": e["ncols"],
                "base": st["base"], "new": st["new"],
                "ratio": round(ratio, 3), "verdict": verdict, "runs": e["runs"]})

def num(x, w=4, d=1):    # spread is None only if a median is 0 GB/s: print it, never crash
    return f"{x:>{w}.{d}f}" if isinstance(x, (int, float)) else f"{'n/a':>{w}}"


if mode == "json":
    print(json.dumps(dict(meta, shapes=out), indent=2))
else:
    print(f'{"shape":<24}{"base GB/s":>10}{"new GB/s":>10}{"ratio":>8}   {"spread b/n":<12}verdict')
    for s in out:
        name = f'{s["type"]} {s["k"]}x{s["m"]} n{s["ncols"]}'
        sp = f'{num(s["base"]["spread_pct"])}/{num(s["new"]["spread_pct"])}'
        print(f'{name:<24}{s["base"]["median_gbs"]:>10.1f}{s["new"]["median_gbs"]:>10.1f}'
              f'{s["ratio"]:>8.3f}   {sp:<12}{s["verdict"]}')
    print("\nWIN: ratio >= 1.05 and both spreads < 5%.  LOSS: ratio <= 0.95 (no spread guard, so")
    print("read the spread column).  TIE: anything else - including a big ratio with a noisy arm.")
    print("Control shapes must read TIE; if one moves, the comparison is broken, not the kernel.")
PY
}

# ---------------------------------------------------------------- self-test

self_test() { # crafted values through the real pipeline: fake matvec, no GPU, no libs
    local d
    d=$(mktemp -d "${TMPDIR:-/tmp}/kraker-shape-selftest.XXXXXX") || die "mktemp failed"
    # shellcheck disable=SC2064 # $d is a local; it must expand now, not when the trap runs
    trap "rm -rf '$d'" EXIT
    mkdir -p "$d/base" "$d/new" "$d/bin"
    : >"$d/base/libggml-cuda.so"
    : >"$d/new/libggml-cuda.so"
    cat >"$d/bin/p40-matvec" <<'FAKE'
#!/usr/bin/env bash
# Fake p40-matvec for bench/shape.sh --self-test: fixed GB/s per (shape, arm), real output format,
# no GPU. The arm arrives as KRAKER_SHAPE_ARM; the last line of each list repeats if asked again.
t=$1 k=$2 m=$3 nc=$4
case "$t $k $m ${KRAKER_SHAPE_ARM:-base}" in
    "q8_0 2048 2048 base") v=(143.0 143.4 142.8) ;;   # +22%, both arms flat  -> WIN
    "q8_0 2048 2048 new")  v=(175.0 175.6 174.9) ;;
    "q2_K 2048 1536 base") v=(123.0 123.5 122.7) ;;   # -11%, both arms flat  -> LOSS
    "q2_K 2048 1536 new")  v=(110.0 109.5 110.4) ;;
    "bf16 2048 2048 base") v=(156.0 156.4 155.8) ;;   # +2.6%                 -> TIE
    "bf16 2048 2048 new")  v=(160.0 160.5 159.6) ;;
    "f32 2048 2048 base")  v=(120.0 120.2 119.9) ;;   # +17% but 17% spread   -> TIE, not WIN
    "f32 2048 2048 new")   v=(140.0 145.0 121.0) ;;
    *) v=(100.0 100.0 100.0) ;;
esac
f="$(dirname "$0")/calls.$t.$k.$m.${KRAKER_SHAPE_ARM:-base}"
c=$(cat "$f" 2>/dev/null || echo 0)
echo $((c + 1)) >"$f"
printf '%-8s K=%-6s M=%-6s n=%-2s %9.2f us %6.1f GB/s\n' \
    "$t" "$k" "$m" "$nc" 50.00 "${v[$((c % ${#v[@]}))]}"
FAKE
    chmod +x "$d/bin/p40-matvec"
    printf 'q8_0 2048 2048\nq2_K 2048 1536\nbf16 2048 2048\nf32 2048 2048\n' >"$d/shapes"
    KRAKER_MATVEC=$d/bin/p40-matvec "$0" --base "$d/base" --new "$d/new" \
        --shapes "$d/shapes" --reps 3 --json --no-guard 2>/dev/null | python3 -c '
import json, sys
got = {"%s %s %s" % (s["type"], s["k"], s["m"]): s for s in json.load(sys.stdin)["shapes"]}
want = {"q8_0 2048 2048": ("WIN", 1.224), "q2_K 2048 1536": ("LOSS", 0.890),
        "bf16 2048 2048": ("TIE", 1.026), "f32 2048 2048": ("TIE", 1.167)}
bad = []
for k, (v, r) in sorted(want.items()):
    s = got.get(k)
    if s is None:
        bad.append(k + ": missing from the JSON")
        continue
    if s["verdict"] != v:
        bad.append("%s: verdict %s, want %s (ratio %.3f)" % (k, s["verdict"], v, s["ratio"]))
    if abs(s["ratio"] - r) > 0.005:
        bad.append("%s: ratio %.4f, want %.3f" % (k, s["ratio"], r))
    if len(s["runs"]) != 6:
        bad.append("%s: %d runs, want 6 (3 rounds x 2 arms)" % (k, len(s["runs"])))
sc = got.get("f32 2048 2048", {"ratio": 0.0, "new": {"spread_pct": 0.0}})
if sc["ratio"] < 1.05 or sc["new"]["spread_pct"] < 5:
    bad.append("f32: ratio %.3f spread %.1f%% - the spread guard, not the ratio, must withhold WIN"
               % (sc["ratio"], sc["new"]["spread_pct"]))
if bad:
    print("self-test FAIL:\n  " + "\n  ".join(bad))
    sys.exit(1)
print("self-test OK: WIN q8_0 2048x2048 1.224, LOSS q2_K 2048x1536 0.890, TIE bf16 1.026,"
      " TIE f32 1.167 withheld by a %.1f%% spread" % sc["new"]["spread_pct"])
' || die "self-test FAILED (see above)"
}

# ---------------------------------------------------------------- main

while [ $# -gt 0 ]; do
    case $1 in
        --base) BASE=$2; shift 2 ;;
        --new) NEW=$2; shift 2 ;;
        --shapes) SHAPES_FILE=$2; shift 2 ;;
        --reps) REPS=$2; shift 2 ;;
        --json) MODE=json; shift ;;
        --list) LIST=1; shift ;;
        --dry-run) DRY=1; shift ;;
        --self-test) SELF=1; shift ;;
        --no-guard) GUARD=0; shift ;;
        -h|--help) usage; exit 0 ;;
        *) die "unknown argument: $1 (try --help)" ;;
    esac
done
[[ $REPS =~ ^[1-9][0-9]*$ ]] || die "--reps wants a positive integer, got: $REPS"

if [ "$SELF" = 1 ]; then self_test; exit 0; fi

SHAPES_TMP=$(mktemp -d "${TMPDIR:-/tmp}/kraker-shape.XXXXXX") || die "mktemp failed"
trap 'rm -rf "$SHAPES_TMP"' EXIT
shapes >"$SHAPES_TMP/shapes"    # not a subshell: a bad --shapes file dies here with its own message
mapfile -t SH <"$SHAPES_TMP/shapes"
[ ${#SH[@]} -gt 0 ] || die "no shapes to run"
if [ "$LIST" = 1 ]; then printf '%s\n' "${SH[@]}"; exit 0; fi
[ -n "$BASE" ] && [ -n "$NEW" ] || die "--base and --new are required (or try --list / --self-test)"

N=${#SH[@]}
RES_BASE=- RES_NEW=-
if [ "$DRY" = 0 ] && [ "$GUARD" = 1 ]; then
    RES_BASE=$(ldcheck "$BASE")
    RES_NEW=$(ldcheck "$NEW")
    coldcheck
fi

if [ "$DRY" = 1 ]; then
    echo "# bench/shape.sh --dry-run: ${N} shapes, --reps ${REPS}, matvec ${MATVEC}"
    i=0
    for s in "${SH[@]}"; do
        i=$((i + 1)); read -r t k m nc <<<"$s"
        echo "# shape ${i}/${N}: ${t} K=${k} M=${m} n=${nc}"
        for ((r = 1; r <= REPS; r++)); do
            if ((r % 2)); then order="base new"; else order="new base"; fi
            for a in $order; do
                if [ "$a" = new ]; then d=$NEW; else d=$BASE; fi
                echo "LD_LIBRARY_PATH=${d} ${MATVEC} ${t} ${k} ${m} ${nc}   # round ${r}, arm ${a}"
            done
        done
    done
    exit 0
fi

echo "shape.sh: base=${BASE} lib=$(kraker_lib_sha "$BASE")" >&2
echo "shape.sh: new =${NEW} lib=$(kraker_lib_sha "$NEW")" >&2
echo "shape.sh: ${N} shapes, --reps ${REPS}, matvec ${MATVEC} ($(sha256sum "$MATVEC" | cut -d' ' -f1))" >&2
[ "$RES_BASE" = - ] || echo "shape.sh: libggml-cuda resolves to ${RES_BASE} (base) / ${RES_NEW} (new)" >&2

RAW=$SHAPES_TMP/runs.tsv
: >"$RAW"

i=0
for s in "${SH[@]}"; do
    i=$((i + 1)); read -r t k m nc <<<"$s"
    for ((r = 1; r <= REPS; r++)); do
        if ((r % 2)); then order="base new"; else order="new base"; fi
        for a in $order; do
            if [ "$a" = new ]; then d=$NEW; else d=$BASE; fi
            s1=$(snap); t1=${s1%%$'\t'*}; c1=${s1##*$'\t'}
            rc=0
            out=$(KRAKER_SHAPE_ARM=$a LD_LIBRARY_PATH=$d "$MATVEC" "$t" "$k" "$m" "$nc" 2>&1) || rc=$?
            s2=$(snap); t2=${s2%%$'\t'*}; c2=${s2##*$'\t'}
            [ "$rc" = 0 ] || die "${a} ${t} ${k} ${m} ${nc} round ${r} exited ${rc}: ${out}"
            us= gbs=
            read -r us gbs <<<"$(printf '%s' "$out" | parse_gbs)" || :
            [ -n "${gbs:-}" ] && [ -n "${us:-}" ] || die "${a} ${t} ${k} ${m} ${nc} round ${r} printed no 'us ... GB/s': ${out}"
            printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' \
                "$i" "$t" "$k" "$m" "$nc" "$a" "$r" "$us" "$gbs" "$t1" "$c1" "$t2" "$c2" >>"$RAW"
            printf '[%s/%s] %-8s K=%-5s M=%-5s n=%-2s r%s %-4s %8s GB/s  %sC/%sMHz -> %sC/%sMHz\n' \
                "$i" "$N" "$t" "$k" "$m" "$nc" "$r" "$a" "$gbs" \
                "${t1:--}" "${c1:--}" "${t2:--}" "${c2:--}" >&2
        done
    done
done

META=$(kraker_json kind=shape-run utc="$(date -u +%Y-%m-%dT%H:%M:%SZ)" reps="$REPS" \
    matvec="$MATVEC" matvec_sha="$(sha256sum "$MATVEC" | cut -d' ' -f1)" \
    base="$BASE" base_lib_sha="$(kraker_lib_sha "$BASE")" base_resolved="$RES_BASE" \
    new="$NEW" new_lib_sha="$(kraker_lib_sha "$NEW")" new_resolved="$RES_NEW" \
    temp_c="$(kraker_nvsmi temperature.gpu)" clocks_sm="$(kraker_nvsmi clocks.sm)" \
    host="$(uname -n)")

[ "$MODE" = json ] || echo
score "$MODE" "$META" "$RAW"
