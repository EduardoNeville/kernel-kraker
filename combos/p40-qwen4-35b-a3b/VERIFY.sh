#!/usr/bin/env bash
# VERIFY.sh -- does YOUR P40 build behave like the published p40-qwen4-35b-a3b one?
#   ./VERIFY.sh                                   # defaults: ./models, ./bin, first arm
#   MODEL_DIR=... BIN=... ARM=geom ./VERIFY.sh
# Exit 0 = no mismatch with the publication. Exit 1 = no NVIDIA GPU, or missing/wrong model shards.
# It measures nothing (last section); the published numbers are the ones in results/raw.
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
REPO=$(cd "$HERE/../.." && pwd)
COMBO=$(basename "$HERE")
ARM=${ARM:-$(sed -n 's/^\([^#[:space:]][^:]*\):.*/\1/p' "$HERE/engine-args.txt" 2>/dev/null | head -1)}
ARM=${ARM:-baseline}
MODEL_DIR=${MODEL_DIR:-$HERE/models}
BIN=${BIN:-$HERE/bin}
export MODEL_DIR BIN                      # this combo's bench/golden.sh reads the same two
fail=0
say() { printf '%s\n' "$*"; }
warn() { say "WARN $*"; }
bad() { say "FAIL $*"; fail=1; }

say "== machine ($(uname -srm))"
gpu=$(nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader 2>/dev/null | grep , | head -1)
if [ -z "$gpu" ]; then
    say "FAIL no NVIDIA GPU visible to nvidia-smi -- this combo is a P40 (sm_61, 24 GB) build"
    exit 1
fi
say "   GPU: $gpu"
PROBE_SRC=${PROBE_SRC:-$HOME/pkgs/src/llama.cpp-p40/tools/p40-matvec/probe.cu}
probe=$([ -x "$REPO/tools/probe.sh" ] && [ -f "$PROBE_SRC" ] && "$REPO/tools/probe.sh" --json 2>/dev/null)
[ -n "$probe" ] && say "   measured: $probe" ||
    say "   (stream bandwidth unmeasured: tools/probe.sh needs its .cu source and nvcc)"

# The published hashes are read from results/raw, not written here: a hardcoded copy would drift.
rec=$(python3 - "$REPO" "$ARM" <<'PY'
import glob, json, os, statistics, sys
repo, arm = sys.argv[1], sys.argv[2]
rows = []
for f in sorted(glob.glob(repo + "/results/raw/*.jsonl")):
    for line in open(f, errors="replace"):
        try:
            d = json.loads(line)
        except ValueError:
            continue                     # a run killed mid-write leaves a partial line
        if d.get("model_sha"):
            rows.append(d)
if not rows:
    sys.exit("no ledger line with model_sha under results/raw/")
pick = [d for d in rows if d.get("arm") == arm] or rows
last = pick[-1]
print("model\t%s" % last.get("model"))
print("bytes\t%s" % last.get("model_bytes"))
print("shards\t%s" % (last.get("model_shards") or 1))
for h in str(last["model_sha"]).split(","):
    print("sha\t%s" % h.strip())
for k in ("lib_sha", "engine_commit"):
    print("%s\t%s" % (k, last.get(k) or ""))
tg = [d["tps_tg"] for d in pick if d.get("tps_tg") and d.get("depth", 0) == 0]
pp = [d["tps_pp"] for d in pick if d.get("tps_pp")]
if tg:
    print("tps_tg\t%.2f t/s (median of %d)" % (statistics.median(tg), len(tg)))
if pp:
    print("tps_pp\t%.1f t/s (median of %d)" % (statistics.median(pp), len(pp)))
PY
) || { say "== FAIL no published reference in this bundle (results/raw/*.jsonl)"; exit 1; }
declare -A R=(); SHAS=()
while IFS=$'\t' read -r k v; do case $k in sha) SHAS+=("$v") ;; *) R[$k]=$v ;; esac; done <<<"$rec"

say "== model (published: ${R[shards]} shards, ${R[bytes]} bytes, arm $ARM, sha256 from results/raw)"
[ -d "$MODEL_DIR" ] || MODEL_DIR=$(dirname "${R[model]}")
name=${R[model]##*/} total=0 complete=1
for i in $(seq 1 "${R[shards]}"); do
    f="$MODEL_DIR/$(printf '%s' "$name" | sed -E "s/-0000[0-9]+-of-/-0000$i-of-/")"
    want=${SHAS[$((i - 1))]:-?}
    if [ ! -f "$f" ]; then bad "missing model shard: $f (set MODEL_DIR=...)"; complete=0; continue; fi
    sz=$(stat -c %s "$f"); total=$((total + sz))
    got=$(sha256sum "$f" | cut -d' ' -f1)
    if [ "$got" = "$want" ]; then say "ok   $f ($sz bytes)"
    else bad "wrong shard: $f sha256 $got != published $want"; complete=0; fi
done
if [ "$total" -eq "${R[bytes]}" ]; then say "ok   ${R[shards]} shards, $total bytes (matches the published total)"
else bad "${R[shards]} shards, $total bytes != published ${R[bytes]} bytes"; complete=0; fi

say "== build (published libggml-cuda.so sha256 ${R[lib_sha]:-?}, engine ${R[engine_commit]:-?})"
if [ -x "$BIN/llama-bench" ]; then "$BIN/llama-bench" --version 2>&1 | head -2 | sed 's/^/   /'
else warn "no $BIN/llama-bench (set BIN=<your build>/bin)"; fi
if [ -e "$BIN/libggml-cuda.so" ]; then
    got=$(sha256sum "$(readlink -f "$BIN/libggml-cuda.so")" | cut -d' ' -f1)
    [ "$got" = "${R[lib_sha]}" ] && say "ok   libggml-cuda.so matches the published build" ||
        warn "libggml-cuda.so $got != published ${R[lib_sha]}: you may run a different build, but its numbers are yours, not ours"
else warn "no $BIN/libggml-cuda.so -- a CPU-only build cannot reproduce this combo"; fi

say "== golden fingerprint"
GJSON=$REPO/results/golden.json
[ -f "$HERE/results/golden.json" ] && GJSON=$HERE/results/golden.json
if [ ! -f "$GJSON" ]; then say "   no golden reference in this bundle -- skipping (not a failure)"
elif [ "$complete" = 0 ]; then say "   model incomplete -- skipping the golden run"
elif [ ! -x "$HERE/bench/golden.sh" ]; then warn "golden reference present but $HERE/bench/golden.sh is not"
elif ! out=$("$HERE/bench/golden.sh" 2>/dev/null); then
    warn "golden check did not run (needs $BIN/llama-cli and llama-perplexity)"
elif [ "$out" = "$(cat "$GJSON")" ]; then say "ok   golden tokens and logit hashes match the published build"
else warn "golden fingerprint differs from $GJSON: the same build and driver should be bit-identical, a different build may not be"; fi

say "== published baseline (compare your own bench/run.sh against this; nothing is measured here)"
say "   decode ${R[tps_tg]:-?} at depth 0; prefill ${R[tps_pp]:-?}"
if [ -f "$REPO/bench/expected.json" ]; then
    python3 - "$REPO/bench/expected.json" "$COMBO" <<'PY' | sed 's/^/   gate /'
import json, sys
d = json.load(open(sys.argv[1])).get(sys.argv[2]) or {}
print("ppl %s +/- %s, ops_min %s, kld_max %s" % (d.get("ppl"), d.get("band"),
                                                 d.get("ops_min"), d.get("kld_max")))
PY
fi
say "   This card varies 35-55% between invocations, so a two-minute check cannot measure"
say "   throughput -- it would only describe itself. Run bench/run.sh for your own number."

[ "$fail" -eq 0 ] && say "== no mismatch with the publication" || say "== FAILURES above"
exit "$fail"
