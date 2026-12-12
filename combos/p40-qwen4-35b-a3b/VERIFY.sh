#!/usr/bin/env bash
# VERIFY.sh -- does YOUR P40 build behave like the published p40-qwen4-35b-a3b one?
#   ./VERIFY.sh [MODEL_DIR=... BIN=... ARM=geom] -- defaults: ./models, ./bin, first arm
# Exit 0 = no mismatch; exit 1 = no NVIDIA GPU or a missing/wrong model shard. Measures nothing.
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
[ -n "$gpu" ] || { say "FAIL no NVIDIA GPU visible to nvidia-smi -- this combo is a P40 (sm_61, 24 GB) build"; exit 1; }
say "   GPU: $gpu"
PROBE_SRC=${PROBE_SRC:-$HOME/pkgs/src/llama.cpp-p40/tools/p40-matvec/probe.cu}
probe=$([ -x "$REPO/tools/probe.sh" ] && [ -f "$PROBE_SRC" ] && "$REPO/tools/probe.sh" --json 2>/dev/null)
say "   probe: ${probe:-(none: tools/probe.sh needs its .cu source and nvcc)}"

# Published hashes are read from results/raw, never written here: a hardcoded copy would drift.
rec=$(python3 - "$REPO" "$ARM" <<'PY'
import glob, json, sys

def load(f):                            # a run killed mid-write leaves a partial last line
    for line in open(f, errors="replace"):
        try:
            yield json.loads(line)
        except ValueError:
            pass

rows = [d for f in sorted(glob.glob(sys.argv[1] + "/results/raw/*.jsonl")) for d in load(f)
        if d.get("model_sha")]
if not rows:
    sys.exit("no ledger line with model_sha under results/raw/")
last = ([d for d in rows if d.get("arm") == sys.argv[2]] or rows)[-1]
out = [("model", last.get("model")), ("bytes", last.get("model_bytes")),
       ("shards", last.get("model_shards") or 1), ("lib_sha", last.get("lib_sha")),
       ("engine_commit", last.get("engine_commit"))]
out += [("sha", h.strip()) for h in str(last["model_sha"]).split(",")]
print("\n".join("%s\t%s" % kv for kv in out))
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
    [ "$got" = "$want" ] && say "ok   $f ($sz bytes)" ||
        { bad "wrong shard: $f sha256 $got != published $want"; complete=0; }
done
[ "$total" -eq "${R[bytes]}" ] && say "ok   ${R[shards]} shards, $total bytes (matches the published total)" ||
    { bad "${R[shards]} shards, $total bytes != published ${R[bytes]} bytes"; complete=0; }

say "== build (published libggml-cuda.so sha256 ${R[lib_sha]:-?}, engine ${R[engine_commit]:-?})"
if [ -x "$BIN/llama-bench" ]; then "$BIN/llama-bench" --version 2>&1 | head -2 | sed 's/^/   /'
else warn "no $BIN/llama-bench (set BIN=<your build>/bin)"; fi
if [ -e "$BIN/libggml-cuda.so" ]; then
    got=$(sha256sum "$(readlink -f "$BIN/libggml-cuda.so")" | cut -d' ' -f1)
    [ "$got" = "${R[lib_sha]}" ] && say "ok   libggml-cuda.so matches the published build" ||
        warn "libggml-cuda.so $got != published ${R[lib_sha]}: you may run another build, but its numbers are yours, not ours"
else warn "no $BIN/libggml-cuda.so -- a CPU-only build cannot reproduce this combo"; fi

# The reference fingerprints one tiny workload (1 chunk, -c 64): same logits file, same bytes.
# It is NOT a bit-identity proof at 4096 context -- two identical runs there already differ (KLD 0.021).
say "== golden fingerprint"
GJSON=$REPO/results/golden.json
[ -f "$HERE/results/golden.json" ] && GJSON=$HERE/results/golden.json
if [ ! -f "$GJSON" ]; then say "   no golden reference in this bundle -- skipping (not a failure)"
elif [ "$complete" = 0 ]; then say "   model incomplete -- skipping the golden run"
elif [ ! -x "$HERE/bench/golden.sh" ]; then warn "golden reference present but $HERE/bench/golden.sh is not"
elif ! out=$("$HERE/bench/golden.sh" 2>/dev/null); then
    warn "golden check did not run (needs $BIN/llama-cli and $BIN/llama-perplexity)"
else
    verdict=$(GOT=$out python3 - "$GJSON" <<'PY'
import json, os, sys
ref, got = json.load(open(sys.argv[1])), json.loads(os.environ["GOT"])
diff = [k for k in ("combo", "model_shard1_sha256") if ref.get(k) != got.get(k)]
diff += ["logits." + k for k in ("sha256", "bytes", "corpus_sha256", "c_ctx")
         if ref.get("logits", {}).get(k) != got.get("logits", {}).get(k)]
for i, (a, b) in enumerate(zip(ref.get("prompts", []), got.get("prompts", [])), 1):
    if a.get("sha256") in ("skipped", None) or b.get("sha256") in ("skipped", None):
        continue      # llama-cli returns no text for this pack: the logits hash is the check
    if a["sha256"] != b["sha256"]:
        diff.append("prompt %d" % i)
print("ok" if not diff else "differs in " + ", ".join(diff))
PY
)
    case $verdict in
        ok) say "ok   golden logits sha256 matches (1 chunk, -c 64; prompts skipped by design)" ;;
        *)  warn "golden $verdict -- a different build may differ; this is a fingerprint of that one small workload" ;;
    esac
fi

say "== published baseline: gates from bench/expected.json; t/s medians in RESULTS.md"
say "   compare your own bench/run.sh against them -- nothing is measured here:"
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
