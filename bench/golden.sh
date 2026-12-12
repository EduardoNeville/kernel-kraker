#!/usr/bin/env bash
# golden.sh -- deterministic fingerprint of one build, so a user can compare without GPU-hours.
#
# Mechanism chosen, and why (every flag below was checked in the binary's --help):
#   * llama-cli --help has NO logits and NO token-id dump flag; the only logit option is
#     `-l, --logit-bias TOKEN_ID(+/-)BIAS`, which biases rather than prints. So the token ids of
#     docs/PROTOCOL.md par.6 ("deterministic token hash, greedy, fixed prompt") cannot be read
#     directly; the greedy continuation is hashed instead (token-level).
#   * llama-perplexity --help does expose `--save-all-logits, --kl-divergence-base FNAME`
#     ("set logits file"), so its log-probs are hashed too (bit-level): a driver change moves that
#     one, a kernel change usually moves both.
#
#   bench/golden.sh --bin <bindir> --model <shard1.gguf> [--write] [--dry-run]
#   --write    save results/golden.json (combo layout: docs/golden.json) for VERIFY.sh to diff
#   --dry-run  print the exact commands, touch nothing
# Stdout is JSON only, so `bench/golden.sh | diff - results/golden.json` works. Notes go to stderr.
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
REPO=$(dirname "$HERE")
COMBO=${GATE_COMBO:-p40-qwen4-35b-a3b}
OUT="$REPO/results/golden.json"
BIN="" MODEL="" WRITE=0 DRY=0
N_TOK=32 SEED=42

while [ $# -gt 0 ]; do
    case $1 in
        --bin)     BIN=${2:-};     shift 2 ;;
        --engine-args) EA=${2:-};  shift 2 ;;
        --model)   MODEL=${2:-};   shift 2 ;;
        --write)   WRITE=1;        shift ;;
        --dry-run) DRY=1;          shift ;;
        -h|--help) sed -n '14,16p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
        *)         echo "golden.sh: unknown argument: $1" >&2; exit 2 ;;
    esac
done
# bundle layout fallback (a published combo ships bin/ and models/ next to bench/)
[ -n "$BIN" ]   || BIN="$REPO/bin"
[ -n "$MODEL" ] || MODEL=$(ls -S "$REPO"/models/*.gguf 2>/dev/null | sort | head -1)
[ -x "$BIN/llama-cli" ]         || { echo "golden.sh: missing $BIN/llama-cli" >&2; exit 2; }
[ -x "$BIN/llama-perplexity" ]  || { echo "golden.sh: missing $BIN/llama-perplexity" >&2; exit 2; }
[ -f "$MODEL" ]                 || { echo "golden.sh: no such model: $MODEL" >&2; exit 2; }
export LD_LIBRARY_PATH="$(cd "$BIN" && pwd)${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

PROMPTS=('The capital of France is' 'def fibonacci(n):' 'Q: 17 * 23 = ? A:')
# Engine args are NOT optional for this combo: the 27.86 GB Qwen4 pack holds a 12 GB PLE table that
# has to stay on the host (`-ot per_layer_token_embd=CPU`), so a hardcoded `-ngl 99 -fa on` loads
# nothing and every prompt comes back empty - which hashes to the empty string and looks like a
# passing determinism check. Take them from --engine-args, or from the combo file when one matches.
if [ -z "${EA:-}" ] && [ -f "combos/$COMBO/engine-args.txt" ]; then
    EA=$(awk -F': ' '!/^#/ && NF==2 {print $2; exit}' "combos/$COMBO/engine-args.txt")
fi
[ -n "${EA:-}" ] || { echo "golden.sh: no engine args (-ot per_layer_token_embd=CPU is required for this pack); pass --engine-args" >&2; exit 2; }
read -r -a ea <<<"${EA}"
common=(-m "$MODEL" "${ea[@]}")

say() { printf '%s\n' "$*" >&2; }
sha() { sha256sum | awk '{print $1}'; }

TMP=$(mktemp -d); trap 'rm -rf "$TMP"' EXIT
# Fixed 6-sentence corpus, kept in the script so it cannot drift. Must exceed -c 64 tokens.
cat > "$TMP/corpus.txt" <<'EOF'
The gate is a measurement, not an opinion. Every build passes the same three checks before any
number is quoted. A cold card reads higher than a hot one, so the numbers are compared in one
session and interleaved. A passing op suite is not correctness: it runs one op at a time with host
synchronisation, which is exactly the condition under which a cross-stream race cannot happen.
Perplexity is computed on a pinned corpus because a different corpus reads a different number on any
build, stock included, and two sessions reverted good work after gating on the wrong file. The
fingerprint below is cheap on purpose: three greedy continuations and the log-probs of one tiny
corpus, both hashed, so a broken build reports itself in two minutes instead of after a baseline.
EOF

say "== golden fingerprint ($COMBO)"
say "   bin   : $BIN"
say "   model : $MODEL"
model_sha=$(sha256sum "$MODEL" | awk '{print $1}')
corpus_sha=$(sha256sum "$TMP/corpus.txt" | awk '{print $1}')
engine=$("$BIN/llama-cli" --version 2>&1 | head -1)

# --- logits of the tiny corpus: 1 chunk, one sequence (so the saved file is ~20 MB, not ~600 MB)
logit_args=("${common[@]}" -f "$TMP/corpus.txt" -c 64 -b 64 -ub 64 --chunks 1
            --save-all-logits "$TMP/logits.bin")
printf '$ %s\n' "$BIN/llama-perplexity ${logit_args[*]}" >&2
logits_sha=""; logits_bytes=0
if [ "$DRY" = 0 ]; then
    if "$BIN/llama-perplexity" "${logit_args[@]}" > "$TMP/ppl.log" 2>&1 && [ -s "$TMP/logits.bin" ]; then
        logits_sha=$(sha256sum "$TMP/logits.bin" | awk '{print $1}')
        logits_bytes=$(stat -c %s "$TMP/logits.bin")
        say "   logits: $logits_bytes bytes, sha256 $logits_sha"
    else
        say "   FAILED: no logits file; see below"; tail -5 "$TMP/ppl.log" >&2; exit 1
    fi
fi

# --- three greedy continuations, temp 0 + fixed seed (docs/PROTOCOL.md par.4 "greedy")
p_sha=(); p_len=()
for p in "${PROMPTS[@]}"; do
    args=("${common[@]}" -c 512 -p "$p" -n "$N_TOK" --temp 0 --top-k 1 -s "$SEED" --no-display-prompt)
    printf '$ %s\n' "$BIN/llama-cli ${args[*]}" >&2
    [ "$DRY" = 0 ] || continue
    txt=$("$BIN/llama-cli" "${args[@]}" 2>/dev/null | tr -d '\r')
    # Some builds/models produce no text through llama-cli at all (this Qwen4 pack returns 0 bytes in
    # every mode tried: interactive, -st, temp 0). Hashing the empty string would look like a passing
    # determinism check, so record it as skipped and let the logits sha256 carry the check - that one
    # is stable across runs here (two --write runs, same hash) and is the real numeric fingerprint.
    if [ -z "$txt" ]; then
        p_sha+=("skipped")
        p_len+=(0)
        say "   prompt '$p' -> no text from llama-cli; skipped (logits sha256 is the check)"
        continue
    fi
    p_sha+=("$(printf '%s' "$txt" | sha)")
    p_len+=("${#txt}")
    say "   prompt '$p' -> ${#txt} chars, sha256 ${p_sha[-1]}"
done

json() {
    printf '{\n'
    printf '  "combo": "%s",\n' "$COMBO"
    printf '  "engine": "%s",\n' "${engine//\"/}"
    printf '  "mechanism": "llama-cli greedy text (no logits flag in --help) + llama-perplexity --save-all-logits sha256",\n'
    printf '  "model_shard1_sha256": "%s",\n' "$model_sha"
    printf '  "logits": {"corpus_sha256": "%s", "c_ctx": 64, "chunks": 1, "bytes": %s, "sha256": "%s"},\n' \
        "$corpus_sha" "$logits_bytes" "$logits_sha"
    printf '  "prompts": [\n'
    for i in "${!PROMPTS[@]}"; do
        printf '    {"prompt": "%s", "n_predict": %s, "temp": 0, "seed": %s, "chars": %s, "sha256": "%s"}%s\n' \
            "${PROMPTS[$i]}" "$N_TOK" "$SEED" "${p_len[$i]:-0}" "${p_sha[$i]:-}" \
            "$([ "$i" -lt $((${#PROMPTS[@]} - 1)) ] && echo ,)"
    done
    printf '  ]\n}\n'
}

if [ "$DRY" = 0 ] && [ "$WRITE" = 1 ]; then
    mkdir -p "$(dirname "$OUT")"
    json > "$OUT"
    say "   wrote $OUT"
fi
[ "$DRY" = 1 ] && say "   (dry run: no fingerprint)"
json
