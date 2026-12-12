#!/usr/bin/env bash
# bench/lib.sh - helpers for bench/run.sh. Source it; never execute it directly.
#
# Cold card (docs/PROTOCOL.md §2): a P40 sheds ~10% SM clock under load, so the headline number
# comes from an idle card at <= 30 C. kraker_cold_check refuses to start beside another llama
# process and labels a warm run HOT=1 instead of letting it pass for a baseline.
# Per pass (PROTOCOL §2): the card heats ~4 C per pass from model load alone, so run.sh calls
# kraker_wait_cool before EVERY pass: a hot pass is 10% off, not a regression.
# Interleave (§3): card state drifts, so arms are only comparable as an A,B,B,A ratio inside one
# session. run.sh owns the ordering; this file records what actually happened.
set -uo pipefail
HOT=${HOT:-0}

kraker_json() { # k=v ... -> one JSON object on stdout; numbers/null/bools stay typed
    python3 -c 'import json, sys
d = {}
for a in sys.argv[1:]:
    k, _, v = a.partition("=")
    try:
        v = json.loads(v)
    except Exception:
        pass
    d[k] = v
print(json.dumps(d, sort_keys=True))' "$@"
}

kraker_nvsmi() { # one nvidia-smi field on GPU 0 ("" when nvidia-smi is missing)
    nvidia-smi --query-gpu="$1" --format=csv,noheader,nounits 2>/dev/null | head -1 | sed 's/ *$//'
}

kraker_fingerprint() { # [k=v ...] -> machine fingerprint JSON; extra pairs are appended last
    local -a fp=()
    local p
    for p in name:gpu memory.total:vram_mib driver_version:driver temperature.gpu:temp_c \
             clocks.sm:clocks_sm clocks.mem:clocks_mem power.limit:power_limit_w \
             power.draw:power_draw_w compute_mode:compute_mode persistence_mode:persistence; do
        fp+=( "${p#*:}=$(kraker_nvsmi "${p%:*}")" )
    done
    kraker_json "${fp[@]}" kernel="$(uname -r)" arch="$(uname -m)" host="$(uname -n)" \
        cpu="$(lscpu | sed -n 's/^Model name: *//p' | head -1)" utc="$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$@"
}

kraker_cold_check() { # 0 = idle card (warm ones pass but set HOT=1), 1 = refuse to start
    if pgrep -f 'llama-(bench|cli|server)' >/dev/null 2>&1; then
        echo "REFUSED: another llama process is on the card:" >&2
        pgrep -af 'llama-(bench|cli|server)' >&2
        return 1
    fi
    HOT=0
    local t
    t=$(kraker_nvsmi temperature.gpu)
    if [ "${t:-0}" -gt 30 ]; then
        HOT=1
        echo "WARNING: card is at ${t} C (> 30); this run is labelled hot, not a baseline" >&2
    fi
    return 0
}

kraker_wait_cool() { # max_c [timeout_s] -> 0 when temp <= max_c; 1 = abandon the run
    local max_c=${1:-26} timeout=${2:-600} t waited=0
    while :; do
        t=$(kraker_nvsmi temperature.gpu)
        if [ -z "$t" ]; then
            echo "kraker_wait_cool: no temperature reading (nvidia-smi missing?); cannot prove the card is cold, run abandoned" >&2
            return 1
        fi
        echo "cool: ${t} C (want <= ${max_c} C, ${waited}s of ${timeout}s)" >&2
        if [ "$t" -le "$max_c" ]; then return 0; fi
        if [ "$waited" -ge "$timeout" ]; then
            echo "kraker_wait_cool: run ABANDONED: card stayed above ${max_c} C for ${timeout}s. The card is fine; the numbers would not be a baseline (PROTOCOL §2). Nothing was measured." >&2
            return 1
        fi
        sleep 15
        waited=$((waited + 15))
    done
}

kraker_require_ldpath() { # the fork's RUNPATH points at its build tree, so a copied build can
    local d              # silently load another tree's libggml-cuda; pin the bin dir explicitly
    d=$(cd "$1" && pwd)
    export LD_LIBRARY_PATH="$d${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
}

kraker_shards() { # first shard -> every shard of that split GGUF (else just the file)
    local pat
    pat="$(dirname "$1")/$(basename "$1")"
    [[ $pat == *-00001-of-* ]] && pat="${pat%-00001-of-*}-*-of-*.gguf"
    local out
    out=$(compgen -G "$pat" | sort)
    if [ -n "$out" ]; then printf '%s\n' "$out"; else printf '%s\n' "$1"; fi
}

kraker_model_sha() { # gguf... -> "sha256 bytes path" per shard, then "total bytes"
    local f n b total=0
    for f in "$@"; do
        n=$(sha256sum "$f" | cut -d' ' -f1)
        b=$(stat -c %s "$f")
        total=$((total + b))
        printf '%s %s %s\n' "$n" "$b" "$f"
    done
    printf 'total %s\n' "$total"
}

kraker_lib_sha() { # bindir -> sha256 of libggml-cuda.so through its symlink, or "-"
    [ -e "$1/libggml-cuda.so" ] && sha256sum "$(readlink -f "$1/libggml-cuda.so")" | cut -d' ' -f1 ||
        echo "-"
}

kraker_engine_commit() { # repo -> short HEAD, or "-" when it is not a git tree
    git -C "$1" rev-parse --short HEAD 2>/dev/null || echo "-"
}

kraker_bench_rows() { # llama-bench -o json on stdin -> one row per test:
    python3 -c 'import json, sys   # depth pp tg avg_ts tensor_buft_overrides n_cpu_moe (tab-separated)
d = json.load(sys.stdin)
for t in (d if isinstance(d, list) else [d]):
    print("\t".join(str(t.get(k, "")) for k in
          ("n_depth", "n_prompt", "n_gen", "avg_ts", "tensor_buft_overrides", "n_cpu_moe")))'
}

kraker_rawfile() { # combo utcstamp -> results/raw/<combo>-<stamp>.jsonl, the only writable path
    echo "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/results/raw/$1-$2.jsonl"
}

kraker_combo_args() { # combo [arm] -> that arm's engine args on stdout; file+arm on stderr
    local repo f line name args found=
    repo=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
    f="$repo/combos/$1/engine-args.txt"
    [ -f "$f" ] || { echo "kraker_combo_args: no such combo file: $f" >&2; return 1; }
    while IFS= read -r line || [ -n "$line" ]; do
        line=${line%%#*}
        [ -n "${line//[[:space:]]/}" ] || continue
        name=${line%%:*}
        args=${line#*:}
        name=${name#"${name%%[![:space:]]*}"}; name=${name%"${name##*[![:space:]]}"}
        args=${args#"${args%%[![:space:]]*}"}; args=${args%"${args##*[![:space:]]}"}
        if [ -z "${2:-}" ] || [ "$name" = "$2" ]; then found=$name; break; fi
    done <"$f"
    if [ -z "$found" ]; then
        echo "kraker_combo_args: no arm '${2:-<first>}' in $f (arms: $(sed -n 's/^\([^#[:space:]][^:]*\):.*/\1/p' "$f" | tr '\n' ' '))" >&2
        return 1
    fi
    echo "engine-args: $f (arm $found)" >&2
    printf '%s' "$args"
}

kraker_record() { # file k=v ... -> append exactly one JSON line (creates nothing else)
    local f=$1
    shift
    kraker_json "$@" >>"$f"
}
