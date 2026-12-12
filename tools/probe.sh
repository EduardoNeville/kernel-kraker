#!/usr/bin/env bash
# Card fingerprint + roofline denominator. Run this before any benchmark on a card.
# Wraps the probe from the P40 fork (measured 251 GB/s where the spec sheet says 346).
#   tools/probe.sh [--json]
set -uo pipefail
SRC=${PROBE_SRC:-$HOME/pkgs/src/llama.cpp-p40/tools/p40-matvec/probe.cu}
ARCH=${ARCH:-$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1 | tr -d '.')}
OUT=${PROBE_BIN:-/tmp/kraker-probe}

[ -f "$SRC" ] || { echo "no probe source at $SRC (set PROBE_SRC)" >&2; exit 2; }
echo "== building probe for sm_$ARCH" >&2
nvcc -O3 -arch="sm_$ARCH" -o "$OUT" "$SRC" || exit 1

gpu=$(nvidia-smi --query-gpu=name,memory.total,driver_version,temperature.gpu,clocks.sm,power.limit \
      --format=csv,noheader | head -1)
bw=$("$OUT" | awk '/^BW/ {if ($(NF-1)+0 > m) m=$(NF-1)+0} END {print m}')
dp4a=$("$OUT" | awk '/^DP4A/ {print $(NF-1)}')
fp16=$("$OUT" | awk '/^HFMA2/ {print $5}')
fp32=$("$OUT" | awk '/^FFMA/ {print $5}')

if [ "${1:-}" = "--json" ]; then
    printf '{"gpu":"%s","bw_gbs":%s,"dp4a_tops":%s,"fp16_tflops":%s,"fp32_tflops":%s}\n' \
        "$gpu" "${bw:-0}" "${dp4a:-0}" "${fp16:-0}" "${fp32:-0}"
else
    echo "gpu      : $gpu"
    echo "stream   : ${bw} GB/s   (this is the roofline denominator, not the spec sheet)"
    echo "dp4a     : ${dp4a} TOPS"
    echo "fp16     : ${fp16} TFLOP/s"
    echo "fp32     : ${fp32} TFLOP/s"
fi
