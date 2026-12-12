#!/usr/bin/env bash
# up.sh - create or resume the pod for one combo. DRY RUN IS THE DEFAULT: it prints the exact API
# calls, the container spec and the startup command, and makes no network call at all.
# Real spend needs BOTH --yes-i-mean-it AND RUNPOD_API_KEY in the env; either missing exits 2.
# Idempotent by pod name kk-<combo>: an existing pod of that name is reused, never duplicated.
#   up.sh --gpu 3090 --combo p40-qwen4-35b-a3b [--provider runpod] [--cloud community|secure]
#         [--image REF] [--cuda 12.8] [--disk 40] [--volume VOL_ID] [--hours 8] [--budget 5]
#         [--startup CMD] [--yes-i-mean-it]
# Exit: 0 dry run printed, or pod created/reused; 2 missing input, over budget, provider error.
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
die() { printf 'up.sh: %s\n' "$*" >&2; exit 2; }
GPU= COMBO= PROVIDER=${PROVIDER:-runpod} CLOUD=COMMUNITY IMAGE=${IMAGE:-nvidia/cuda:12.8.1-devel-ubuntu22.04}
CUDA=${CUDA:-12.8} DISK=40 VOLUME= HOURS=8 BUDGET=5 STARTUP= YES=0
while [ $# -gt 0 ]; do
    case $1 in
        --gpu|--combo|--provider|--cloud|--image|--cuda|--disk|--volume|--hours|--budget|--startup)
            k=${1#--}; shift; [ $# -gt 0 ] || die "--$k needs a value"
            case $k in gpu) GPU=$1 ;; combo) COMBO=$1 ;; provider) PROVIDER=$1 ;; cloud) CLOUD=$1 ;;
                image) IMAGE=$1 ;; cuda) CUDA=$1 ;; disk) DISK=$1 ;; volume) VOLUME=$1 ;;
                hours) HOURS=$1 ;; budget) BUDGET=$1 ;; startup) STARTUP=$1 ;; esac
            shift ;;
        --yes-i-mean-it) YES=1; shift ;;
        -h|--help) sed -n '2,10p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
        *) die "unknown argument '$1'" ;;
    esac
done
# Fail closed, all of it, before a request is built: a half-specified pod is a partial spend.
[ -n "$GPU" ] || die "--gpu required (e.g. 3090) - nothing done, nothing spent"
[ -n "$COMBO" ] || die "--combo required (e.g. p40-qwen4-35b-a3b) - nothing done, nothing spent"
CLOUD=$(printf '%s' "$CLOUD" | tr 'a-z' 'A-Z')
case $CLOUD in COMMUNITY|SECURE) ;; *) die "--cloud community|secure" ;; esac
case $PROVIDER in runpod) ;; vast) die "provider 'vast' is a placeholder (see provider.sh)" ;;
                *) die "unknown provider '$PROVIDER'" ;; esac
case $DISK in ''|*[!0-9]*) die "--disk must be a whole number of GB" ;; esac
# GPU type -> catalogue id (`gpu.id` is the catalogue string, not a slug: §2.3). UNVERIFIED except
# the 4090 and H100 PCIe, which §2.3/§3.1 pin; the rest follow that pattern and must be checked
# against GET /v2/catalog/gpus before --yes-i-mean-it, otherwise create 422s.
gpu_id() {
    case $(printf '%s' "$1" | tr 'a-z' 'A-Z') in
        3090) echo 'NVIDIA GeForce RTX 3090' ;;            # UNVERIFIED
        A5000) echo 'NVIDIA RTX A5000' ;;                  # UNVERIFIED
        4090) echo 'NVIDIA GeForce RTX 4090' ;;
        A6000) echo 'NVIDIA RTX A6000' ;;                  # UNVERIFIED
        5090) echo 'NVIDIA GeForce RTX 5090' ;;            # UNVERIFIED
        L40S) echo 'NVIDIA L40S' ;;                        # UNVERIFIED
        A100) echo 'NVIDIA A100 PCIe' ;;                   # UNVERIFIED (vs SXM, §3.1)
        H100) echo 'NVIDIA H100 PCIe' ;;
        *) echo '' ;;
    esac
}
GPU_ID=$(gpu_id "$GPU")
[ -n "$GPU_ID" ] || die "unknown GPU type '$GPU' (3090 a5000 4090 a6000 5090 l40s a100 h100)"
# The cost guard runs before anything is created, dry run included: it is the number being agreed
# to, and cost.sh exits 2 over budget, which refuses the whole call.
"$HERE/cost.sh" --gpu "$GPU" --hours "$HOURS" --budget "$BUDGET" --provider "$PROVIDER" \
    --cloud "$(printf '%s' "$CLOUD" | tr 'A-Z' 'a-z')" || exit 2
NAME="kk-$COMBO"
STOPAT=$(date -u -d "+$HOURS hours" +%Y-%m-%dT%H:%M:%SZ 2>/dev/null) || die "date -u -d unsupported"
STARTUP=${STARTUP:-/kk/kk/bench/rent/run.sh --combo $COMBO --repo /kk/kk --pull --gate}
# mounts.persistent is mutually exclusive with network/global; <=4 volumes, same DC (§2.3).
MOUNT=''
[ -n "$VOLUME" ] && MOUNT="\"mounts\":{\"network\":[{\"volumeId\":\"$VOLUME\",\"path\":\"/kk\"}],"
# restarts NEVER: a crashed kernel must not silently restart and re-bill (§2.3). stopAt: no idle
# timeout exists and a forgotten pod bills forever (§2.5).
BODY=$(printf '{"name":"%s","image":"%s","gpu":{"id":"%s","count":1,"allowedCudaVersions":["%s"]},' \
        "$NAME" "$IMAGE" "$GPU_ID" "$CUDA"
       printf '"cloud":"%s","disk":%s,"args":"%s","env":{"KK_CARD":"%s","KK_COMBO":"%s"},%s' \
        "$CLOUD" "$DISK" "$STARTUP" "$GPU" "$COMBO" "$MOUNT"
       printf '"stopAt":"%s","restarts":{"policy":"NEVER"}}' "$STOPAT")
if [ "$YES" != 1 ]; then
    echo "rent: DRY RUN - nothing is created, no network call is made, \$0 spent"
    echo "  provider : $PROVIDER ($CLOUD)"
    echo "  pod name : $NAME   (idempotency key: an existing pod of this name is reused)"
    echo "  gpu      : $GPU -> $GPU_ID"
    echo "  image    : $IMAGE   (CUDA pin $CUDA; UNVERIFIED: tag not pulled here, record the digest)"
    echo "  disk     : $DISK GB container"${VOLUME:+", volume $VOLUME at /kk"}
    echo "  hours    : $HOURS (stopAt $STOPAT)"
    echo "  startup  : $STARTUP"
    echo "--- step 1: reuse or create (both calls printed; exactly one runs) ---"
    echo "# reuse branch: if this lists $NAME, its id is reused and no pod is created"
    PROVIDER=$PROVIDER KRAKER_RENT_DRY=1 "$HERE/provider.sh" find "$NAME"
    echo "# create branch: only when find prints no id"
    PROVIDER=$PROVIDER KRAKER_RENT_DRY=1 "$HERE/provider.sh" create <<<"$BODY"
    echo "--- step 2: container spec (the POST /v2/pods body) ---"
    printf '%s\n' "$BODY" | python3 -m json.tool 2>/dev/null || printf '%s\n' "$BODY"
    echo "--- next: docs/RENTAL.md ---"
    echo "  up.sh --gpu $GPU --combo $COMBO --yes-i-mean-it     # this, with a key, spends money"
    echo "  run.sh --combo $COMBO --model <shard-1.gguf> --pull --gate   # runs on the pod"
    echo "  down.sh --combo $COMBO                              # stop it afterwards"
    exit 0
fi
[ -n "${RUNPOD_API_KEY:-}" ] || die "--yes-i-mean-it given but RUNPOD_API_KEY is unset - refusing"
if pid=$(PROVIDER=$PROVIDER "$HERE/provider.sh" find "$NAME"); then
    echo "rent: REUSE $NAME -> $pid (no second pod, no new spend beyond its own billing)"
    PROVIDER=$PROVIDER "$HERE/provider.sh" action "$pid" start || die "start $pid failed"
    exit 0
fi
echo "rent: no pod named $NAME - creating"
pid=$(printf '%s' "$BODY" | PROVIDER=$PROVIDER "$HERE/provider.sh" create) || die "create failed"
[ -n "$pid" ] || die "create returned no pod id - check the response shape (UNVERIFIED)"
echo "rent: CREATE $NAME -> $pid"
echo "rent: provisioning is async (PROVISIONING -> STARTING -> RUNNING); poll GET /v2/pods/$pid"
