#!/usr/bin/env bash
# down.sh - stop (default: keeps the disk and volume) or --terminate (destroys them).
#
# STOPPING IS NOT FREE: a stopped pod's volume disk bills at $0.20/GB/mo against $0.10/GB/mo running
# on Runpod (research/07-runpod-ops.md §1.4a), and a stopped pod keeps its machine assignment, so
# stop/start is not a way to draw a different host (§3.1.6). Whether a *stopped* pod keeps its
# container disk is UNVERIFIED (§"Unverified" item 3), so anything not on the volume may be gone.
#
#   down.sh --combo p40-qwen4-35b-a3b [--pod ID] [--terminate] [--yes-i-mean-it]
# Dry run is the default and prints what would be lost. Exit 0, or 2 on a refusal/provider error.
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
die() { printf 'down.sh: %s\n' "$*" >&2; exit 2; }
COMBO= POD_ID= PROVIDER=${PROVIDER:-runpod} TERM=0 YES=0
while [ $# -gt 0 ]; do
    case $1 in
        --combo|--pod|--provider) k=${1#--}; shift; [ $# -gt 0 ] || die "$k needs a value"
            case $k in combo) COMBO=$1 ;; pod) POD_ID=$1 ;; provider) PROVIDER=$1 ;; esac; shift ;;
        --terminate) TERM=1; shift ;;
        --yes-i-mean-it) YES=1; shift ;;
        -h|--help) sed -n '2,10p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
        *) die "unknown argument '$1'" ;;
    esac
done
[ -n "$POD_ID$COMBO" ] || die "need --combo (name kk-<combo>) or --pod <id> - nothing done"
[ "$TERM" = 1 ] && VERB=terminate || VERB=stop
if [ -z "$POD_ID" ]; then
    if [ "$YES" != 1 ]; then
        echo "# lookup: provider.sh find kk-$COMBO"; POD_ID="<id of kk-$COMBO>"
    else
        POD_ID=$(PROVIDER=$PROVIDER "$HERE/provider.sh" find "kk-$COMBO") ||
            die "no pod named kk-$COMBO (already gone? nothing to do)"
    fi
fi
if [ "$TERM" = 1 ]; then
    echo "rent: TERMINATE $POD_ID - this destroys the container disk (build tree, probe binary,"
    echo "  results not copied off), the network volume's contents if one is mounted, and the"
    echo "  machine assignment; a new pod may land on another host. Spent credit stays spent."
else
    echo "rent: STOP $POD_ID - keeps the pod and its host, and keeps billing:"
    echo "  - volume disk \$0.20/GB/mo stopped vs \$0.10 running (§1.4a)"
    echo "  - container disk may be wiped on the next start (UNVERIFIED, Unverified item 3),"
    echo "    so copy results/raw/ off the pod first"
    echo "  - if the host is bad, stop/start will not draw a new one: terminate and create (§3.1.6)"
fi
if [ "$YES" != 1 ]; then
    echo "rent: DRY RUN - nothing stopped (add --yes-i-mean-it to $VERB $POD_ID)"
    exit 0
fi
[ -n "${RUNPOD_API_KEY:-}" ] || die "--yes-i-mean-it given but RUNPOD_API_KEY is unset"
PROVIDER=$PROVIDER "$HERE/provider.sh" action "$POD_ID" "$VERB" || die "$VERB $POD_ID failed"
echo "rent: $VERB sent for $POD_ID"
