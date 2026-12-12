#!/usr/bin/env bash
# cost.sh - price a run from a dated table, and refuse one over budget. No network call, no key.
# Prices are LIST prices from research, not measurements:
#   Runpod column: research/07-runpod-ops.md §1.1, pricing page dateModified 2026-12-03
#   Vast column  : §1.2, cheapest live listing read 2026-12-12 (per-host, so not a quote)
# Re-read the provider page before quoting a total publicly; the read date is printed with it.
#   cost.sh --gpu 3090 --hours 8 [--provider runpod|vast] [--cloud community|secure] [--budget 5]
# Exit 0 under budget, 2 over budget or on a card the table does not have (fail closed).
set -uo pipefail
PRICE_READ=2026-12-12
die() { printf 'cost.sh: %s\n' "$*" >&2; exit 2; }
# gpu  runpod_community  runpod_secure  vast_cheapest   ($/GPU-hour, on-demand)
TABLE=(
    '3060  -      -     0.05'
    'p40   -      -     0.11'   # no longer on Runpod's sheet (§1.1): legacy lane is Vast only
    'p100  -      -     0.07'   # aggregator-only price (§1.2), UNVERIFIED at the provider
    'a4000 -      -     0.09'
    '3090  0.22   0.50  0.16'
    'a5000 0.16   0.27  0.51'
    '4090  0.34   0.89  0.31'
    'a6000 0.33   0.69  0.40'
    '5090  0.69   1.39  0.44'
    'l40s  0.79   1.09  0.60'
    'a100  1.19   2.09  0.80'
    'h100  1.99   2.89  1.60'
    'h200  3.59   5.29  3.76'
)
GPU= HOURS= BUDGET=5 PROVIDER=runpod CLOUD=community
while [ $# -gt 0 ]; do
    case $1 in
        --gpu|--hours|--wall-clock|--budget|--provider|--cloud) k=${1#--}; shift
            [ $# -gt 0 ] || die "$k needs a value"
            case $k in gpu) GPU=$1 ;; hours|wall-clock) HOURS=$1 ;; budget) BUDGET=$1 ;;
                       provider) PROVIDER=$1 ;; cloud) CLOUD=$1 ;; esac
            shift ;;
        -h|--help) sed -n '2,9p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
        *) die "unknown argument '$1'" ;;
    esac
done
[ -n "$GPU" ] || die "--gpu required (nothing priced, nothing spent)"
case $HOURS in ''|*[!0-9.]*) die "--hours must be a number ($HOURS)" ;; esac
case $BUDGET in ''|*[!0-9.]*) die "--budget must be a number ($BUDGET)" ;; esac
case $PROVIDER in runpod) case $CLOUD in community|secure) ;; *) die "--cloud community|secure" ;; esac ;;
                vast) ;; *) die "unknown provider '$PROVIDER' (runpod|vast)" ;; esac
row=$(printf '%s\n' "${TABLE[@]}" | awk -v g="$GPU" '$1==g')
[ -n "$row" ] || die "no price for GPU '$GPU' (table has: $(printf '%s\n' "${TABLE[@]}" | awk '{printf "%s ", $1}'))"
set -- $row
if [ "$PROVIDER" = vast ]; then
    RATE=$4; LABEL="vast cheapest live"
    SRC="research/07-runpod-ops.md section 1.2 - Vast marketplace, cheapest live listing (per-host)"
    [ "$RATE" != '-' ] || die "Vast has no listing for '$GPU' in the table"
else
    [ "$CLOUD" = secure ] && RATE=$3 || RATE=$2
    [ "$RATE" != '-' ] || die "'$GPU' is not on the Runpod price sheet ($CLOUD) - see section 1.1"
    LABEL="runpod $CLOUD"
    SRC="research/07-runpod-ops.md section 1.1 - Runpod pricing page dateModified 2026-12-03"
fi
read -r TOTAL OVER <<EOF
$(awk -v h="$HOURS" -v r="$RATE" -v b="$BUDGET" 'BEGIN {
    t = h * r; printf "%.2f %d\n", t, (t > b + 0.000001) }')
EOF
printf 'cost: %s %s @ $%s/GPU-h x %s h = $%s\nsource: %s; read %s\n' \
    "$LABEL" "$GPU" "$RATE" "$HOURS" "$TOTAL" "$SRC" "$PRICE_READ"
if [ "$OVER" = 1 ]; then
    printf 'budget: $%s per combo -> REFUSED, estimate $%s exceeds it (raise --budget deliberately)\n' \
        "$BUDGET" "$TOTAL" >&2
    exit 2
fi
printf 'budget: $%s per combo -> OK (headroom $%s)\n' "$BUDGET" \
    "$(awk -v b="$BUDGET" -v t="$TOTAL" 'BEGIN { printf "%.2f", b - t }')"
