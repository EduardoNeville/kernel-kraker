#!/usr/bin/env bash
# bench/rent/provider.sh - the only file in bench/rent/ that knows a provider's API, so the lane has
# exactly one place where a spend can happen. REST v2, research/07-runpod-ops.md §2.2:
#   GET  /v2/pods                                       list pods            verified
#   POST /v2/pods                                       create -> 201        verified
#   POST /v2/pods/{id}/action {"action":"start"|"stop"|"terminate"}          verified
#   (DELETE /v2/pods/{id} is the documented terminate alternative; not used here.)
#   provider.sh find <name> | create < spec.json | action <id> <start|stop|terminate>
# Env: PROVIDER=runpod|vast (required), RUNPOD_API_KEY (required unless KRAKER_RENT_DRY=1),
#      KRAKER_RENT_DRY=1 prints the curl call instead of making it.
# Exit: 0 ok, 1 find=absent, 2 misuse / not implemented / provider error. Everything is refused
# before any curl when the provider, the verb or the key is missing - no partial spend.
set -uo pipefail
BASE=https://api.runpod.io/v2
die() { printf 'provider.sh: %s\n' "$*" >&2; exit 2; }
DRY=${KRAKER_RENT_DRY:-0}
[ -n "${PROVIDER:-}" ] || die "no PROVIDER set (runpod|vast) - nothing done, nothing spent"
case $PROVIDER in
    runpod) ;;
    vast) die "provider 'vast' is not implemented (research/07-runpod-ops.md §1.2 is prices only)" ;;
    *) die "unknown PROVIDER '$PROVIDER' (runpod|vast)" ;;
esac
[ "$DRY" = 1 ] || [ -n "${RUNPOD_API_KEY:-}" ] || die "RUNPOD_API_KEY not set - refusing to spend"
# rp METHOD PATH [body] -> response body on stdout. -f makes a 4xx nonzero, so a capacity error
# (400 capacity / 402 no balance / 409 limit, §2.3) is never read as a created pod.
rp() {
    local m=$1 p=$2 b=${3:-}
    if [ "$DRY" = 1 ]; then
        printf 'curl -sS -f -X %s -H "Authorization: Bearer $RUNPOD_API_KEY"%s %s%s\n' "$m" \
            "${b:+ -H 'Content-Type: application/json' --data-binary '$b'}" "$BASE" "$p"
        return 0
    fi
    local a=(-sS -f -X "$m" -H "Authorization: Bearer $RUNPOD_API_KEY")
    [ -n "$b" ] && a+=(-H 'Content-Type: application/json' --data-binary "$b")
    curl "${a[@]}" "$BASE$p"
}
# UNVERIFIED: §2.2 pins the list path, not the response envelope or the pod field names. Accepts a
# bare array or a data/pods wrapper carrying id/name; if the live shape differs, find reports absent
# and up.sh creates a second pod - check `provider.sh find` against one real pod before spending.
pod_id() {
    printf '%s' "$2" | python3 -c '
import json, sys
d = json.load(sys.stdin)
pods = d if isinstance(d, list) else (d.get("data") or d.get("pods") or [])
print(next((p.get("id", "") for p in pods if p.get("name") == sys.argv[1]), ""))
' "$1"
}
case ${1:-} in
    find)
        [ -n "${2:-}" ] || die "find needs a pod name"
        [ "$DRY" = 1 ] && { rp GET /pods; exit 0; }
        out=$(rp GET /pods) || die "GET /v2/pods failed (key? balance? rate limited?)"
        id=$(pod_id "$2" "$out")
        if [ -n "$id" ]; then printf '%s\n' "$id"; else exit 1; fi
        ;;
    create)
        body=$(cat)
        [ -n "$body" ] || die "create needs a pod spec JSON on stdin"
        [ "$DRY" = 1 ] && { rp POST /pods "$body"; exit 0; }
        resp=$(rp POST /pods "$body") || die "POST /v2/pods failed: ${resp:-no body}"
        # UNVERIFIED: create response shape - §2.3 verifies status 201, not the wrapper.
        printf '%s' "$resp" | python3 -c '
import json, sys
d = json.load(sys.stdin)
d = d.get("data", d) if isinstance(d, dict) else d
print(d.get("id", "") if isinstance(d, dict) else "")
'
        ;;
    action)
        id=${2:-}; verb=${3:-}
        [ -n "$id" ] && [ -n "$verb" ] || die "action needs <id> <start|stop|terminate>"
        case $verb in start|stop|terminate) ;; *) die "unknown action '$verb'" ;; esac
        rp POST "/pods/$id/action" "{\"action\":\"$verb\"}" >/dev/null ;;
    *)
        die "usage: provider.sh find <name> | create < spec.json | action <id> <start|stop|terminate>" ;;
esac
