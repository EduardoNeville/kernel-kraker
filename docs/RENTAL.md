# Renting a card

Status 2026-12-12: `bench/rent/` is a lane, not a fleet. It prices a run, creates or reuses one pod,
runs the same `bench/run.sh` protocol on it, and stops it. **Its default is a dry run that prints
every API call and spends nothing** - the whole lane is testable on this box with no key, which is
the point: nothing here has ever been run against a live account.

The rented card is for **modern-architecture builds** (sm_80+, 24 GB+), not for the P40. Pascal has
no `-lgc` and varies 35-55% run to run (`docs/CALIBRATION.md`), so sm_61 work stays on the card in
the room; what a rental buys is a card whose clock *can* be pinned.

## The five files

| file | job | network? |
|---|---|---|
| `bench/rent/provider.sh` | the only place that knows a provider's API (REST v2). `find`, `create`, `action` | yes, unless `KRAKER_RENT_DRY=1` |
| `bench/rent/up.sh` | create or resume the pod for a combo, idempotent by name `kk-<combo>` | no by default |
| `bench/rent/run.sh` | the on-instance half: pull, fingerprint, lock the clock, run the protocol | no |
| `bench/rent/down.sh` | stop (keeps the disk) or `--terminate` (destroys it) | no by default |
| `bench/rent/cost.sh` | price a run from a dated table; refuse one over budget | never |

`provider.sh` is the only file that calls `curl`, so the lane has exactly one place where a spend
can happen.

## The dry-run contract

`up.sh` and `down.sh` default to a dry run. `up.sh --gpu 3090 --combo p40-qwen4-35b-a3b` prints the
container spec, both the reuse and the create call, the cost, and the startup command, then exits 0
**without opening a socket**. Real spend needs both of these:

    RUNPOD_API_KEY=... bench/rent/up.sh --gpu 3090 --combo p40-qwen4-35b-a3b --yes-i-mean-it

Missing key, missing `--gpu`, missing `--combo`, unknown provider, unknown GPU type: exit 2 with
the missing thing named. There is no partial application of a request, so there is no partial spend.
`--yes-i-mean-it` is the operator's signature; it is never implied by any other flag.

## The cost guard

`up.sh` calls `cost.sh` before it builds a request, in dry run too, because that number is the thing
being agreed to. `cost.sh` prints the wall-clock hours, the rate, the total, and **the price source
with the date it was read**:

    bench/rent/cost.sh --gpu 3090 --hours 8
    cost: runpod community 3090 @ $0.22/GPU-h x 8 h = $1.76
    source: research/07-runpod-ops.md section 1.1 - Runpod pricing page dateModified 2026-12-03; read 2026-12-12
    budget: $5 per combo -> OK (headroom $3.24)

The budget is **$5 per combo** by default: an 8 h first pass on a 3090 is $1.76, on a 4090 $2.72, on
an A100 $9.52 - the last one is refused, and raising `--budget` is a deliberate act, not a default.
Estimate hours from `docs/PROGRAM.md` §5 (3-6 GPU-h without kernel work, 10-17 with). Prices are
list prices from `research/07-runpod-ops.md`, not measurements; the date travels with the number
because a GPU price sheet goes stale in weeks.

## The clock lock is a precondition

On a card that can lock its clock, the protocol **requires** locking it (`docs/PROTOCOL.md` §2).
`bench/rent/run.sh` therefore:

1. reads `clocks.max.sm`, sets `-pm 1`, and tries `nvidia-smi -lgc <max.sm>`;
2. records the outcome, the card and `nvidia-smi -L` into `results/clock-lock-<combo>.json`;
3. **refuses to run the A/B (exit 2) if `-lgc` fails** - it does not fall back to an unlocked run.

That refusal is the difference between this lane and the P40: `-lgc` is "Supported on Volta+"
(`research/07-runpod-ops.md` §3.2), so a P40/P100 in a rented pod cannot be pinned and the honest
answer there is `UNMEASURABLE` at the rig's own resolution, not a run with a bigger invoice. If a
modern card still refuses `-lgc` (driver/VBIOS, not architecture), the run is not made; nothing is
quoted from it.

## The first experiment

    # 0. price it, no key needed
    bench/rent/cost.sh --gpu 3090 --hours 8

    # 1. see exactly what would be created (this is the default, and it is free)
    bench/rent/up.sh --gpu 3090 --combo p40-qwen4-35b-a3b

    # 2. same thing with a key and a signature
    RUNPOD_API_KEY=... bench/rent/up.sh --gpu 3090 --combo p40-qwen4-35b-a3b --hours 8 --yes-i-mean-it

    # 3. on the pod (also what `args` in the spec runs)
    bench/rent/run.sh --combo p40-qwen4-35b-a3b --model /kk/models/<shard-1>.gguf \
        --repo /kk/kk --pull --shape-args "--base /kk/buildA --new /kk/buildB" --gate --push back:/kk/out

    # 4. stop it - then terminate once `results/raw/` is off the pod
    bench/rent/down.sh --combo p40-qwen4-35b-a3b
    bench/rent/down.sh --combo p40-qwen4-35b-a3b --terminate --yes-i-mean-it

`run.sh` writes only `results/raw/<combo>-<utc>.jsonl` (through `bench/run.sh`), so
`python3 bench/report.py` reads a rented run with no converter and no special case. The fingerprint
is `tools/probe.sh --json` on the rented card - the measured stream bandwidth, not the spec sheet
(`docs/HARNESS.md` §0).

## What is UNVERIFIED without a key

Nothing below was checked against a live account. The dry run prints these as `UNVERIFIED` where it
shows them; treat each as a question the first `--yes-i-mean-it` run answers.

| claim | where it bites | what settles it |
|---|---|---|
| `GET /v2/pods` response envelope and pod field names (`data`/`pods`, `id`, `name`) | idempotency: if the shape differs, `find` reports absent and a second pod is created | one `provider.sh find` against a real pod before the first create |
| `POST /v2/pods` response shape (a bare `{"id":...}` vs a wrapper) | `up.sh` reports "create returned no pod id" | one create, read the body |
| `gpu.id` catalogue strings - only `NVIDIA GeForce RTX 4090` and the two H100s are pinned by the research | create returns 422 | `GET /v2/catalog/gpus?include=AVAILABILITY&product=POD` |
| the image `nvidia/cuda:12.8.1-devel-ubuntu22.04` (exists, has `nvcc`, has the right arch) | build fails at step 1 of the run | pull it once; record the digest in the spec |
| **CUDA 12.9 for sm_61** - whether any current image still ships a toolchain that targets Pascal | only matters if a rental is ever asked to build for the P40; it should not be | not needed: modern arch only (sm_80+/sm_89/sm_90) |
| `cloud: "SECURE"` as an enum value (research shows `"COMMUNITY"` only) | create 422 on a Secure request | one A100/4090 Secure create |
| whether a *stopped* pod keeps its container disk | a stop that silently wipes `/kk/build` costs a rebuild and a re-download (`research/07-runpod-ops.md` Unverified 3) | write a file, stop, start, look for it |
| cold start (`create` -> `RUNNING`, image pull included) | the hours estimate in `cost.sh` | timestamps on the first create |
| `allowedCudaVersions` exact matching rejects rather than falls back (documented, unmeasured here) | a pin no host reports is a capacity error, i.e. "no pod", not a wrong-driver pod | one create with a deliberately wrong pin |
| per-host Vast storage/egress rates | the `vast` provider is a stub anyway | not before the provider is written |

## Exit codes and failure handling

`0` done (or dry run printed), `1` `find` found nothing / a protocol run aborted (`bench/run.sh`'s
own exit), `2` refused - missing input, no key, over budget, unknown provider, card cannot lock.
A refusal never leaves a pod running: `up.sh` builds and validates the whole request before the
first call, and `provider.sh` refuses before its first `curl`.
A forgotten pod bills forever (`research/07-runpod-ops.md` §2.5: no idle timeout), which is why
every create carries `stopAt` and `restarts.policy: NEVER`.

*Skipped: the Vast provider (a stub that exits 2, per the lane's `PROVIDER` contract), a usage
report over a results tree, and SSH/exec into a pod - `run.sh` is reached through the container's
`args`, not through `POST /v2/pods/{id}/exec`, whose path the research marks as a `-style op` and
therefore UNVERIFIED. Risk: the first real create may 422 on `gpu.id` or on the Secure enum, and the
cost table is a list price that is only as fresh as 2026-12-12.*
