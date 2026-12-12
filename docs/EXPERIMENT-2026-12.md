# Experiment 2026-12 — first rented-hardware run: RTX 3090 + Qwen4-35B-A3B

Spec, not a report. Written 2026-12-13: someone with a RunPod key can execute this without deciding
anything. Every number carries its source; `est` = estimate, not measurement. Cited short: **PROGRAM**
`docs/PROGRAM.md` · **CAL** `docs/CALIBRATION.md` · **PROTO** `docs/PROTOCOL.md` · **GATES** `docs/GATES.md` ·
**HARNESS** `docs/HARNESS.md` · **PROFILE** = `combos/p40-qwen4-35b-a3b/docs/PROFILE-2026-12-12.md`, **P01..P04** =
`combos/p40-qwen4-35b-a3b/docs/proposals/` · **07** `research/07-runpod-ops.md` · **09** `research/09-demand.md`.

## 1. Card choice, and why this one

The card we own cannot answer the question: a P40 cannot be clock-locked (`nvidia-smi -lgc 1531` →
*"Setting locked GPU clocks is not supported"*, CAL), its per-shape spread is 17-46% with a paired median
ratio of 1.058 at 44% spread on identical code (CAL §1), so the measured resolution is ~15% per shape and
~14% end-to-end against a 5-8% harness floor (CAL §2.1), and KLD sees nothing below ~0.03 (0.021 at one
chunk on two runs of the same build, CAL §5). Every hypothesis in §2 is a 2-16% effect.

**Chosen: RTX 3090 24 GB, $0.22/h Community, $0.50/h Secure** (07 §1.1, price page 2026-12-03, read
2026-12-12): the most liquid used card (769 eBay sales/30d, 2,346 Vast listings at 82% rented, 0.35-0.39%
Steam; 09 §4-§5), build #1 in the demand ranking (09 §5), with a number to reproduce on this exact model —
168 t/s (PROGRAM §3). What the spec requires: **24 GB** (GPU-side residency 15.82 GB = 27.9 GB pack −
12.08 GB PLE gather, PROGRAM §3, plus 0.64 GB KV at 32k bf16 and 1-2 GB buffers) so the same pack fits
with the same config; and **`nvidia-smi -lgc` exiting 0 with `clocks.sm` flat within 2%** (`-lgc` is Volta+,
07 §3.2; this is Ampere sm_86, PROGRAM §1.1) — if the lock fails, calibration only, nothing in §6 published.
Fallback **A5000 24 GB, $0.16/h** (07 §1.1): cheaper per GB/s (0.16/768 vs 0.22/936 = $0.21 vs $0.24
`est`) but no Steam presence, no reference number, 768 GB/s lowering every roofline here ~18% — so its
ratios are re-derived, never copied.

## 2. The three hypotheses, ranked

### H1 — the three geometry constants together (P01) — rank 1

One patch, three constants: `q2_K` warps 4→2 at few rows, `q8_0` rows 2→4 when the K row is short
(≤2560 B), `q4_K` rows 4→8 on the short-K path (P01 §4-§5, P2/P1/P3). Predicted **+6..16% per shape,
end-to-end unknown**: 143→175-200 GB/s on the 45.3%-of-GPU-time bucket (P01 §2), ceiling −5.7 ms/token
on the P40 (P01 §5).

**Precondition G0, no GPU, 1-2 h agent time:** the measurement variants compile only when
`__CUDA_ARCH_LIST__ == 610` (`kraker-geom.h:19`, `mmvq.cu:700-709`), and a modern-arch build takes the
*generic* table (`mmvq.cu:719`, `:878`) — so the three constants go into the generic arm of a **second
build**. Two builds, no env knob: what `shape.sh --base/--new` already does. Not done before the pod
starts ⇒ H1 is not runnable, its slot goes to H2.

| | kernel level | end-to-end |
|---|---|---|
| instrument | `bench/shape.sh --base build-base/bin --new build-geom/bin --reps 3` (default 12-shape list, 4 controls) | `KRAKER_PARTNER_BIN=build-base/bin bench/run.sh --depths 0 --reps 5 --interleave geom` |
| pass | `q8_0 2048x4096` ≥1.10, `q2_K 2048x1536` ≥1.08, `q4_K 2048x1536` ≥1.15, 4 controls TIE (0.95-1.05), both spreads <5% | ratio ≥1.05, both spreads <5%, every pass `pass_cold=true` (CAL §3) |
| samples | 3 rounds/shape = 6 invocations, ~5 s/shape ⇒ ~1 min card time (CAL §2.1) | A,B,B,A = 4 passes, `-r 5` each. Shape WIN with e2e 1.02-1.05 and spreads <3% = **TIE**: patch to `patches/candidates/`, MATRIX does not carry it |
| wall clock | 0.3 GPU-h | 0.7 GPU-h `est` (4 × ~2.5 min incl. 70-140 s load at 200-400 MB/s, 07 §4.3) |

### H2 — `hc_ffn` bf16 → q8_0 in the pack (P02) — rank 2

Re-quantise the 80 `hc_ffn_down_inject` + `hc_ffn_up` tensors: **−158.5 MB/token of the 3.093 GB
roofline** (P02 §5), i.e. 2.934 GB/token, ceiling 81.2→85.6 t/s on the P40 and 303→320 t/s at 936 GB/s
`est`. Predicted **+2-4%**, not the 5.3% the byte arithmetic promises: q8_0 makes `hc_ffn_up`'s rows
smaller (512→272 B) while the block still does one row (P02 §5). Pack built **on CPU, no card, 10-20 min**
(P02 §4). Arch note: bf16 is conversion-free on Ampere (≥ Ampere per P02 §3.2) but `hc_ffn_up` was
overhead-bound on the *shape*, not the dtype — the prediction carries, the q8_0 risk carries harder.

| | value |
|---|---|
| instrument | one cold card, one process: `llama-bench -m <A> -m <B> -r 10 -p 0 -n 128` (P02 §4), corroborated by `bench/run.sh` A,B,B,A across the two packs; ABBA only if the two blocks disagree — 0.6 GPU-h speed `est` (gates counted in §4 S4) |
| pass | bytes/token 2.934 GB confirmed, **KLD ≤ `kld_max`**, ratio ≥1.00 (no regression). +2-4% **cannot be a WIN** under the 1.05 rule, so H2 is TIE-or-LOSS by construction: the published claim is the byte reduction plus a non-regression, never a speedup |

### H3 — nothing else. Killed, do not re-open

| lane | why dead | source |
|---|---|---|
| launch-count fusion | expert loop is **already fused**: 3 launches/layer, the 7 aggregation adds are one `moe_weighted_reduction_f32` at **40.6/token** | P03 §2, P04 §3 |
| HC chain fusion (`dsv4_hc_pre/post`) | **3% of GPU time** (1.5 + 1.5); the GEMMs already sit in the matvec rows | PROFILE item 5 |
| GDN recurrence fusion | **2.3% of GPU time**, 30 calls/token at 19 µs; #27980's suspect does not reproduce | PROFILE item 6 |

## 3. Run order and timebox

Pre-flight happens **before** the pod, so no GPU-hour pays for a build.

| # | what | GPU-h `est` | stop rule |
|---|---|---|---|
| G0/G1 | port the 3 constants to the generic arm and build base + geom; build the H2 pack on CPU (`--dry-run` first, must print "80 bf16 -> q8_0") | 0 | G0 not done ⇒ drop H1; G1 dry-run says otherwise ⇒ drop H2 |
| S0 | fingerprint (PROTO §1) → `tools/probe.sh --json` → `nvidia-smi -lgc 1600` `est` → `shape.sh --self-test` → A/A: same build vs itself, locked | 0.5 | `-lgc` refused, or A/A outside 0.98-1.02 ⇒ **abandon, §7** |
| S1 | H1 shape table | 0.3 | spreads >5% both arms ⇒ H1 UNMEASURABLE |
| S2 | H1 end-to-end ABBA, `-d 0` | 0.7 | the headline; runs before any perplexity heat |
| S3 | H2 two-model run, then ABBA | 0.6 | |
| S4 | gates: ops, ppl, KLD on both packs (GATES, Commands) | 1.0 | |

**Hard stop at 4 GPU-h:** finish S0, S1, S2 and the ops+ppl+KLD gates **for the geom build only**, and
abandon S3 — the H2 pack exists, unmeasured, no number from it is published, because H1 has the larger
predicted effect and the gates attach to the binary, not the pack. **Hard stop at 2 GPU-h:** S0 + S2 only
⇒ fingerprint, lock result, one ungated ratio ⇒ **nothing publishable**, MATRIX stays `baseline`. Past 6
GPU-h: terminate, write the WORKLOG line, stop.

## 4. Cost

| item | GPU-h `est` | $ at 0.22/h |
|---|---|---|
| S0 fingerprint + probe + lock + calibration | 0.5 | 0.11 |
| **H1** (2 builds 0.3 + shape table 0.3 + e2e 0.7) | 1.3 | 0.29 |
| **H2** (pack on CPU, 0 GPU + two-model 0.5 + ABBA 0.1) | 0.6 | 0.13 |
| S4 gates, both packs | 1.0 | 0.22 |
| retries/slack, ×1.5 on the measurement rows (07 §4.1) | 1.5 | 0.33 |
| **total** | **4.9** | **1.08** |
| **grand total**, incl. 80 GB network volume ~2 days (0.07/GB/mo, 07 §1.4) | **4.9** | **≈ $1.50** |

Target under $5; this lands at a third of it. Set **`--budget 5.00`** and **`stopAt` = start + 6 h**. No
`--budget` flag exists in the harness today (HARNESS §6 lists every `run.sh` flag), so the cap is `stopAt`
plus a GPU-hour line in the ledger: at $5 the pod is terminated, the unfinished work abandoned, the overrun
named in WORKLOG before further spend. **Terminate, never stop** — a stopped pod bills disk at double rate
($0.20 vs $0.10/GB/mo, 07 §1.4).

## 5. Gates on the rented card — nothing is published before these

| gate | command | pass | caveat |
|---|---|---|---|
| lock | `nvidia-smi -pm 1; nvidia-smi -lgc 1600; nvidia-smi -q -d CLOCK` | exit 0, `clocks.sm` flat within 2% all session, `clocks_throttle_reasons.active == 0x0` | 1600 MHz is `est`; step to 1500 and record what was applied |
| ops | `bench/gate.sh --bin <3090 bin> --model <pack A>` | 0 failures, all backends, total ≥ this build's own `ops_min` | `ops_min` 20062 and `expected.json` belong to the P40 build; op counts are per-arch. Record the 3090 count as its own floor, never compare |
| ppl | same command | inside `max(2.5%, 2×stderr)` of the **3090 A-arm** ppl | P40 recorded 2.8194 ± 0.0705 on corpus `b18e21d1…` (GATES, Current baseline); the 3090 band is re-derived |
| KLD | `--write-kl-base --chunks 3` on pack A **on the 3090**, then gate B against it | mean KLD ≤ self + 0.02 | **pack-vs-pack, not bit-identity**: the packs differ, and the P40's `results/kl-base.bin` is unusable here — a different arch means different logits and non-zero KLD on identical code (CAL §5). The P40's `kld_max 0.0272` is not transferable |
| golden | `bench/golden.sh --bin … --model <A> --write` | 32 greedy ids + hashed log-probs reproduce over 3 runs | `results/golden.json` is P40-only; write a 3090 copy |

**Ledger, per run** (PROTO §1 + 07 §3.3): pod id, `dataCenterId`, `gpu.id`, `cudaVersion`, image **digest**
(not tag), `nvidia-smi -L` (a MIG slice is never pooled with a full card, 07 §3.1), driver, VBIOS, ECC,
`clocks.max.sm`, applied `-lgc` value + the command that set it, throttle reasons before/after, temp and
power at both ends, `lib_sha`, both pack sha256s, engine commit, argv.

## 6. Publish path

| where | what |
|---|---|
| repo | `combos/3090-qwen4-35b-a3b/` (README, `engine-args.txt`, `bench/golden.sh`, `VERIFY.sh`, `RESULTS.md` via `python3 bench/report.py --write 3090-qwen4-35b-a3b`), `results/raw/3090-qwen4-35b-a3b-*.jsonl`, `patches/NN-*.patch` for whatever shipped |
| repo, records | `matrix.yaml` row · new `bench/expected.json` section (ppl/band/ops_min/kld_max) · `WORKLOG.md` entry carrying the `-lgc` result |
| release `3090-qwen4-35b-a3b-2026-12-13` | patches, raw jsonl, `VERIFY.sh`, pack **recipe** + sha256s (quantize command and tensor list, not the weights — a quant is a derivative work, 07 §5.2), the fingerprint block. Never in it: model weights, `libcudart`/`cuBLAS` blobs, NVIDIA headers (PROGRAM §8.9) |
| MATRIX row becomes | `card: RTX 3090 24GB`, `card_cc: "8.6"`, `bw_measured_gbs` from probe (**not** 936 spec, PROTO §5), `roofline_tps` from `gguf_info.py --bw=<measured>` (303 at 936 `est`), `tps` = median of the ABBA `-d 0` passes, `pct_roofline`, `status: published`, `release:`, `notes:` pack sha256 + lock value + MIG check. Stays `baseline` if the timebox stopped before S4 |

**The one thing that must not be published:** any number from a session where `-lgc` did not report
success. Without the lock the 5% threshold in §2 is a lie — the same build read 26.50 and 30.14 t/s in two
cold P40 sessions, 13.7% apart (CAL §1 Part B). Such a session is written down as UNMEASURABLE with its
clock log and nothing else. (A pack without its KLD gate is excluded by §5, not by a second rule.)

## 7. What would make us abandon the rented lane, in order

1. **`-lgc` refused, or `clocks.sm` still moves >2%** with the lock and `-pl` at the card default. The rented
   card has the P40's disease under a nicer name: the 5% programme dies at S0 for $0.11, and the lane
   degrades to end-to-end at ~14% resolution, which is not worth $1.
2. **`shape.sh` locked still spreads >5% on both arms for ≥3 of 12 shapes**, or the A/A ratio is outside
   0.98-1.02. The instrument's resolution is the P40's, so H1 is unresolvable and no ratio from that host
   is admissible — 0.3 GPU-h bought that answer cheaply.
3. **The instance type does not exist:** `GET /v2/catalog/gpus?include=AVAILABILITY&product=POD` (07 §2.2)
   shows no 24 GB card ≤$0.30/h in stock, or three `POST /v2/pods` return `400` (07 §2.3, = capacity). Do
   **not** substitute a 16 GB card — expert offload changes the experiment. A5000 fallback, or no run.
4. **The image cannot build the arch:** `nvcc --list-gpu-arch` lacks `sm_86`, or the host driver's CUDA is
   below 11.1 (07 §3.1.5, pin with `gpu.allowedCudaVersions`). Not a blocker: the CUDA 12.9 pin is for the
   sm_61 build (PROGRAM §7) — this lane runs the **modern-arch** build, so sm_61 is tested on our own card.
5. **ppl falls outside its own band**, or the H2 two-block run and the ABBA disagree by >5%. Re-check corpus
   sha256 `b18e21d1…` and that the args came from `combos/…/engine-args.txt`: a wrong baseline publishes wrong
   ratios at any price, and an unresolved comparison is dropped, not averaged.

*Skipped: engine selection on the 3090 (llama.cpp vs ExLlamaV3 vs ik_llama.cpp is a separate 2 GPU-h A/B under
PROGRAM §1.1; H1-H2 are kernel and pack changes inside llama.cpp), plus prefill, MTP and the 16 GB offload
lane. Risk: H1's honest end-to-end expectation straddles the 1.05 line (3-9% `est`), so this trip can end in
a TIE and a candidate patch rather than a published win — and the 168 t/s reference is somebody else's
session, so ours may only reproduce it, never claim a ratio against it.*
