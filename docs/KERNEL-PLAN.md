# Plan: make the fork faster than stock, on kernels

Today the fork is **12% slower** than upstream on Qwen4-35B-A3B (`llama-bench` tg128 27.83 vs 31.67) and
every published gain was configuration. This plan fixes the regression first, then earns a real one.
It is written against measured numbers, not intentions.

## What we start with, measured

| fact | number | source |
|---|---|---|
| fork vs stock, tg128 | 27.83 vs 31.67 (**-12.1%**) | `docs/VS-STOCK.md`, two orders, stddev 0.21-1.38 |
| fork vs stock, llama-server steady | 25.68 vs 28.39 (-9.6%) | same |
| roofline at depth 0 / 32k | 81.1 / 79.5 t/s | `tools/roofline_depth.py` |
| 59% of GPU time | `mul_mat_vec` at 84-156 GB/s | `docs/PROFILE-2026-12-12.md` |
| launches per token | 2,372 (+23% wall idle) | same |
| instrument | **±2% per shape** (100 rounds, bootstrap CI) | `docs/CALIBRATION.md` |
| what is already dead | geometry constants (refuted), launch fusion (upstream), hc-q8 pack (quality refused) | `H1-VERDICT.md` |

The fork's own `p40-docs/RESULTS.md` claims 90-95% of streaming for q8_0/q4_K at **FFN shapes**
(K=5120, M=17408). This model is **K=2048, small M** - shapes the fork never tuned. That is the whole
opening.

## Phase 0 - find the 12% (half a day, no code)

We have a profile of the **fork** and none of **stock**. That is the cheapest missing measurement in the
project.

1. `nsys profile` stock on the identical command (`-ngl 999 -fa on -ot per_layer_token_embd=CPU -p 0
   -n 64 -r 1`), export with `QdstrmImporter` (the importer fails on Pascal otherwise).
2. Diff the two kernel tables by name: total time, instances, average. Produce
   `docs/PROFILE-STOCK-2026-12-13.md` with a fork-vs-stock column per kernel.
3. For each kernel whose time differs by more than 5% of the total, name the fork commit responsible by
   cross-referencing `p40-docs/CHANGES.md` and `git log ca89968a2..810c9b821` for that code site.

Hypotheses to test against the diff, in the order I expect them:

| # | hypothesis | how the diff confirms it |
|---|---|---|
| H0a | the fork's mmvq geometry (4 warps / 2 rows for the 32-value types) is worse at K=2048 small M than stock's generic table | `mul_mat_vec_q<q8_0>` avg time higher in the fork at the same instance count |
| H0b | the fork's attention config skipping (36/48-column tile widths declined) or its fp32-only q4_0 path is slower for QSA's `hsk=256, 2 KV heads` shapes | `flash_attn_*` / `fattn` entries differ in name or time |
| H0c | the fork's single-token CUDA graphs (pre-Volta=3) hurt this graph | stock shows fewer, larger kernels or less idle |
| H0d | something in the qwen4exp path itself (the fork has 6 commits after the base, incl. a loader fix) | the diff is in non-matvec kernels |

**Exit gate:** the phase is done when the responsible change(s) are named with a file:line and a kernel
that accounts for at least half the 12%.

## Phase 0 RESULT (2026-12-13): it is host-side, not a kernel regression

`docs/PROFILE-STOCK-2026-12-13.md`. Profiled back to back, same command, same session:

| | fork | stock |
|---|---|---|
| GPU kernel time, 64 tokens | **1621 ms** | 1694 ms |
| launches | 2372/token | 2414/token |
| GPU busy share of wall | **70.5%** | **83.8%** |
| idle per token | **10.6 ms** | 5.1 ms |

**The fork already computes faster than stock and still loses the wall clock.** It is 5.5 ms/token of
idle, not a slower kernel. So Phase 1 below is re-scoped: the 12% is host-side pipelining (graph replay,
per-token copies, syncs, enqueue), and Phase 2 cannot even be evaluated until it is closed - a 5% kernel
win inside a 30% idle window is invisible.

The graphs evidence is contradictory and unresolved: in a hot session, disabling them made the fork 4.5%
*faster*; in an earlier cooler one at tg32, enabling them gave +12%. Opposite conclusions from different
thermal states - no claim until an interleaved cold A/B settles it.

## Phase 1 - remove the regression (1-2 days)

Cheapest first, each step an independent measurement:

0. **Localise the 5.5 ms/token of idle** with `LLAMA_TL=1` on both builds for one 64-token run, bucketing
   wall time into GPU busy, gaps inside a graph, and host time between graphs. Half a day, and it turns a
   suspicion into a named component.
1. For each named cause, revert **only** that piece behind the existing arch gate (`__CUDA_ARCH_LIST__ == 610`)
   or add an env knob so both variants exist in one build. First candidates: single-token graph replay,
   the 45 `cudaMemcpyAsync`/token around the PLE gather, the host mask fill.
2. Measure per shape with `bench/shape.sh`-style A/B (100 rounds, bootstrap CI, ±2%) where the kernel is
   reachable, and end-to-end with `llama-bench` (stock, fork, fork, stock; 4 runs, temps recorded).
3. Gates after any code change: `bench/gate.sh --skip-ops` for ppl + KLD, `test-backend-ops -o MUL_MAT`
   for the touched path.

**Exit gate:** fork >= stock within ±2% on tg128, no gate regression, and each reverted piece documented
as "no gain on this model" in the combo docs. Reverting is a win even though it adds no speed - a fork
that is 12% slower cannot be the base for anything.

## Phase 2 - beat stock (3-5 days, only if Phase 1 lands at parity)

Ranked by (expected gain x confidence) / effort. Every row has its instrument and its pass threshold,
because a kernel change that cannot be measured is not a change we can ship.

| # | target | measured now | mechanism | predicted | instrument | pass |
|---|---|---|---|---|---|---|
| **A** | `q8_0` K=2048 matvec, the attention/SSM projections (166 launches/token, **40% of GPU time**) | 143 GB/s | small M means less work per block than the prologue costs. Widen the per-thread row walk (uint4 loads, two rows in flight per thread), and pick geometry from K and M instead of a per-type constant | 143 -> 200 GB/s = **-3.0 ms/token, +10%** | `p40-matvec --ab` at `q8_0 2048 2048`, 100 rounds | CI lower bound > 1.05 |
| **B** | `q4_K` K=512 expert-down matvec (41 launches/token, **8.8%** of time, the worst bucket) | 84 GB/s | K=512 is 16 vector steps - pure latency, no bandwidth. Rows per warp is the only lever with bytes to hide it, plus split-K across the grid for M=512 | 84 -> 150 GB/s = **-2.5 ms, +8%** | `p40-matvec --ab` at `q4_K 512 2048` | CI lower bound > 1.05 |
| **C** | launch count in the elementwise chain: `rms_norm` 85, `scale` 178, `hc_pre`+`hc_post` 162 per token | 23% wall idle | fuse scale+norm+hc into one kernel per site; the fork already fuses `SSM_CONV+SILU` so the pattern exists | ~300 launches removed = **-1.0 ms, +4%** | end-to-end `llama-bench` A/B (4 runs) | ratio > 1.04 with both orders |
| **D** | `q2_K` K=2048 gate/up matvec (81 launches/token, **7.1%**) | 123 GB/s | same class as A on a 2-bit type; the dequant is 8 shifts per 32 weights, so it needs the dp4a path checked first | 123 -> 170 GB/s = -1.2 ms, +3% | `p40-matvec --ab` at `q2_K 2048 1536` | CI lower bound > 1.03 |

Bandwidth is the ceiling, not the goal: at 251 GB/s measured, A+B+D fully won would put decode at
`3.093 GB / (12.3 + 7.4 + 6.1 - 6.7) ms` ~ 45 t/s, i.e. 55% of roofline. So the plan's realistic target
is **36-40 t/s fork, +15-25% over stock's 31.67**, not 81.

**What is deliberately not in Phase 2** (each already refuted here, with the number):
- the three sm_61 geometry constants (`H1-VERDICT.md`, all CIs straddle 1.0);
- MoE expert-loop fusion (already one kernel, `moe_weighted_reduction_f32` 40.6/token);
- the hc-q8 re-quant pack (KLD 0.028, top-1 94.3% - refused);
- anything that needs `cp.async`, PDL or tensor cores (not on sm_61);
- persistent/cooperative kernels: 30 SMs cannot hold the 1,024 blocks the MoE wants, and the fork's own
  log has no successful precedent.

## Phase 3 - prove it and publish (half a day)

- Full gate: `bench/gate.sh --full` (20,062 ops), ppl band, KLD against the reference.
- Accuracy: `bench/mtp-quality.py` (30 items, both arms) and the golden logits hash.
- `docs/VS-STOCK.md` refreshed with the new four-arm table; the matrix row updated only if the ratio
  clears the calibration threshold.
- Release notes state the delta, the instrument, the sample count and the temperature of every pass.

## Order of work and stop conditions

1. Phase 0 first, and nothing else until the diff exists. Guessing which of ~100 commits costs 12% is
   how a week disappears.
2. Phase 1 reverts are cheap and must land before Phase 2: a regression left in place invalidates every
   Phase 2 measurement.
3. In Phase 2, work A -> B -> C -> D. Stop the phase if the first two both come back as TIE (that would
   mean the kernels are not the constraint, and the honest answer is that 40% of roofline is what this
   architecture gives at these shapes).
4. Anything that wins at the shape level but not end-to-end is recorded as a shape win, not shipped.

## The risk that decides everything

`docs/PROFILE-2026-12-12.md` shows 59% of GPU time in matvecs at 84-156 GB/s. If the kernel is
latency-bound because a warp cannot issue enough independent loads to cover HBM latency with these row
lengths, then widening loads and rows per warp is the fix and Phase 2 pays. If instead the loss is the
serial dependency chain between the 59 nodes per layer (no `cp.async`, no PDL), kernels can be made
faster in isolation and the model will not speed up - which is what happened with the geometry work.
Phase 0's per-kernel times distinguish these two, and that is why Phase 0 is not optional.
