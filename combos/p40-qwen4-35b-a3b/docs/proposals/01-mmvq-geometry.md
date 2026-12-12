# Patch proposal 01 — `mul_mat_vec_q` geometry for the K=2048 decode shapes

Target: `~/pkgs/src/llama.cpp-p40`, branch `p40-optimizations`, HEAD `810c9b821`.
Source of the shapes: `docs/PROFILE-2026-12-12.md` (Qwen4-35B-A3B Q2_K, one P40).
This is a **proposal**: nothing was edited, built or run on the card. Every claim below is from
reading the code and, where marked, from the fork's own recorded measurements.

Build arch verified: `build/CMakeCache.txt` has `CMAKE_CUDA_ARCHITECTURES:UNINITIALIZED=61`, so
`__CUDA_ARCH_LIST__ == 610` and the whole `GGML_CUDA_MMVQ_PASCAL` + sm_61 override path is live
(`ggml/src/ggml-cuda/mmvq.cu:240-265`). If that flag is ever dropped to a multi-arch build, all of
this proposal is moot because the generic table takes over.

---

## 1. The geometry as built, for the four shapes that matter

There are no `mmvq-config-*.cuh` files in this fork — the mmvq geometry lives inline in
`mmvq.cu` as `calc_nwarps` (`mmvq.cu:703`) and `calc_rows_per_block` (`mmvq.cu:862`), both
`constexpr`, plus the per-family constants at `mmvq.cu:238-330` and `mmvq.cu:688-700`. The
per-launch switch is a template bool `small_k` (`mmvq.cu:1870-1895`), i.e. a *second compiled
instantiation*; that is the only knob the host can turn per shape.

Relevant constants, all sm_61 (`mmvq.cu:259-263`, `273`, `274-306`, `307-316`, `694-699`):

| constant | value | line |
|---|---|---|
| `P100_KQ45_NWARPS` / `P100_KQ45_ROWS` (sm_61) | 4 / 2 | `mmvq.cu:260-263` |
| `P100_LEG_SMALL_M` | 2048 | `mmvq.cu:273` |
| `p100_leg_nwarps1` sm_61 arm | 4 (32-value types), 1 (i-quants), 2 (rest) | `mmvq.cu:274-298` (`return 4` at `:285`) |
| `p100_leg_rows1` sm_61 arm | 2 (32-value types), 4 (rest) | `mmvq.cu:316` |
| `P100_KQ23_ROWS` / `p100_kq23_nwarps1` / `p100_kq23_rows1` | 4 / `small_m ? 4 : 1` / `small_m ? 4 : 4` | `mmvq.cu:694-699` |

and the trigger, `should_use_small_k` (`mmvq.cu:1763`), whose Pascal arm is one line —
`use = nrows_x < P100_LEG_SMALL_M` (`mmvq.cu:1798-1800`).

Derived per shape (`bpw = vdr*32/qi` weight blocks per warp per trip, `bpr = K/qk` blocks per row,
`bpi = bpw*nwarps` blocks per trip for the block, `trips = ceil(bpr/bpi)`):

| shape | nw × rows | bpw / bpr / bpi | trips/warp | block | weight bytes/block | q8_1 act/block | act÷weights | DRAM bytes/thread |
|---|---|---|---|---|---|---|---|---|
| q8_0 K=2048 M=4096 | 4 × 2 | 8 / 64 / 32 | **2** | 128 T | 4,352 | 2,304 | **53%** | **34** |
| q8_0 K=2048 M=2048 | 4 × 2 | 8 / 64 / 32 | **2** | 128 T | 4,352 | 2,304 | 53% | 34 |
| q2_K K=2048, expert rows × 8 experts | 4 × 4 | 4 / 8 / 16 | **1**, and **2 of 4 warps get no work** | 128 T | 2,688 | 2,304 | **86%** | 21 |
| q4_K K=2048, expert rows × 8 experts | 4 × 4 | 2 / 8 / 8 | **1** | 128 T | 4,608 | 2,304 | 50% | 36 |
| *q8_0 K=5120 M=17408 (the fork's tuned shape)* | 4 × 2 | 8 / 160 / 32 | 5 | 128 T | 10,880 | 5,760 | 53% | 85 |
| *q8_0 K=14336 M=4096 (op-test shape)* | 4 × 2 | 8 / 448 / 32 | 14 | 128 T | 30,464 | 16,128 | 53% | 238 |

Numbers: `block_q8_0`=34 B, `block_q2_K`=84 B, `block_q4_K`=144 B, `block_q8_1`=36 B
(`ggml/src/ggml-common.h`); `qi` = `QI8_0`=8, `QI2_K`=16, `QI4_K`=32 and `vdr`=2 for all three
(`vecdotq.cuh:291`, `411`, `553`); activation is `K/32*36` B (K=2048 is a multiple of
`MATRIX_ROW_PADDING` 512, `common.cuh:189`, so there is no row padding). Expert rows are the
expert FFN width `ne01`; the launch is `MUL_MAT_ID` with `ne2=1`, so `ncols_dst=1`,
`nchannels_dst = n_expert_used = 8` and the grid is `(ne01/rows, 8, 1)`
(`mmvq.cu:2223-2229`, `ggml-cuda.cu:2723-2734`). Per-layer block counts scale linearly with the real
`n_ff_exp`, which I could not read from the GGUF here.

Two structural facts that are not in the tables:

- **There is no split-K across blocks.** Warps split K inside a block (`kb_stride = blocks_per_iter`,
  `mmvq.cu:1117`) and the partials are reduced through shared memory at the end
  (`mmvq.cu:1405-1440`: `tmp_shared[nwarps-1][ncols][rows_per_warp][warp]` + `__syncthreads()`,
  then `warp_reduce_sum`). So one matvec row can never use more than `nwarps` warps, and every
  block pays one barrier + reduction.
- **`split_rows` (the warp-owns-its-rows layout of `OPTLOG.md:1063-1080`, 61.08 → 88.87 t/s on
  the multi-column path) is disabled for decode** — `split_rows = ncols_dst > 1 && ...` (`mmvq.cu:931`). Decode always uses the
  K-split layout with the barrier.
- Fusion is off on Pascal by design (`ggml-cuda.cu:2392-2400`), so `has_fusion` is false here and
  the profile's 81 q2_K launches/token (= 2 × 40 layers) are unfused gate and up. Good: no
  unstaged `vgate` path is hiding in this bucket.

---

## 2. The rule the fork learned (and where it stops applying)

From `OPTLOG.md` and the commit messages of `d22f66882` and `493e43aa2` (both on this branch):

1. **One warp per block is wrong for 32-value types on sm_61, 4 warps is right.** Measured on
   K=5120/M=17408 one column: 72 GB/s at 1 warp against 210 at 4 warps × 2 rows
   (`p40-docs/FINDINGS.md:81-84`, repeated in the comment at `mmvq.cu:276-282`). Reason given: sm_61 has native DP4A,
   so the block spends fewer instructions per byte and needs more warps in flight. Effort isn't the
   variable — **warps resident per SM** is (`OPTLOG.md:816-831`: "the 1x4 result is the informative
   one: it moves a quarter of the activation bytes and is still 6% slower, so what binds is warps
   resident per SM").
2. **Rows per block are set by the activation÷weight byte ratio**, because every block re-reads the
   activation: rows 2 for 32-value types (act≈0.53×weights at any K), rows 4 for K-quants/i-quants
   whose blocks are fatter relative to the activation (`mmvq.cu:307-316`, `691-700`). Rows beyond
   ~4 per warp spill (`OPTLOG.md:1006-1015`: rows=8 → 56 t/s, rows=16 → 17.8 t/s because
   `tmp[ncols][rows]` spills).
3. **Scaling warps and rows together while holding rows/warp constant is the win** — 4×16 beat
   2×8 beat 4×2 for the multi-column path (`OPTLOG.md:1063-1080`).
4. **`nwarps × bpw` must not overshoot `bpr`**, or warps idle: the q2_K/q3_K comment
   `mmvq.cu:688-694` says a 4-warp block covers 16 of a K=5120 row's 20 blocks and *"wastes 3/8 of
   the lanes on the last trip"*.
5. Every attempt that spent shared memory to save traffic lost (`OPTLOG.md:816-831`).
6. Rows 8 was rejected on the family that was measured ("the staged run outgrows the shared
   budget", `mmvq.cu:311`) — but that was with **1 warp** (`493e43aa2`: iq2_xs 165→192 us at one
   warp over eight rows), i.e. it is finding 4, not a law about rows.

**The missing rule, and the reason the profile's shapes are slow:** nothing in that list is a
function of `K`. Rules 1-6 were all fitted at K=5120-14336. At K=2048 with the same `4 × 2`
geometry, each warp gets **2 loop trips instead of 5-14**, and the per-thread prologue (row pointer
setup `mmvq.cu:1115-1130`, `mis[]`/`irows[]`, the y address derivation), the per-trip
`__syncwarp` + staged y load, and the block-end `__syncthreads` + shared reduction
(`mmvq.cu:1405-1440`) are all paid per *block*, not per byte. Measured DRAM per thread: 238 B at
K=14336 → 229 GB/s; 85 B at K=5120 → 220 GB/s; 34 B at K=2048 → 143 GB/s (profile). Fitting
`t = t0 + bytes/β` to the first two points predicts ~202 GB/s at 34 B/thread, so the fixed-cost
model alone *under*-predicts the loss — the fork point between "per-thread overhead" and "warps
resident / wave quantisation" is exactly what the §6 experiment settles.

---

## 3. Three findings about the profile's shapes

### 3.1 q2_K runs half of its warps empty (proven from the code, no measurement needed)

Expert q2_K has `ne01 = n_ff_exp < 2048`, so `small_k` is true (`mmvq.cu:1798-1799`),
`nwarps = p100_kq23_nwarps1(true) = 4` (`mmvq.cu:695`) and `rows = 4` (`mmvq.cu:699`).
`bpw = vdr*32/qi = 2*32/16 = 4`, `bpr = 2048/256 = 8`, so `bpi = 16 > 8`.
In the K loop, warp *w* starts at `kbw0 = w*bpw` and the guard is `kbx < blocks_per_row_x`
(`mmvq.cu:1117-1118`, `1210-1211`): warps 0 and 1 cover blocks 0-7, **warps 2 and 3 start past the end
of the row and execute zero dots** (they skip the loop entirely, so no deadlock — there is no
`__syncthreads` on this path, only `__syncwarp`). Half the block's threads, registers and shared
memory are dead weight, and because occupancy is per-thread they cost exactly the resource that
OPTLOG rule 1 says binds: useful warps per SM.

### 3.2 `small_m` is a dead knob for the 32-value types on sm_61 — and the profile proves it

`p100_leg_nwarps1` and `p100_leg_rows1` ignore the `small_m` argument in their sm_61 arms
(`mmvq.cu:284-286` returns a fixed 4 for `p100_leg_type`; `mmvq.cu:316` returns a fixed 2). So
`small_k = true` and `small_k = false` compile to **the same geometry** for q8_0/q4_0/q5_*/iq4_*.
The profile shows exactly this: two `mul_mat_vec_q<q8_0>` rows, 166 and 142 launches/token
(`PROFILE:37`, `:54`), i.e. two instantiations of one geometry. The split is not a shape effect, it
is the `small_k` template parameter.

Consequence for the profile's conclusion: "these K=2048/M=2048-4096 shapes never got the retune"
is right, and worse — the knob that was *supposed* to retune small shapes has no effect at all for
q8_0. `P100_LEG_SMALL_M` currently buys nothing but a second kernel image.

### 3.3 q4_K gets one trip per warp for 1,152 B

`bpw = 2*32/32 = 2`, `bpr = 8`, `nwarps = 4` (`mmvq.cu:711`) → `bpi = 8 = bpr`, so every warp
walks the whole row in **one** trip (and rows=4 because `small_k` is set). Prologue + one
`__syncwarp` + one staged y run + one barrier for 4 × 1,152 B = 4,608 B of weights per block. That
is the worst fixed-cost÷byte ratio in the profile, and it is the bucket measured at **84 GB/s** —
the slowest of the four, and the one where the ratio, not the bandwidth, is visible.

---

## 4. Proposals, ranked by expected gain per unit of effort

Roofline reference: the card streams **251-253 GB/s** (`p40-docs/FINDINGS.md:12`, 73% of the 346
GB/s datasheet); the best the same kernel has ever been measured at is **229 GB/s** (q8_0,
K=14336 M=4096, `p40-docs/RESULTS.md:39`) and **220 GB/s** at the K=5120/M=17408 FFN shape
(`p40-docs/RESULTS.md` + `d22f66882`). Per-launch transport floors at 251 GB/s:

| bucket | share of GPU time | launches/token | bytes/launch | floor @251 | now | at 200 GB/s | at 175 GB/s |
|---|---|---|---|---|---|---|---|
| q8_0 (both instantiations) | 45.3% | 308 | 5.36 MB | 21.4 us | 37.3 us (143) | 26.8 us | 30.6 us |
| q4_K experts | 8.8% | 41 | 4.63 MB | 18.5 us | 54.4 us (84) | 23.2 us | 26.5 us |
| q2_K experts | 7.1% | 81 | 2.72 MB | 10.8 us | 22.1 us (123) | 13.6 us | 15.5 us |

Sensitivity at 30.6 t/s (32.7 ms/token): **1 ms/token saved ≈ +1.0 t/s**, and 10% on the q8_0
bucket ≈ 1.15 ms ≈ +1.1 t/s. So the ordering below is driven by bucket size, not by how bad the
GB/s number looks.

---

### P1 — q2_K: two warps over four rows, not four (kill the idle warps)

**Effort: one constant. Gain: small (bucket is 7.1%) but nearly free, and it is a provable defect.**

`ggml/src/ggml-cuda/mmvq.cu:695`

```c
-static constexpr __host__ __device__ int p100_kq23_nwarps1(bool small_m) { return small_m ? 4 : 1; }
+// sm_61, K=2048: 8 weight blocks per row and 4 blocks per warp-trip, so 2 warps already cover the
+// row exactly; 4 warps leave two of them with no work at all (see the guard in the K loop).
+static constexpr __host__ __device__ int p100_kq23_nwarps1(bool small_m) { return small_m ? 2 : 1; }
```

Rows stay 4 (`mmvq.cu:699`), `bpi` becomes 8 = `bpr`, every warp gets exactly one trip.
Expected: **123 → 140-175 GB/s** (the gain is the extra useful warps/SM: same registers per thread,
now all of them working, `2.72 MB / GB/s`). At 160 GB/s: 22.1 → 17.0 us, 81 launches → **-0.41
ms/token (+0.4 t/s)**. A follow-on arm worth one more A/B: `rows 4 → 8` with `nwarps 2`
(`mmvq.cu:699` and `694`) — that halves the 86% activation overhead to 43% and doubles DRAM bytes
per thread to 84 B, at 640 blocks/launch.

A/B:

```
./p40-matvec q2_K 2048 1536 1     # small_m path; real launch is this ×8 in grid.y
./p40-matvec q2_K 2048 5120 1     # control: small_m off — must not move (nwarps 1, rows 4)
```
Pass: the M=1536 number improves ≥8% and the M=5120 control is within 1%. Kill: no change — then
the idle warps are not what binds and the rows=8 arm above is the one to try.

---

### P2 — q8_0 (and the other 32-value types): four rows when the K row is short

**Effort: one constant + one trigger clause. Gain: the biggest single number in the profile —
45.3% of GPU time rides on it.**

This is the change the profile is asking for, and it fits in the *existing* second instantiation, so
no library growth.

`ggml/src/ggml-cuda/mmvq.cu:316`
```c
-    return p100_leg_type(type) ? 2 : 4;
+    // Two rows was fitted at K=5120-14336, where each warp still gets 5-14 K trips. At K=2048 a
+    // warp gets two, and the per-thread prologue, the block-end barrier and the activation re-read
+    // are then paid for 34 B of weights per thread. Four rows halves all three per byte.
+    return p100_leg_type(type) ? (small_m ? 4 : 2) : 4;
```

`ggml/src/ggml-cuda/mmvq.cu:1798-1799`
```c
         if (c_ncols_dst == 1 && (p100_leg_type(type) || p100_kq23_type(type) || type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K)) {
-            use = nrows_x < P100_LEG_SMALL_M;
+            // "few rows" (unchanged) or "short K row": the row of weights is small enough that a
+            // warp only gets a couple of K trips. 2176 B is q8_0 at K=2048; K=5120 is 5440 B and
+            // keeps the two-row geometry.
+            const bool short_row = blocks_per_row_x * (int) ggml_cuda_type_traits<type>::bs <= 2560;
+            use = nrows_x < P100_LEG_SMALL_M || (short_row && nrows_x >= P100_LEG_SMALL_M);
         }
```

Mechanically, for q8_0 K=2048 M≥4096 (`bpi` and `trips/warp` unchanged at 32 and 2):
bytes/thread 34 → 68; activation÷weights 53% → 26%; blocks and threads halve; block-end barriers
per byte halve. Roofline expectation **143 → 175-200 GB/s** (37.3 → 26.8-30.6 us per launch), i.e.
**-1.0 to -2.1 ms/token, +1.0 to +2.0 t/s**. If it hits 200 the whole geometry programme is worth
~+11% on this model.

The `nrows_x >= P100_LEG_SMALL_M` clause deliberately leaves m=24..1024 alone: `mmvq.cu:317-322`
records those shapes wanting *fewer* rows (more blocks over 30 SMs), and they are ~1% of the
profile. Keeping both triggers on the same `small_m` value means they still share one
instantiation — the M<2048 shapes will also get four rows, which is the known-risk part of this
patch.

A/B (no rebuild between arms if the env switch below is added; otherwise two builds):

```
./p40-matvec q8_0 2048 4096 1     # the shape to move; expect 44.6 us at 200 GB/s, 62 us today
./p40-matvec q8_0 2048 8192 1     # tail-insensitive check
./p40-matvec q8_0 2048 2048 1     # 512 blocks at rows=4 -> 1.07 waves: this is the tail risk
./p40-matvec q8_0 5120 17408 1    # control: must stay 431 us ±1% (short_row is false here)
```
Pass: ≥10% at M=4096/8192, control flat, M=2048 not worse than -2%. Kill: M=4096 flat → then the
loss is not per-thread overhead and P4/P5 are the ones to run. **Kill-switch:** wire the existing
env hook (`GGML_CUDA_MMVQ_SMALL_ROWS`, `mmvq.cu:1852-1856`) to this `use` so one binary can A/B
both geometries — it is 3 lines and it is how the small-row experiment was already made revertible.

---

### P3 — q4_K: eight rows over four warps (worst fixed-cost÷byte ratio)

**Effort: one constant. Gain: 8.8% of GPU time at 84 GB/s, the slowest bucket.**

`ggml/src/ggml-cuda/mmvq.cu:873`
```c
-                    return small_k ? 4 : P100_KQ45_ROWS;
+                    // 8 blocks per row and 2 per warp-trip, so a 4-warp block retires the row in
+                    // one trip: 8 rows give each thread 72 B instead of 36 for the same prologue,
+                    // and halve the activation re-read (50% -> 25% of the weight bytes).
+                    return small_k ? 8 : P100_KQ45_ROWS;
```
`bpr = 8`, `bpi = 8`, trips stay 1; shared memory grows to ~5.1 KB x-stage + ~2.4 KB y-stage
(fine — occupancy is register-limited per `OPTLOG.md:1006-1015`, and `tmp[1][8]` is 8 accumulators).
Expected **84 → 110-130 GB/s** (54.4 → 35-41 us per launch), **-0.6 to -0.85 ms/token
(+0.6-0.8 t/s)**. Alternative arm worth one A/B, and closer to OPTLOG rule 3 (hold rows/warp
constant): `nwarps 4 → 2` at `mmvq.cu:711` *with* rows 8, which gives 2 trips per warp and 144 B
per thread at 64 threads/block.

A/B:
```
./p40-matvec q4_K 2048 1536 1     # small_k path (real launch = ×8 in grid.y)
./p40-matvec q4_K 5120 17408 1    # control, must stay 143.7 us ±1% (p40-docs/RESULTS.md:30)
```
Pass: ≥15% on the M=1536 arm, control flat.

---

### P4 — q8_0: two warps over four rows instead of four (restore trips/warp)

**Effort: one constant. Gain: unknown, and it is the direct test of the "trips per warp" theory.**

`ggml/src/ggml-cuda/mmvq.cu:284-286`, the `p100_leg_type(type)` return:
`return 4` → `return small_m ? 2 : 4;` (with P2's trigger, so short rows get 2 warps × 4 rows:
`bpi = 16`, **4 trips per warp**, 136 B per thread, 26% activation, 64-thread blocks). This trades
thread slots for work per thread — the same trade the multi-column path made when it went 4×2 → 4×16
(`OPTLOG.md:1063-1080`).

Read P2 and P4 as one experiment with two arms: **P2 keeps trips at 2 and halves the per-thread
overhead; P4 keeps the overhead per thread and doubles the trips.** Whichever moves M=4096 tells you
which model is right, and the answer is worth recording in OPTLOG either way.

---

### P5 — only if P2/P4 pay: let decode use `split_rows`

**Effort: one condition + the rows table. Gain: the largest structurally, the riskiest.**

`ggml/src/ggml-cuda/mmvq.cu:931`
```c
-    constexpr bool split_rows = ncols_dst > 1 && !has_fusion && rows_per_cuda_block % nwarps == 0;
+    // sm_61 decode is the same problem the multi-column path had: with warps splitting K, only
+    // nwarps warps can ever work on a row and every block pays the shared reduction. Let each warp
+    // own rows_per_warp rows and walk all of K, with the block covering nwarps*rows_per_warp rows.
+    constexpr bool split_rows = !has_fusion && rows_per_cuda_block % nwarps == 0;
```
with `rows` 4 → 8 for the 32-value types so `rows_per_warp` stays 2. Then for q8_0 K=2048:
8 rows per block, 17 KB of weights per block, activation **13%** instead of 53%, no cross-warp
reduction, and a block-wide staged y (`stage_y_block`, `mmvq.cu:1094`) — but **one `__syncthreads`
per trip** instead of per block, which OPTLOG recorded at -4% on the 27B decode
(`OPTLOG.md:816-831`, table row at `:821`: block-wide activation stage 28.21 vs 29.32). Worth it only if P2 proves the
activation traffic is the co-limiter. Do not attempt before P2 reports.

---

## 5. Ranked summary

| # | change | file:line | old → new | effort | predicted | bucket | +t/s |
|---|---|---|---|---|---|---|---|
| P2 | q8_0 rows when K row ≤ 2560 B | `mmvq.cu:316`, `:1798-1799` | rows `2` → `4` | 2 edits | 143 → 175-200 GB/s | 45.3% | **+1.0-2.0** |
| P1 | q2_K warps | `mmvq.cu:695` | `4` → `2` | 1 edit | 123 → 140-175 | 7.1% | +0.2-0.4 |
| P3 | q4_K rows | `mmvq.cu:873` | `4` → `8` | 1 edit | 84 → 110-130 | 8.8% | +0.6-0.8 |
| P4 | q8_0 warps (P2's alternate arm) | `mmvq.cu:284-286` | `4` → `2` | 1 edit | 143 → 165-190? | 45.3% | +0.7-1.7? |
| P5 | `split_rows` for decode | `mmvq.cu:931` | `ncols_dst > 1 &&` | 2 edits + recount all shapes | 143 → 190-215? | 45.3% | +1.5-2.5? |

Ceiling honesty: the three quantised buckets carry 1.86 GB/token (1.45 q8_0 + 0.22 q2_K + 0.19
q4_K) in 14.1 ms — 55.8% of the profile's 1,620 ms, and 132 GB/s effective. At the card's 251 GB/s
that is 7.4 ms; at the 220 GB/s the same kernel already reaches on the FFN shape (`RESULTS.md:39`,
`d22f66882`) it is 8.5 ms. So **geometry alone is worth at most -5.7 ms/token, i.e. 30.6 → ~36.5
t/s (+19%)**, and realistically less because the q2_K/q4_K buckets are 16% of the time and the
roofline does not apply to their 86%/50% activation overhead. It cannot reach 39 t/s by itself;
that matches the profile's own budget line (`PROFILE:80`, 6.3 ms for geometry).

---

## 6. What I could not determine, and the cheapest way to settle it

1. **Registers and shared memory per instantiation**, which decides occupancy and therefore whether
   "warps resident" is still the binding constraint at K=2048. Everything in §2's rule 1 rests on it
   and I could not run `cuobjdump`. Resolve without the card, in one command:
   `cuobjdump -res-usage build/bin/libggml-cuda.so | grep -B2 -A4 mul_mat_vec_q`
   (needs the existing build directory, no rebuild, no GPU).
2. **Whether 143/123/84 GB/s reproduce in isolation.** The profile's numbers are sums over launches
   with mixed M; the harness numbers (`p40-docs/RESULTS.md`) are per shape. I cannot tell whether
   the q8_0 average launch is M=2048 or M=4096, and P2's tail risk lives exactly there.
3. **`n_ff_exp` / `n_embd` / the per-layer M values** of the real GGUF, so the block counts in §1
   are scaled correctly. Readable from the GGUF metadata without the card
   (`./build/bin/llama-gguf <file> dump` / `gguf_dump.py`).
4. **Per-thread overhead vs wave quantisation.** Whether a 5.36 MB kernel at 143 GB/s is losing
   to per-thread overhead or to 2.1-wave quantisation + launch ramp — the two predict *different*
   winners between P2 and P4, and no amount of reading resolves it.
5. **Which of the 166/142 q8_0 launches are the M<2048 ones.** The 142 bucket is the `small_k`
   instantiation (§3.2), so its launches all have `nrows_x < 2048`; but their exact M values would
   either confirm or refute the "keep m<2048 on rows=2" guard in P2.

**The single cheapest experiment — it resolves item 4, and it is the baseline every item above
needs anyway:**

```
# no rebuild, no code change, ~5 minutes on the card
./p40-matvec q8_0 2048 2048 1
./p40-matvec q8_0 2048 4096 1
./p40-matvec q8_0 2048 8192 1
./p40-matvec q8_0 5120 17408 1     # must reproduce 431 us / 220 GB/s, or the harness is not comparable
./p40-matvec q2_K 2048 1536 1
./p40-matvec q4_K 2048 1536 1
```

That table is the baseline every proposal above is scored against, and it is the only thing that can
tell `t0 + bytes/β` (P2 wins) from `trips per warp` (P4 wins). If the K=2048/M=4096 number comes
back at ~200 GB/s rather than 143, then **the in-model launch geometry is already right and the loss
is elsewhere — most likely the mixed-M launch mix plus ramp**, and the next thing to read is not
this file but the per-launch byte distribution in the nsys export (`--report cuda_gpu_kern_sum` gives
per-kernel averages only; a `--report cuda_gpu_trace` restricted to the two `mul_mat_vec_q<q8_0>`
rows would give the launch-to-launch spread).

---

## 7. Already killed — do not retest

From `OPTLOG.md` and `p40-docs/FINDINGS.md`, all measured on this card:

- One warp per block for 32-value types: 72 vs 210 GB/s (`p40-docs/FINDINGS.md:81`,
  `mmvq.cu:276-282`).
- Rows 8 with one warp; rows 16 with any warp (spills): `OPTLOG.md:1006-1015`, `1063-1080`.
- `__launch_bounds__` minblk to cap registers: spills, 60.01 vs 79.92 t/s (`OPTLOG.md:1013-1015`).
- Block-wide activation staging at 2 warps × 2 rows: -4% (`OPTLOG.md:821`).
- `P100_MMVQ_ROWS_N` 16 → 8 for the multi-column path: no effect (`OPTLOG.md:1656-1660`).
- Lowering `vdr` to buy occupancy: 30.11 → 27.00 → 21.34 t/s (`OPTLOG.md:891-899`).
- Padded weight stride (so the 34-byte blocks would align): impossible, mmq and mmvq share the
  tensor layout (`OPTLOG.md:141-144`).
- All `bpr`/`bpi` items above assume the `P100_MEMONLY`/`P100_NOY` probes in `vecdotq.cuh:6-8` stay
  at 0. If the activation cost needs pricing at K=2048, flipping `P100_NOY` to 1 and rerunning the
  harness is one sed and one build — that is the probe that produced "13.5% for the activation,
  under 1% for the whole dot product" at `mmvq.cu:1076-1081`, and the K=2048 number is unknown.

---

## 8. Suggested order

1. Run §6's harness table (no code change). Record it.
2. `cuobjdump -res-usage` on the existing build. Record REG/SHARED for
   `mul_mat_vec_q<q8_0,1,false,true>` / `<...,false,false>`, `<q2_K,...>`, `<q4_K,...>`.
3. P2 + the env kill switch (`mmvq.cu:1852`) as one patch, A/B on the harness, then `bench/run.sh`
   with a `geometry: ` arm in `engine-args.txt` for the end-to-end number.
4. P1 and P3 in the same patch (both single constants, different instantiations — independent).
5. P2-vs-P4 outcome decides whether P5 is worth touching.
