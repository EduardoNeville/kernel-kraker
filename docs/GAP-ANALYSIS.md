# Where the fork's 12% goes: GPU-timeline gaps, fork `810c9b821` vs stock `ca89968a2`

Source: two back-to-back nsys captures of the same command in one session.

```
./build/bin/llama-bench -m /home/eduardoneville/models/qwen4-35b-a3b/Qwen4-35B-A3B-Q2_K-00001-of-00003.gguf \
  -ngl 999 -fa on -ot per_layer_token_embd=CPU -p 0 -n 64 -r 1
```

| capture | tree | sqlite |
|---|---|---|
| `/tmp/forkprof2.nsys-rep`  | fork `810c9b821`    | `/tmp/forkprof2.sqlite` |
| `/tmp/stockprof.nsys-rep`  | stock `ca89968a2`   | `/tmp/stockprof.sqlite` |

Both captures exist as sqlite exports (no `nsys export` was needed, no GPU was touched).
Both ran **64 tokens** (`151832 / 2372.4 = 64.0` and `154497 / 2414.0 = 64.0`), so every
`/64` below is per token.

---

## Verdict in five lines

1. Neither trace uses CUDA graphs; both are one thread, one stream, plain `cudaLaunchKernel`.
   Every gap is the GPU waiting for the host.
2. Kernel busy is 1621.2 ms (fork) vs 1694.0 ms (stock) — the fork's compute advantage is real.
3. The fork adds **+767.9 ms of device idle over the run (+12.0 ms/token profiled)**, and
   **93.4% of it is in 50 µs–1 ms gaps**, not in the small-gap population and not in sync points.
4. Those gaps are **plain host C++, between two `cudaLaunchKernel` calls** — 940.1 ms with no
   CUDA call in flight (fork) vs 342.5 ms (stock). Not the driver, not a readback.
5. **95% of the delta is two fork-only fusions that are cheaper on GPU and much dearer on CPU:**
   enqueuing the `quantize_q8_1` that replaced a `get_rows` costs **266.9 µs** instead of 10.3 µs
   (**+484.9 ms**), and enqueuing the fused SSM conv decode costs **139.6 µs** instead of 13.0 µs
   (**+246.8 ms**). On this Pascal box the host, not the GPU, is the bottleneck.

---

## 0. Read this first: neither trace uses CUDA graphs

The brief expected the fork to run CUDA graphs on Pascal. It does not, in this capture, and
neither does stock. That removes the "inside a graph, a gap is device-side slack" caveat
entirely and makes every gap a host-side enqueue gap:

| property | fork `810c9b821` | stock `ca89968a2` |
|---|---|---|
| kernels | 151 832 | 154 497 |
| CUDA streams with kernel activity | **1** (`streamId` 14) | **1** (`streamId` 14) |
| CUDA contexts | 1 | 1 |
| `launchType` | all 1 = `REGULAR` | all 1 = `REGULAR` |
| `graphNodeId != 0` | **0 rows** | **0 rows** |
| `cudaGraph*` in `CUPTI_ACTIVITY_KIND_RUNTIME` | none | none |
| host threads issuing launches | 1 | 1 |
| `CUPTI_ACTIVITY_KIND_SYNCHRONIZATION` | 2545, all `Stream sync` | 3592, all `Stream sync` |
| `cudaEventRecord` | 975 (one `cudaEventCreateWithFlags`/`Destroy` pair) | 0 |

So: one compute thread, one stream, plain `cudaLaunchKernel` per kernel. **Every gap is the
GPU waiting for the host to enqueue the next kernel.** No cross-stream summing is needed and
no stream-subset selection was done — the whole timeline is one stream.

(The fork's 975 `cudaEventRecord` calls and stock's 3592 extra `cudaStreamSynchronize` calls are
not phases: sync-covered gaps account for 24 and 109 gaps respectively, ~2 µs each.)

This settles the first open question in the companion source reading, `docs/HOST-SUSPECTS.md` §0.1:
the measured runs did **not** replay CUDA graphs. That file's model — "the fork spends +2.4 µs on
every one of 2372 enqueued nodes" — is right about the mean but wrong about the shape: the extra
cost is not per-node, it is concentrated on two node types (see §5).

---

## 1. Method and units

All times are ns in the sqlite (`start`, `end` are ns on the global clock). Everything below is
printed in **ms** or **µs** and labelled. `1 ms = 1e6 ns`, `1 µs = 1e3 ns`.

* Window = `[min(kernel.start), max(kernel.end)]` = the 64-token inference. The 27 s-wide span of
  the raw trace also contains the **15.8 GB HtoD model load** (`cudaMemcpyAsync`, 2050 calls,
  19.7 s, `copyKind=1`), which is excluded by the window.
* Timeline = kernels **+ memcpy + memset** on stream 14, so a gap is real device idle, not time
  hidden under a copy. (`copyKind=2` = 65 DtoH × ~993 KB ≈ one logits readback per token;
  `copyKind=8` = 1690 DtoH × 512 B.)
* gap = `next_activity.start - prev_activity.end` on that merged timeline.
* "gaps ≥ 20 µs" = the reported population. All buckets below start at 20 µs.

**nsys inflates absolute numbers.** Both runs are host-bound *while profiled* (see §5): the
profiled wall is 86.6 ms/token (fork) and 74.5 ms/token (stock), against 35.9 / 31.6 ms/token
unprofiled from tg128. The fork→stock *ratio* and the *location* of the gaps are trustworthy;
the absolute ms are not. §6 restates the answer in unprofiled terms.

---

## 2. Totals (64 tokens, one stream)

| | fork | stock | fork − stock |
|---|---:|---:|---:|
| kernels | 151 832 | 154 497 | −2 665 |
| launches / token | 2372.4 | 2414.0 | −41.6 |
| **kernel busy** | **1621.2 ms** | **1694.0 ms** | **−72.8 ms** (−1.14 ms/tok) |
| memcpy + memset busy | 25.6 ms | 25.5 ms | +0.1 ms |
| all-GPU busy | 1646.8 ms | 1719.5 ms | −72.7 ms |
| window (first→last kernel) | 5543.1 ms | 4764.8 ms | +778.3 ms |
| **device idle in window** | **3896.2 ms (70.3%)** | **3045.3 ms (64.4%)** | **+850.9 ms** |
| GPU duty cycle | 29.2% | 35.6% | −6.4 pt |
| gaps ≥ 20 µs: count | 75 569 | 71 560 | +4 009 |
| gaps ≥ 20 µs: sum | 3199.6 ms | 2431.7 ms | **+767.9 ms** (= +12.0 ms/token) |
| mean / median / p90 gap | 42.3 / 27.1 / 43.8 µs | 34.0 / 25.8 / 36.2 µs | |
| max gap | 56.62 ms | 41.43 ms | |

The kernel-busy numbers reproduce the brief exactly (1621 vs 1694 ms), which validates the window.

---

## 3. Gap histogram, side by side

Gaps ≥ 20 µs, merged kernel+memcpy+memset timeline, per trace. `Δ` is fork − stock.

| bucket | fork n | stock n | fork ms | stock ms | **Δ ms** | Δ share | fork ms/tok | stock ms/tok |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 20–50 µs | 70 053 | 69 987 | 1964.1 | 1903.3 | **+60.8** | 7.9% | 30.69 | 29.74 |
| 50–200 µs | 4 224 | 1 425 | 350.5 | 89.8 | **+260.7** | 33.9% | 5.48 | 1.40 |
| 200 µs–1 ms | 1 174 | 40 | 477.8 | 20.6 | **+457.2** | 59.5% | 7.47 | 0.32 |
| 1–5 ms | 105 | 92 | 183.2 | 198.3 | −15.2 | −2.0% | 2.86 | 3.10 |
| > 5 ms | 13 | 16 | 224.0 | 219.6 | +4.4 | 0.6% | 3.50 | 3.43 |
| **total** | **75 569** | **71 560** | **3199.6** | **2431.7** | **+767.9** | | **50.0** | **38.0** |

Counts per token: fork 1180.8 gaps/token, stock 1118.1 gaps/token.

Read the last three rows against the fork-only column:

* the **1–5 ms** and **> 5 ms** buckets are *identical* in both traces (183.2 vs 198.3 ms and
  224.0 vs 219.6 ms; the two buckets together differ by 10.7 ms over the run = 0.17 ms/token,
  i.e. nothing). Those are the 63–64 per-token host readbacks:
  `DtoH ck2/993280B → HtoD ck1/8192B`, i.e. the logits copy back plus a small upload, the one
  genuine synchronisation point per token. **They are not the problem.**
* the 20–50 µs bucket — the one that would say "uniform launch/enqueue overhead" — contributes
  **+60.8 ms of 767.9 ms = 7.9%**, and part of that is inside the same launch calls discussed below.
* **93.4% of the extra idle sits in the 50–200 µs and 200 µs–1 ms buckets.** In the 200 µs–1 ms
  bucket the fork has **29× more gaps than stock** (1174 vs 40).

---

## 4. What the host was doing inside each gap

For every gap ≥ 20 µs, the host thread's `CUPTI_ACTIVITY_KIND_RUNTIME` records were intersected
with the gap interval. This separates "the host was blocked in the driver enqueuing work"
(launch path) from "the host was executing plain C++ and had not yet called CUDA" (CPU work in
the dispatch loop) from "the host was in a sync" (pipeline drain).

| gap class | fork n | fork ms | fork ms/tok | stock n | stock ms | stock ms/tok |
|---|---:|---:|---:|---:|---:|---:|
| `cudaLaunchKernel` covers ≥80% of gap | 6 663 | 249.7 | 3.90 | 1 668 | 140.9 | 2.20 |
| `cudaLaunchKernel` covers 20–80% | 64 667 | 1913.9 | 29.90 | 67 608 | 1870.6 | 29.23 |
| **no CUDA call in flight (host CPU)** | **2 088** | **940.1** | **14.69** | **120** | **342.5** | **5.35** |
| `cudaMemcpyAsync` covers gap | 1 250 | 64.8 | 1.01 | 1 112 | 45.0 | 0.70 |
| `cudaMemcpy2DAsync` covers gap | 640 | 21.7 | 0.34 | 476 | 13.9 | 0.22 |
| memcpy partial | 228 | 7.9 | 0.12 | 413 | 13.2 | 0.21 |
| `cudaStreamSynchronize` covers gap | 24 | 1.2 | 0.02 | 163 | 5.7 | 0.09 |
| `cudaEventRecord` covers gap | 7 | 0.3 | 0.01 | 0 | 0 | 0 |

Two facts:

1. **Sync points are excluded.** 24 gaps in the fork (1.2 ms total) sit on a stream sync. The
   fork does not stall on synchronisation — it stalls on the CPU.
2. **The launch path is a minor term.** Fully launch-covered gaps differ by +109 ms; the
   partially-covered mass is nearly equal (+43 ms). Per-launch CPU cost is 19.1 µs (fork) vs
   16.6 µs (stock) — +2.5 µs × 2372 launches = +5.9 ms/token of *potential* starvation, but only
   part of it lands in the timeline as a gap, and the distribution shows it does not.
3. **The excess is host CPU with no CUDA call in flight: +597.6 ms (940.1 vs 342.5), i.e.
   14.69 vs 5.35 ms/token.** That is 78% of the whole 767.9 ms delta and it is plain C++ in the
   graph-dispatch loop, not driver time.

### Is that CPU work intermittent or periodic?

Same measurement, absolute: consecutive CUDA API calls on the compute thread, interval between
`prev_call.end` and `next_call.start`, i.e. **host CPU time outside CUDA**, ≥ 20 µs:

| | fork | stock |
|---|---:|---:|
| CUDA API busy (host) | 49.70 ms/tok | 44.12 ms/tok |
| host CPU between API calls, total | 36.77 ms/tok | 30.23 ms/tok |
| of it, intervals ≥ 20 µs | **1248.6 ms (19.51 ms/tok)**, n = 8385 | **448.1 ms (7.00 ms/tok)**, n = 4533 |
| 20–50 µs | 4 582 | 4 315 |
| 50–200 µs | 2 250 | 113 |
| **200 µs–1 ms** | **1 457** | **21** |
| 1–5 ms | 87 | 71 |
| > 5 ms | 9 | 13 |

Bracketed on both sides by `cudaLaunchKernel → cudaLaunchKernel` in 8168 of 8385 fork cases:
this is CPU work in `ggml_cuda_compute_forward`'s dispatch, between two launches, on the same
single host thread. Delta over the run: **+800.5 ms = +12.5 ms/token**, and **+1436 of the extra
intervals are in the 200 µs–1 ms bucket**.

---

## 5. Which launch sites own it

Attribution by `correlationId`: for every kernel, the host interval from the previous CUDA API
call's end to that kernel's launch-call start is the CPU cost of *preparing that launch*. Ranked
(ms of host CPU, µs per instance, and how many instances exceed 200 µs):

### fork `810c9b821`

| kernel being prepared | n | host ms | µs/inst | n > 200 µs |
|---|---:|---:|---:|---:|
| **`quantize_q8_1`** | 20 930 | **687.8** | 32.9 | **1 049** |
| **`ssm_conv_decode_fused_f32<4>`** | 1 950 | **272.2** | **139.6** | **416** |
| `mul_mat_vec_q` (n=9100) | 9 100 | 118.7 | 13.0 | 1 |
| `mul_mat_vec_f<bf16>` | 5 915 | 82.7 | 14.0 | 1 |
| `scale_f32<float>` | 11 367 | 69.5 | 6.1 | 2 |
| `rms_norm_f32` | 5 459 | 66.9 | 12.3 | 0 |
| `mul_mat_vec_q` (n=10595) | 10 595 | 60.9 | 5.7 | 2 |
| `unary_op_kernel<op_sigmoid>` | 9 815 | 58.5 | 6.0 | 0 |
| `flash_attn_tile` | 650 | 55.0 | 84.6 | 1 |
| `topk_moe_cuda` | 2 600 | 53.4 | 20.5 | 1 |

### stock `ca89968a2`

| kernel being prepared | n | host ms | µs/inst | n > 200 µs |
|---|---:|---:|---:|---:|
| **`quantize_q8_1`** | 22 295 | **285.2** | 12.8 | 6 |
| `mul_mat_vec_f<bf16>` | 5 915 | 122.9 | 20.8 | 5 |
| `mul_mat_vec_q` | 9 295 | 112.3 | 12.1 | 3 |
| `scale_f32<float>` | 11 367 | 101.7 | 8.9 | 2 |
| `unary_op_kernel<op_sigmoid>` | 9 815 | 98.4 | 10.0 | 0 |
| `mul_mat_vec_f<float>` | 5 200 | 69.4 | 13.3 | 2 |
| `k_bin_bcast<op_add>` | 7 020 | 69.3 | 9.9 | 1 |
| `unary_op_kernel<op_silu>` | 5 330 | 67.7 | 12.7 | 1 |
| `rms_norm_f32` | 5 459 | 55.4 | 10.1 | 0 |
| `topk_moe_cuda` | 2 600 | 47.9 | 18.4 | 1 |

Everything except two sites is at parity. The two sites:

| site | fork | stock | delta |
|---|---:|---:|---:|
| preparing `quantize_q8_1` | 687.8 ms, 32.9 µs/inst, 1049 > 200 µs | 285.2 ms, 12.8 µs/inst, 6 > 200 µs | **+402.6 ms** (populations differ, see below) |
| preparing the SSM conv decode kernel | 272.2 ms, 139.6 µs/inst, 416 > 200 µs | 25.4 ms, 13.0 µs/inst, 1 > 200 µs (stock launches `ssm_conv_f32`) | **+246.8 ms** (+3.86 ms/tok) |

Caveat on the first row: it compares *all* `quantize_q8_1` in the fork against *all*
`quantize_q8_1` in stock, and the two sets are not the same population — the fork emits 1 890
quantizes at a graph slot where stock emits a `get_rows` instead, and stock emits 3 255 more
quantizes elsewhere. The honest, position-aligned comparison is in the next subsection, and it is
bigger than this row suggests (+484.9 ms).

Note the second row is not a regression in a shared kernel: the fork's *fused* SSM conv decode
(`ssm_conv_decode_fused_f32<4>`, 10.46 ms GPU) costs **139.6 µs of host time per launch** where
stock's unfused `ssm_conv_f32` (9.31 ms GPU) costs 13.0 µs — a 10.7× host-cost regression on 30.5
launches/token that buys 1.15 ms of GPU time back over 64 tokens. It is a net loss.

### Position-aligned: one graph slot carries 63% of the whole delta

The two traces issue the same 5200 `dsv4_hc_pre_f32` kernels, and the multiset of kernels that
follows them is **identical in both except for one class** (counts below are exact, matched on the
kernel-successor relation):

| kernel launched immediately after `dsv4_hc_pre_f32` | fork n | stock n | fork host prep | stock host prep |
|---|---:|---:|---:|---:|
| `mul_mat_vec_f<float,float>` | 2 600 | 2 600 | 24.3 ms (9.3 µs/inst) | 35.6 ms (13.7 µs/inst) |
| `mul_mat_vec_f<__nv_bfloat16>` | 650 | 650 | 5.7 ms (8.7 µs/inst) | 9.0 ms (13.8 µs/inst) |
| `scale_f32<float>` | 60 | 60 | 0.4 ms (7.3 µs/inst) | 0.6 ms (10.3 µs/inst) |
| **the one slot that differs** | **1 890 × `quantize_q8_1`** | **1 890 × `k_get_rows_float<float,float>`** | **504.4 ms (266.9 µs/inst)** | **19.5 ms (10.3 µs/inst)** |
| total | 5 200 | 5 200 | **534.8 ms (8.36 ms/tok)** | **64.6 ms (1.01 ms/tok)** |

**+484.9 ms = +7.58 ms/token at this single launch site — 63% of the entire 767.9 ms delta.**
(The fork additionally emits, at that same slot, the `mul_mat_vec_q` that consumes the
quantization: 1 890 launches at ~13 µs of prep ≈ +25 ms, which stock does not have at all.)

That class is not the same op made slower: **it is a different op.** It is part of a wholesale
replacement of `get_rows` launches in the fork:

| kernel | fork | stock |
|---|---:|---:|
| `k_get_rows_float<float,float>` | 195 | 2 210 |
| `k_get_rows_float_vec<float>` | 65 | 1 950 |
| `ssm_conv_decode_fused_f32<4>` | 1 950 | — |
| `ssm_conv_f32` | — | 1 950 |
| `quantize_q8_1` at hc_pre-successor slots | 1 890 | — |

So the fork traded ~3 900 `get_rows`/`ssm_conv_f32` launches for 1 950 fused conv launches and
1 890 `quantize_q8_1`+`mul_mat_vec_q` pairs. That is where the 41.6 fewer launches/token comes
from — and both replacements are enormously more expensive to **enqueue**:

| replacement | fork µs to enqueue | what it displaced | stock µs to enqueue |
|---|---:|---|---:|
| `quantize_q8_1` (q8_1 prep for `mul_mat_vec_q`) | **266.9** | `k_get_rows_float<float,float>` | 10.3 |
| `ssm_conv_decode_fused_f32<4>` | **139.6** | `ssm_conv_f32` | 13.0 |

Interpreting the 266.9 µs: the `quantize_q8_1` launch is emitted from inside
`ggml_cuda_mul_mat_vec_q`, so its prep window covers that whole node dispatch (the
`mmvq-f16` shape test, the q8_1 reuse-cache check, the byte computation) up to
`quantize_row_q8_1_cuda`. The window is bimodal — 958 of 1 890 cost ~424 µs, 932 cost ~21 µs —
which is a conditional path, not a constant cost. The SSM number is unimodal (median 131 µs,
p90 240 µs): a fixed ~130 µs of host work on **every** one of its 30.5 launches/token.

Caveat on this section: the slot correspondence is established from kernel-successor multisets
and the launch-count arithmetic, not from a graph dump — both captures have
`graphNodeId == 0`, so there is no graph structure in the trace to read.

### Where in the run

Not a phase, not a layer, not a token boundary. The pure-host-CPU gaps after `dsv4_hc_pre_f32`
are spread uniformly over all **81 `hc_pre` slots per token** (17–22 hits per slot, and 17–29
hits in every one of the 64 tokens). Median spacing 2.4 ms. So it is a per-dispatch property of
that code path, hit at random — not a specific layer, and not a warm-up.

---

## 6. The discriminating question, answered

> Is the fork's extra idle spread evenly across thousands of small gaps (launch/enqueue path)
> or concentrated in a few large ones (synchronisation points, e.g. after a host readback)?

**Neither of those two options, and unambiguously not the second one.** Concretely:

* **Not synchronisation points.** The genuine sync budget — the per-token logits `DtoH` readback
  plus stream syncs — is *identical or better* in the fork: the 1–5 ms bucket is 183.2 ms (fork)
  vs 198.3 ms (stock), the > 5 ms bucket 224.0 vs 219.6 ms, and sync-covered gaps total 1.2 ms vs
  5.7 ms. 63–64 readbacks per run, both traces, ~6.5 ms/token of unavoidable bubble. Delta ≈ 0.
* **Not evenly spread either.** The 20–50 µs bucket (70 053 vs 69 987 gaps — essentially the same
  population in both) accounts for only **7.9%** of the delta. The per-launch overhead is +2.5 µs,
  which on 2372 launches would be +5.9 ms/token if fully exposed; the timeline shows it is not.
* **It is concentrated in two launch sites, and those are not driver waits at all: they are
  plain host C++ between two `cudaLaunchKernel` calls.** `+597.6 ms` (78% of the delta) is
  "no CUDA call in flight", and by position-aligned attribution **95% of the delta** is two
  places where the fork enqueues a different op than stock:
  **+484.9 ms (63%)** for the `quantize_q8_1` it emits after `dsv4_hc_pre_f32` where stock emits a
  `get_rows`, and **+246.8 ms (32%)** for the fused SSM conv decode launch where stock launches
  two plain kernels. Everything else in both graphs is at parity.

In unprofiled terms: fork loses 4.3 ms/token of wall (35.9 vs 31.6) while saving 1.14 ms/token of
kernel time, so ~5.4 ms/token must be extra idle. The two sites above are +10.2 ms/token under
nsys; nsys roughly doubles host-bound time, which puts them at ~5 ms/token unprofiled — the whole
deficit. Removing them should recover the 12% and then some, because the kernel-time advantage
stays.

---

## 7. Fix targets

Both hot sites are code paths that exist only in the fork, at `810c9b821` in
`~/pkgs/src/llama.cpp-p40`, and both are **fusion optimisations that win on GPU time and lose far
more on host time**. Neither has an environment-variable off switch.

### Target 1 — the `mul_mat_vec_q`/`quantize_q8_1` that replaced a `get_rows` (+7.58 ms/tok)

The expensive host window ends with the `quantize_q8_1` launch, which is emitted from inside
`ggml_cuda_mul_mat_vec_q`, so the whole node dispatch sits in it:

* `ggml/src/ggml-cuda/mmvq.cu:2216` — `ggml_cuda_mmvq_f16_try(...)`, the Pascal-only fp16
  branch, runs on **every** `mul_mat_vec_q` before any q8_1 work.
* `ggml/src/ggml-cuda/mmvq.cu:2221-2266` — the fork's `mmvq_q8_1_*` reuse cache. Note the
  invariant it creates: **a `quantize_q8_1` launch only ever happens on a cache miss**
  (`q8_1_hit == false`), so all 20 930 recorded quantize launches are the miss path, including the
  `q8_1_bytes` recomputation and the `cudaMalloc`/`cudaFree` guard at `mmvq.cu:2235-2248`.
* `ggml/src/ggml-cuda/quantize.cu:549-575` — `quantize_row_q8_1_cuda`, the callee that emits the
  kernel; `ggml/src/ggml-cuda/mmvq-f16.cu:3058-3071` — `ggml_cuda_mmvq_f16_try` body
  (`mmvq_f16_shape_ok` + `mmvq_f16_prepare`) if the K≈2048 shape reaches it.
* Graph side, the adjacency: `src/models/qwen4exp.cpp:385-388` (`ggml_dsv4_hc_pre_gated`, enabled
  by the `fused_dsv4_hc_pre` probe in `src/llama-context.cpp:157` / `:355`) and the
  `build_lora_mm`/PLE path around `src/models/qwen4exp.cpp:370-381` and `:502` (`build_ple`).

The bimodal 424 µs / 21 µs split at 958 of 1 890 identical-shaped launches is the signature of a
*conditional* path in that block. Instrument that block first: a `clock_gettime` pair around
`ggml_cuda_mmvq_f16_try` and around the `q8_1_hit` block answers it in one run.

### Target 2 — the fused SSM conv decode launch (+3.86 ms/tok)

* `ggml/src/ggml-cuda/ssm-conv.cu:279` — `ggml_cuda_op_ssm_conv_decode_fused` (launcher;
  `<<<>>>` + `cudaGetLastError()` at `:296-298`).
* `ggml/src/ggml-cuda/ssm-conv.cu:293-295` — the `ggml_cuda_gdn_gather_lookup` call that is the
  point of the fusion ("the conv state's GET_ROWS may have been skipped").
* `ggml/src/ggml-cuda/ggml-cuda.cu:5936-5968` — the CONCAT-side fusion search: for every CONCAT
  node it walks up to **64 following nodes** doing `root()` walks and
  `ggml_cuda_is_view_or_noop`, then registers into `ggml_cuda_conv_decode_pending()` (a
  function-local static map).
* `ggml/src/ggml-cuda/ggml-cuda.cu:5969-5976` — the SSM_CONV side that consumes the pending entry
  and launches the fused kernel.

139.6 µs of host time per launch, on every launch, for a kernel that runs 5.4 µs on the device.
Against stock's unfused `ssm_conv_f32` (13.0 µs to enqueue, 4.8 µs on device) this fusion buys
1.15 ms of GPU time per run and costs 246.8 ms of host time. On this box it is a straight net
loss: revert it, or fix the ~130 µs per-call host cost before turning it back on.

---

## 8. What this analysis cannot say, and the one run that would

Both captures were made with `COLLECT_CPU_TRACE=false` (`META_DATA_CAPTURE`), so the trace has no
host stacks, no `osrt` table, and no `getrusage` markers. Everything in §5–§7 is a *timeline*
attribution: it proves which launch site the host CPU goes into, and it proves the CPU is not in
CUDA, but it cannot name the C++ statement. The 424 µs intermittent vs 131 µs fixed nature of the
two sites is consistent with two different mechanisms (a conditional path, and a per-call cost),
and both need the stack to confirm.

One run, no new kernels, resolves it:

```sh
nsys profile -t cuda,osrt,cuda-sw --cuda-um-cpu-page-faults=true -o /tmp/fork_cpu \
  ./build/bin/llama-bench -m <model> -ngl 999 -fa on -ot per_layer_token_embd=CPU -p 0 -n 64 -r 1
```

`osrt` gives the syscalls (this also tests the mmap/page-fault hypothesis for the CPU-side
`per_layer_token_embd` tensor, which the current traces cannot confirm or exclude), and the CUDA
trace stays comparable to the two captures analysed here.

Other limits: n = 1 run per binary; `-r 1` with no repetition means no run-to-run variance is
known; the two traces are from separate `llama-bench` processes in one session, so coarse machine
state (page cache, clocks) is shared but not guaranteed identical. The 2 665-kernel-count
difference and the differing per-token kernel mix mean the two histograms are compared as
populations, not kernel-by-kernel.

---

## 9. Reproduction

No `sqlite3` CLI on this box; python's stdlib module was used throughout. Full analysis is
reproducible from the two `.sqlite` files with:

```python
import sqlite3
def tables(f):
    c = sqlite3.connect(f)
    ks = c.execute("select min(start),max(end) from CUPTI_ACTIVITY_KIND_KERNEL").fetchone()
    acts  = [(s,e,'K',n) for s,e,n in c.execute("select k.start,k.end,s.value from CUPTI_ACTIVITY_KIND_KERNEL k "
                                                 "join StringIds s on s.id=k.demangledName")]
    acts += [(s,e,'M',f"ck{ck}") for s,e,ck in c.execute("select start,end,copyKind from CUPTI_ACTIVITY_KIND_MEMCPY "
                                                 "where start>=? and end<=?", ks)]
    acts += [(s,e,'S','memset') for s,e in c.execute("select start,end from CUPTI_ACTIVITY_KIND_MEMSET "
                                                 "where start>=? and end<=?", ks)]
    acts.sort()
    gaps, prev, pn = [], None, None
    for s,e,_,n in acts:
        if prev is not None and s > prev: gaps.append((s-prev, pn, n))
        if prev is None or e > prev: prev, pn = e, n
    return ks, gaps
```

then bucket `gaps` on 20/50/200/1000/5000 µs and divide by 64. For §5, join
`CUPTI_ACTIVITY_KIND_RUNTIME.correlationId` to `CUPTI_ACTIVITY_KIND_KERNEL.correlationId`, keep
`globalTid` = the thread with the most `cudaLaunchKernel_v7000`, and take
`launch_call.start - previous_API_call.end`.
