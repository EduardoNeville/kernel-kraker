# Proposal 03 — the 2,372 launches: what they are, and the four that can go

Date 2026-12-12. Input: `docs/PROFILE-2026-12-12.md` (nsys on 1×P40, Qwen4-35B-A3B Q2_K,
`-ngl 999 -fa on -ot per_layer_token_embd=CPU -p 0 -n 64`) and the fork at `810c9b821`
(branch `p40-optimizations`, + patch 01). **No GPU run, no rebuild.** Everything below is
either (a) a number from that profile, (b) a number derived from the GGUF tensor table and
the builder source, or (c) explicitly flagged as unverifiable from source, with the one
measurement that settles it. Line numbers are as of `810c9b821`; patch 01 touches only
`src/llama-vocab.cpp`, and a working-tree edit in `ggml-cuda/mmvq.cu` (matvec geometry) landed
while this was written, so `mmvq.cu` lines after ~300 may be off by ~10.

## Verdict

1. **The MoE expert loop is already fused.** 3 launches per layer (gate, up, down), 120
   launches/token. The "8 experts × 3 matvecs × 40 layers = 960" in the profile is wrong:
   at `n_tokens = 1` the 8 experts live in `blockIdx.y` of one kernel
   (`ggml-cuda.cu:2722-2730` → `mmvq.cu:1701-1712`). There is nothing to win there.
2. **2,372 is not an expert-loop number, it is ~59 launches per layer** (40 layers,
   ~24 of them matvec+quantise). The layer is a ~60-node chain, not a 24-node expert fan-out.
3. **327 `quantize_q8_1` is already the floor of the existing cache** — it is exactly
   8 per layer (independent activation × type groups), and the cross-matvec cache
   (`090f53560`, `mmvq.cu:2170-2205`) is already removing 3-4 per layer. Only **40** more
   are recoverable, and only from a 3-line key change.
4. **What is outside the CUDA graph on this card is small.** `llama-bench` has no sampler and
   no logits readback (`llama-bench.cpp:2194-2225`); the captures are per backend split and
   there is one GPU split per token. The captured region is ~2,372 nodes launched as 5
   `cudaGraphLaunch` calls (`chunk_size = 512`, `ggml-cuda.cu:3741-3747`). The residual
   7.4 ms is **serial dependency latency inside the graph** (~3.1 µs per node on GP102,
   no PDL, no `cp.async`, no concurrent dependent kernels), which no capture setting fixes.
5. **Realistic launch recovery: 1.5-2.0 ms of the 7.4 ms**, i.e. 30.6 → ~32.5 t/s, not 55. The
   budget line "launch reduction: up to 7.4 ms → 55 t/s" in the profile should be revised down.
   Launch work is the *third* lever, after matvec geometry (6.3 ms) and the bf16 hc/shared path.

---

## 1. Accounting for 2,372

### 1.1 The layer is 40 × (2 × hyper-connection block + attention + 2 × hc-combine + MoE/FFN)

`qwen4exp` per layer, from `src/models/qwen4exp.cpp:489-556`:

| step | builder | file:line |
|---|---|---|
| hc mix (attention) | `build_hc_mix` | `qwen4exp.cpp:505` → `:348` |
| token mixer | `build_layer_attn_linear` / `build_layer_attn` | `:518` / `:520` |
| hc combine | `build_hc_combine` | `:532` → `:417` |
| hc mix (ffn) | `build_hc_mix` | `:534` |
| MoE + shared expert | `build_layer_ffn` | `:541` → `:1224` |
| hc combine | `build_hc_combine` | `:546` |

From the GGUF: 40 layers, 30 gated-delta-net (layers 0,1,2,4,…) and 10 QSA layers (3,7,11,…),
`hyper_connection.count = 4`, `hyper_connection.low_rank = 256`, 256 experts top-8 + 1 shared,
`ple.layers = [1]` (one PLE layer only, `qwen4exp.cpp:86-105`).

### 1.2 Top-down: measured instances, attributed

Kernel rows are the profile's, per token. The attribution column is derived from the *tensor
table* (matvec weight → builder), which is exact: each row below is a specific weight tensor.

| measured (nsys) | /token | attributed to (builder) | predicted | Δ |
|---|---|---|---|---|
| `mul_mat_vec_q<q8_0>` (row 1) | 166 | hc `*_down_inject`/`*_up`, `attn_qkv_gate`, `attn_q/k/v/output`, `*_shexp`, PLE k/v, `output` | **303** (both rows) | +1.7% |
| `mul_mat_vec_q<q8_0>` (row 2) | 142 | *same op class* — two template instantiations, not two op classes | — | — |
| `mul_mat_vec_q<q2_K>` | 81 | MoE gate + up, `build_lora_mm_id` ×2 | 80 | +1 |
| `mul_mat_vec_q<q4_K>` | 41 | MoE down, `build_lora_mm_id` ×1 | 40 | +1 |
| `mul_mat_vec_f<bf16,128/256>` | 42+92 | `hc_ffn_up`, `hc_ffn_down_inject`, `ssm_beta_alpha`, `indexer.q/k_proj`, head | 132 | +2 |
| `mul_mat_vec_f<f32,256>` | 81 | router `ffn_gate_inp` + `ffn_gate_inp_shexp` | 80 | +1 |
| `quantize_q8_1` | 327 | `mmvq.cu:2203`, 8 groups/layer | 322 | +1.5% |
| `topk_moe_cuda<256>` | 41 | router chain fused (`ggml-cuda.cu:4180`, `:5081`) | 40 | +1 |
| `gated_delta_net_cuda` | 30 | one per GDN layer (`qwen4exp.cpp:1207`) | 30 | 0 |
| `rms_norm_f32<1024>` | 85 | `hc_norm` ×2/layer (`qwen4exp.cpp:362`) | 80 | +5 |
| `dsv4_hc_pre_f32` | 81 | `build_hc_mix` fused node (`:387`) | 80 | +1 |
| `dsv4_hc_post_f32` | 81 | `build_hc_combine` fused node (`:432`) | 80 | +1 |
| `scale_f32` | 178 | `1/hc` (`:373`), `2*sigmoid` (`:427`), GDN l2 norm (`models.h:14`) | ~178 | — |
| **subtotal** | **1,468** | | | |
| everything else | **904** | elementwise/copies/get_rows/set_rows, ~22.6/layer — see 1.3 | | |
| **total** | **2,372** | | | |

Measured matvecs (645) vs the tensor-derived 635: **+1.5%**, and the same +1.5% appears in
quantise and in every named row. It is the sampling artefact of `151,832/64 = 2,372.4`
(not every token has every instance), not a modelling error.

**Correction to the profile's kernel table:** the row labelled "output head" (142, 5.4%) is not
the output head. `output.weight` is one Q8_0 matvec per token. The 166/142 split is two
template instantiations of `mul_mat_vec_q<q8_0>`; both are the same 303-launch op class.

### 1.3 Bottom-up: what one layer emits

Per layer, launches (after the fork's existing fusions), with the builder that emits them:

| group | GDN layer | QSA layer | emitted by |
|---|---|---|---|
| matvecs | 15 | 18 | see 1.4 |
| `quantize_q8_1` | 8 | 8 | `mmvq.cu:2203` |
| hc: norm+mul, scale, silu, hc_pre | 4 per mix × 2 = 8 | same | `qwen4exp.cpp:362,373,380,387` |
| hc: sigmoid, scale, hc_post | 3 per combine × 2 | same | `:426,427,432` |
| GDN: sigmoid, add, softplus, mul | 4 | — | `:1129,1132,1133,1135` |
| GDN: conv chain | 1 (fused CONCAT→CPY→SSM_CONV→SILU, `ggml-cuda.cu:3561-3570`) | — | `:1399,1157,1160` |
| GDN: l2 norm ×2, norm_gated | 5-7 | — | `:1193,1194,1213`, `models.h:14` |
| GDN: gated_delta_net | 1 | — | `:1207` |
| QSA: indexer chain | — | ~19 | `build_qsa_sel` `:810-947` (`:827,839,862,871,876,888`) |
| QSA: cpy_k/cpy_v, rope, q_norm, sigmoid gate | 2 | 6 | `qwen4exp.cpp:983,984,1032,1073` |
| MoE: topk_moe, swiglu, weights mul, aggregation adds | 1+1+1+**7** | same | `llama-graph.cpp:2317/2383` fused; `:2528`, `:2624`, `:2640`, `:2649` |
| shared expert: sigmoid, mul, swiglu, mul, add | 5 | same | `qwen4exp.cpp:1256-1265` |
| **total** | **58-65** | **63-72** | |

The weighted average must be **59.3** (2,372/40), and this inventory straddles it: 30 layers
at ~58-65 plus 10 at ~63-72 is 2,370-2,670. The swing is almost entirely one item — the **7
aggregation adds** (`llama-graph.cpp:2639-2651`): 280 launches/token (12% of everything) if they
run as 7 kernels, 40 if the fork's `moe_weighted_reduction` matcher (`ggml-cuda.cu:4445-4531`)
collapses them. That is 7 launches/layer, i.e. exactly the ~4-5% that separates my upper
estimate from the measurement. There is **no `moe_weighted_reduction` row in the profile's
top-14**, but the top-14 only covers 90.7% of GPU time, so this is not settled either way.
**This is the first thing to check (§6.1)** — it is also the largest single fix in §5.

### 1.4 Where the 15 (18) matvecs per layer are

| # | weight (type) | builder | file:line |
|---|---|---|---|
| 1 | `hc_attn_down_inject` (Q8_0) | `build_hc_mix` | `qwen4exp.cpp:371` |
| 2 | `hc_attn_up` (Q8_0) | `build_hc_mix` | `:381` |
| 3 | `hc_ffn_down_inject` (BF16) | `build_hc_mix` | `:371` |
| 4 | `hc_ffn_up` (BF16) | `build_hc_mix` | `:381` |
| 5 | `attn_qkv_gate` (Q8_0, K=2048→M=12288) | `build_qkvz` | `:670-697` |
| 6 | `ssm_beta_alpha` (BF16) | `build_layer_attn_linear` | `:1112` |
| 7 | `ssm_out` (Q8_0) | `build_layer_attn_linear` | `:1218` |
| 5-8' | `attn_q/k/v/output` (Q8_0 ×4, QSA layers) | `build_layer_attn` | `:1024,1035,1038,1080` |
| 9-10' | `indexer.q_proj`, `indexer.k_proj` (BF16, QSA layers) | `build_qsa_sel` | `:827,862` |
| 8 | `ffn_gate_inp` (F32, router) | `build_moe_ffn` | `llama-graph.cpp:2299` |
| 9-10 | `ffn_gate_exps`, `ffn_up_exps` (Q2_K, `mul_mat_id`) | `build_moe_ffn` | `:2472`, `:2485` |
| 11 | `ffn_down_exps` (Q4_K, `mul_mat_id`) | `build_moe_ffn` | `:2598` |
| 12 | `ffn_gate_inp_shexp` (F32) | `build_layer_ffn` | `qwen4exp.cpp:1256` |
| 13-15 | `ffn_up_shexp`, `ffn_gate_shexp`, `ffn_down_shexp` (Q8_0) | `build_layer_ffn` | `:1248-1251` |

Plus, once per token: `build_hc_mix` for the head (`:564`, 2 matvecs, both hc weights happen to
be BF16 here), `output` (`:572`, Q8_0), `ple_key`/`ple_value` (`:1434-1435`, Q8_0).

---

## 2. Is the MoE expert loop fused today? Yes — 3 launches per layer, not 24.

`build_layer_ffn` calls `build_moe_ffn` with separate `gate_exps`/`up_exps` tensors
(`qwen4exp.cpp:1228-1240`, `create_tensor_gate_up_exps` at `:297` has no `gate_up` tensor in
this GGUF — the file has `ffn_gate_exps` and `ffn_up_exps` as two Q2_K tensors, so
`gate_up_exps == nullptr` and the split path at `llama-graph.cpp:2472/2485` runs).

Dispatch for `n_tokens = 1`:

- `ggml_cuda_mul_mat_id` (`ggml-cuda.cu:2715`): `ne2 = dst->ne[2] = 1 ≤
  get_mmvq_mmid_max_batch(Q2_K, sm_61) = 4` (Q4_K = 5, Q8_0 = 4; `mmvq.cu:385-410`), and
  `src0` is quantised → `ggml_cuda_mul_mat_vec_q(ctx, src0, src1, ids, dst)` — **one launch**,
  `ggml-cuda.cu:2722-2730`.
- The MMID variant puts the experts in the grid: `block_nums(nblocks_rows, nchannels_dst)`
  with `nchannels_dst = n_expert_used = 8` (`mmvq.cu:1701-1712`, kernel
  `mul_mat_vec_q_moe<type, rows_per_block, …>`), and reads `ids` in-kernel.
- `ggml_cuda_mul_mat_id_needs_sync()` returns false for this shape
  (`ggml-cuda.cu:2693-2697`), which is *why* CUDA graphs remain legal here
  (`ggml-cuda.cu:3599-3610`). The synchronising fallback at `:2760» (host loop over experts,
  `cudaStreamSynchronize`) is never reached at batch 1.

So the MoE is **3 launches + 2 quantise per layer = 200 launches/token** including the shared
expert, i.e. 8.4% of 2,372. The profile's item 3 ("~24 launches per layer × 40") and its
960-launch hypothesis are refuted by the instance counts themselves (81 + 41 = 122 expert
launches/token, and 2 q2_K per layer is exactly gate+up).

### What a "one launch per layer" variant would need, and why not to

A single MoE launch must join *gate/up* (needs all 8 experts' rows) and *down* (needs the
swiglu result of those same rows) with a grid-wide barrier in between. On GP102 (30 SMs) the
present grid is 2 blocks/SM × 256 rows × 8 experts ≈ 1,024 blocks; a cooperative launch
(`cudaLaunchCooperativeKernel`) on 30 SMs with usable occupancy is ≤ ~120 blocks, so the
launch either does not fit or degenerates to one persistent block per SM with a row loop —
which loses the 8-way expert parallelism that makes this kernel 123 GB/s today. **Don't.**

The *reachable* variant is 2 launches instead of 3 (+1 quantise saved):
fold the swiglu of gate/up into the gate/up matvec's epilogue and the expert-weight mul into
the down matvec's, i.e. `mm_fusion_args` (`ggml_cuda_mm_fusion_args_device`, `common.cuh:1731-1745`,
consumed at `mmvq.cu:1672`, `:2050-2160`)
— the same mechanism the fork already uses for SwiGLU with `fusion.shared_up`
(`mmvq.cu:1710`) and for the `moe_weighted_reduction`. Closest existing kernels to extend:

| kernel | what it already does | file:line |
|---|---|---|
| `mul_mat_vec_q_moe` | 8 experts in `blockIdx.y`, ids in-kernel, optional shared-up fusion | `mmvq.cu:1671-1720` (+`1710`) |
| `ggml_cuda_op_moe_weighted_reduction` | folds `down × router_weight` + the 7 expert-sum adds into one kernel | `ggml-cuda.cu:4445-4531`, op at `:5031-5041` |
| `ggml_cuda_p60_moe_gemm` | the multi-token / prefill grouped-GEMM path | `p60-moe-gemm.cuh`, dispatch `ggml-cuda.cu:2743-2747` |
| `topk_moe` | router softmax→top-k→weights in one launch | `topk-moe.cuh`, `ggml-cuda.cu:4180` |

Value if done: 2 launches/layer + 40 quantise = 120 launches ≈ 0.3 ms, at the risk of touching
the fp32 epilogue of the hottest expert kernel. Ranked low (§5) for that reason.

---

## 3. What is inside the CUDA graph, and what the +12% bought

Rules, all in `ggml/src/ggml-cuda/ggml-cuda.cu`:

| rule | line |
|---|---|
| arch gate: `cc < VOLTA` disables graphs unless `GGML_CUDA_GRAPHS_PRE_VOLTA` is set | `6500-6536` (`set_enabled`), `common.cuh:1333` (`is_enabled`) |
| `GGML_CUDA_DISABLE_GRAPHS` (the harness's "off" arm) | `common.cuh:1334` |
| single-token-only mode `=3` (skip `>1`-token matmuls / FA) | `3582-3612` |
| capture is refused if any `MUL_MAT_ID` needs a stream sync | `3597-3610` (not our case, §2) |
| property stability: every node's `ne/nb/data/op_params/src` must be identical or the graph is re-captured | `3645-3712`; debug print at `3695-3712` |
| q8_1 activation buffer moved ⇒ re-capture (`mmvq_q8_1_epoch`) | `3650-3656`, `common.cuh:1310-1323` |
| capture is per **split**, keyed on `cgraph->nodes[0]` | `3641-3643`, `6540-6560` |
| captured in chunks of 512 nodes, one `cudaGraphLaunch` per chunk | `3741-3747`, `6526-6560` |

What is **outside** any capture for our exact command:

1. **The CPU split.** `-ot per_layer_token_embd=CPU` puts the 160 M-row PLE table on the host;
   `build_inp_ple` gathers 8 rows on the CPU (`qwen4exp.cpp:1406-1424`, `:1419`) and the result
   is copied to the GPU between splits. Only layer 1 consumes it (`is_ple` = {1}), so this is
   one split boundary + a 4 KiB H2D per token, not a per-layer cost.
2. **The per-token input uploads**: 2,895 `cudaMemcpyAsync` = **45/token, 82% of host API
   time**. These are `set_input` for the QSA k-pool (`qwen4exp.cpp:786-796`), the per-layer
   K/V idx tensors, and the PLE row list (`qwen4exp.cpp:1290`). They are *inputs*, so they are
   unavoidably outside the captured region and are re-enqueued every token.
3. **5 graph launches/token** (2,372 nodes / 512), not one.

What is **not** outside, contrary to the three hypotheses in the brief:

- **The sampler**: `llama-bench` never samples and never reads logits — its decode loop is
  `llama_decode` of one random token, 16/32 times, then one `llama_synchronize`
  (`llama-bench.cpp:2194-2225`). There is no vocab readback in this measurement.
- **Top-k/argmax readback**: the router's top-k is a device-side fused kernel
  (`topk_moe`, 41/token); nothing comes back to the host.
- **The PLE host hashing** is real but tiny (8 hashes/token + a 32 B upload).

So the remaining 7.4 ms idle (measured at 30.6 t/s = 32.7 ms/token against 25.3 ms of GPU
busy) sits **inside** the captured region: 2,372 serially dependent nodes. Arithmetic:
graphs off 27.34 t/s → 36.6 ms/token → 11.3 ms idle (4.8 µs/node); graphs on → 32.7 ms/token
→ 7.4 ms idle (**3.1 µs/node**). The capture removed the host enqueue part of the gap
(4.8 → 3.1 µs) and cannot remove the rest: on sm_61 there is no programmatic dependent launch,
no `cp.async` (`cp-async.cuh` is sm_80+), and consecutive dependent kernels do not overlap, so
~2-3 µs per node in a 60-deep chain is hardware floor, not overhead.

Consequence for the roadmap: **the only way to buy back the remaining idle is fewer nodes per
layer, and the ceiling is one dependency latency per *stage*, ~10-15 nodes/layer.** Cutting
from 59 to 25 nodes/layer would recover ~4 ms; cutting 2,372 by 400 (the concrete fixes in §5)
recovers ~1.2 ms.

---

## 4. `quantize_q8_1`: 327 is already the floor of the current cache

`quantize_q8_1` is issued from exactly one place — `ggml_cuda_mul_mat_vec_q`,
`mmvq.cu:2203` — and it is **already skipped** when consecutive matvecs share the activation:
the cache at `mmvq.cu:2170-2205` keys on `(src1 node, src1 data ptr, src0 type, q8_1 bytes)`
and is invalidated once per graph evaluation (`ggml-cuda.cu:6544`). It landed in `090f53560`
and is in `810c9b821` — **the profile was taken with it on.**

Derived count: 8 groups per layer, both layer types = 320, + head + PLE = 322, measured 327.

| # | group (per layer) | src0 type | quantise today |
|---|---|---|---|
| 1 | `hc_attn_down_inject` | Q8_0 | 1 |
| 2 | `hc_attn_up` | Q8_0 | 1 |
| 3 | `attn_qkv_gate` (GDN) or `attn_q,k,v` (QSA) | Q8_0 | 1 (3 matvecs share) |
| 4 | `ssm_out` / `attn_output` | Q8_0 | 1 |
| 5 | `ffn_gate_exps` + `ffn_up_exps` | Q2_K | 1 (2 matvecs share) |
| 6 | `ffn_down_exps` | Q4_K | 1 |
| 7 | `ffn_up_shexp` + `ffn_gate_shexp` | Q8_0 | 1 (2 share) |
| 8 | `ffn_down_shexp` | Q8_0 | 1 |

Groups 5 and 7 read **the same `cur` tensor** (`llama-graph.cpp:2437` reshape for the experts,
`qwen4exp.cpp:1246` for the shared expert) and are quantised twice — once because the key
contains `src0->type` (Q2_K vs Q8_0) and again because the MoE path's `src1` is a
`reshape_3d` view node while the shared expert's is the untouched 2-D tensor
(`ctx.mmvq_q8_1_src1[dev] == src1` compares node pointers, `mmvq.cu:2177`), even though the
data pointer is identical.

**Both key components are unnecessary:**
- `type_src0` is dead at the quantiser: `quantize_row_q8_1_cuda` takes it and immediately does
  `GGML_UNUSED(type_src0)` (`quantize.cu:573`). The type-dependent q8_1 layouts
  (`ds4/d4/d2s6`) belong to `quantize_mmq_q8_1_cuda` (`quantize.cu:575+`), a different
  function on the MMQ path — mmvq always uses the plain 32-element block layout.
- A node pointer is not a buffer identity: `reshape_3d(cur, n_embd, 1, n_tokens)` shares
  `data`, `nb[0]`, dominates the same memory and only differs in `ne[1]`.

Fix = key on the buffer, not the node, and drop the type: **40 launches/token (0.1 ms)**.
Everything else in the 327 is a genuinely distinct activation; there is no larger prize here.

Also worth knowing: 327 quantise launches are only 2.6% of GPU time but 13.8% of launches, and
each is ~2-4 µs of *idle* either side. They are a launch-count problem, not a bandwidth one —
but the bandwidth they cost is real too (each rewrites the whole 2 KiB activation).

---

## 5. Ranked fixes

Cost model: **2.4 µs/launch** (the profile's off-graph gap) but only **~1.2-1.7 µs
recoverable per launch** given the 3.1 µs/node floor and that fusion removes the node, not the
dependency. Column "ms" uses 1.5 µs × launches removed.

| # | fix | launches removed | ms/token | risk | cheapest A/B |
|---|---|---|---|---|---|
| 1 | **Check whether the 7 MoE aggregation adds are fused at all**; if not, make `moe_weighted_reduction` match this graph (it should — see §5.1) | 280 | 0.42 | low (the kernel exists and is used elsewhere) | count `add` instances/token in `nsys stats --report cuda_gpu_kern_sum` (7×40=280 vs 0). One command, no rebuild. |
| 2 | **Route `build_hc_combine`'s `sigmoid`+`2·` into `dsv4_hc_post`**. The kernel already implements it (`p = gate_out*sigmoid(gate_in*p)`, `dsv4-hc.cu:192-195`; op wrapper `:283-303`); only the *matcher* is wrong: `hc_post_gate_ops` demands `{SCALE, SIGMOID, SCALE, HC_POST}` (`ggml-cuda.cu:4676-4678`) while `qwen4exp` emits `{SIGMOID, SCALE, HC_POST}` (`qwen4exp.cpp:426-432`), so it never fires on this model | 80 | 0.12 | low — add the 3-node form with `gate_in = 1.0f`; the kernel path exists | `nsys` count of `sigmoid_f32` + `scale_f32` before/after; PPL gate |
| 3 | **Fold `1/hc` + `silu` in `build_hc_mix`** into one unary (`qwen4exp.cpp:373-380`) | 80 | 0.12 | low | same |
| 4 | **Fold `sigmoid(beta)`, `+dt`, `softplus`, `·ssm_a` into `gated_delta_net`** (`qwen4exp.cpp:1129-1135`) — the op already consumes both `gate` and `beta` (`:1207`) | 120 | 0.18 | medium (fork-owned HOT kernel, 2.3% of GPU time; numerics of the fp32 epilogue change) | `test-backend-ops -o GATED_DELTA_NET`, PPL, then t/s |
| 5 | **q8_1 cache key on buffer + drop type** (§4) | 40 | 0.06 | low | `nsys` count of `quantize_q8_1` (327 → ~287), PPL unchanged |
| 6 | **MoE 3 launches → 2** via mm-fusion (swiglu in the gate/up epilogue, weight mul in the down epilogue) | 80 (+40 quantise) | 0.18 | high (hottest expert kernel) | `test-backend-ops -o MUL_MAT_ID`, PPL, nsys |
| 7 | **One launch per MoE layer** | 80 | 0.12 | very high, and physically blocked on 30 SMs (§2) | — do not attempt |

Order of work: 1 → 2 → 3 → 5 → 4 → 6. Items 1-3+5 are worth ~0.7 ms = 2% and are all
"code already exists, wire it up". Items 4 and 6 are worth another 0.5 ms for real kernel risk.

**Cross-check that #2 and #3 are still live, from the profile itself:** `scale_f32` = 178/token
= 4 per layer × 40 + 18. The four are the two `hc_mix` `1/hc` scales (`qwen4exp.cpp:373`) and
the two `hc_combine` `2.0` scales (`:427`). If either fusion already fired, that row would be
~98 or ~138. So both are still one launch each, and both `sigmoid_f32`/`silu_f32` (which do not
appear in the top-14 at all, i.e. they are in the 904) are too.

**Explicitly not worth it:** anything that tries to cut the *matvec* launch count (they are
645 of 2,372 and each is 10-200 µs of real work — launch cost is 2% of their time). The
4-launch `hc_mix`→`hc_pre` chain is already the model of what to do everywhere else.

### 5.1 Why #1 is first even though it might already be done

`llama-graph.cpp:2639-2651` emits 8 `VIEW`s and 7 `ADD`s over the `[n_embd, 8, 1]` down
output. The matcher at `ggml-cuda.cu:4445-4531` accepts exactly that shape of graph
(MUL of experts × router weights, then `VIEW`/`ADD` in any interleaving, `n_expert_used` 2-15)
and `ggml_cuda_op_moe_weighted_reduction` collapses it to one launch. Nothing in the source
*prevents* it from firing, so either it fires (and the 904-launch residual has ~520 other
launches unexplained) or it does not (and 280 of 904 are here). One kernel-sum query decides
which; the profile does not include it.

---

## 6. The measurements that replace every "cannot tell from source" above

All are cheap and none require a rebuild, except where noted.

1. **The full kernel list (settles §1.3, #1, and the 904 residual).**
   `nsys stats --report cuda_gpu_kern_sum <rep>` — the profile publishes only the top 14
   (90.7% of time); the residual bucket *is* the launch problem and we have never seen its
   rows. Look for `moe_weighted_reduction` (40), `add_f32` (280 vs ~40), `silu` (120),
   `sigmoid` (160), `concat`/`get_rows`/`cpy`.
2. **Host vs GPU per decode token (settles §3).**
   `LLAMA_UBATCH_PROFILE=1` — implemented at `src/llama-context.cpp:1685-1794`, prints per
   ubatch: `build+alloc / set_inputs / compute enqueue / prev-ubatch GPU wait`. With `=1` it
   profiles single-token ubatches only (`:1695`). If `build+alloc`+`set_inputs` is < 0.5 ms,
   the 7.4 ms is inside the graph and item 4 of the verdict stands. (Note: this fork's
   `LLAMA_TL=1` timeline exists only in the server/speculative paths —
   `tools/server/server-context.cpp:21-23`, `common/speculative.cpp:2074` — so it prints
   nothing for `llama-bench`. `LLAMA_UBATCH_PROFILE` is the right instrument here.)
3. **Whether the graph replays or re-captures (settles the ±3 ms of §3).**
   `GGML_CUDA_GRAPH_DEBUG=1` on the exact bench command: each token prints `CUDA Graph id N
   reused` or `CUDA graph update: n_nodes N, node i '<name>' (<op>) changed: <field>`
   (`ggml-cuda.cu:3695-3712`). A per-token `changed: ne` here would name the tensor whose shape
   churns (prime suspect: the QSA k-pool inputs, `qwen4exp.cpp:786-796`, whose `n_pool`/`n_kv`
   follow the context) and would explain the remaining gap better than any fusion.
4. **Gap distribution inside one replay (settles verdict #4).**
   `nsys stats --report cuda_gpu_trace` > then histogram `next.start - prev.end` within a
   token. Uniform ~3 µs across all nodes ⇒ per-node dependency latency (fusion is the only
   answer); bimodal with 20-50 µs spikes aligned with `cudaMemcpyAsync` ⇒ host input uploads.
5. **q8_1 hit rate (§4, #5).** No counter exists; the cheap proxy is the `quantize_q8_1`
   instance count in the same nsys report before/after the key change (327 → ~287 expected).
   If a counter is wanted, `GGML_CUDA_MMVQ_Q8_1_STATS` is 6 lines in `mmvq.cu` — but the nsys
   count is free.

---

## 7. Patch proposals

Each is a separate, gateable patch, smallest first.

**P1 — q8_1 cache key on the buffer, drop the dead type** (`ggml-cuda.cu` / `mmvq.cu`)
```
- ctx.mmvq_q8_1_src1[dev] == src1 &&        // node identity
- ctx.mmvq_q8_1_type[dev] == src0->type &&  // dead: quantize_row_q8_1_cuda GGML_UNUSEDs it
+ ctx.mmvq_q8_1_src1[dev] == src1->data &&
+ ctx.mmvq_q8_1_s01[dev] == s01 && ctx.mmvq_q8_1_s12[dev] == s12 && ... // the strides it was built with
```
Saves 40 launches/token, 0.06 ms. Gate: PPL (must be identical — the buffer contents are
bit-identical by construction), `test-backend-ops -o MUL_MAT`.

**P2 — 3-node hc_post gate pattern** (`ggml-cuda.cu:4675-4690`, `dsv4-hc.cu:192-195` and
`:283-303`, `qwen4exp.cpp:426-432`). The gated hc_post kernel and its `gate_scale_in/out`
plumbing already exist for the arch that emits `SCALE→SIGMOID→SCALE→HC_POST`; `qwen4exp` emits
`SIGMOID→SCALE→HC_POST`. Accept the 3-node form with `gate_in = 1.0f` and `post = dst->src[2]`
(`gated` currently keys off `gate_scale_in != nullptr` *and* takes `post` from its `src[0]`, so
that branch needs the small refactor). Saves 80 launches/token (2/layer), 0.12 ms. Gate: PPL
against the current chain on a fixed prompt — same arithmetic, one kernel, so it must match.

**P3 — `SILU_SCALED` unary** for `silu(1/hc · x)` in `build_hc_mix`
(`qwen4exp.cpp:373-380`). Follows the existing unary-op plumbing; 80 launches, 0.12 ms.
Cheaper alternative if a new op is unwanted: fold `1/hc` into `hc_pre`'s `scale` — **not
possible**, `silu` sits between them. Flag as: only do it if `silu`/`scale` really are two
kernels per mix in the §6.1 list.

**P4 — the GDN scalar chain into the op** (`qwen4exp.cpp:1129-1135`): pass `alpha`,
`ssm_dt`, `ssm_a` to `gated_delta_net` and compute `-exp(A)·softplus(alpha+dt)` in its
preamble. 120 launches, 0.18 ms, medium risk (fork-owned kernel, 2.3% of GPU time).

**P5 (investigation, no patch yet) — MoE aggregation.** Confirm §5.1; if the matcher misses,
find why (`ggml_build_forward_expand` ordering in `llama-graph.cpp:2632-2651` vs the matcher's
assumption that the `MUL` and the `VIEW`s are adjacent in `cgraph->nodes`) and fix that,
rather than writing a new kernel. 280 launches, the single largest item on this list.

Not proposed, on purpose: a fused single-launch MoE (§2 — does not fit 30 SMs), folding the
`quantize_q8_1` into the matvec's first block (would serialise the whole grid on Pascal), and
"more CUDA graphs" (§3 — already at the hardware floor).

---

## 8. What this does to the program budget

| profile's line | this analysis |
|---|---|
| "MoE expert loop ~24 launches/layer × 40" | 3/layer × 40, already fused — 0 launches to win |
| "launch reduction … up to 7.4 ms → 18.3 ms (55 t/s)" | realized ≈ **1.2-1.6 ms** from P1-P5; the rest is 2-3 µs/node of Pascal dependency latency, recoverable only by a 59 → ~20 node/layer rewrite |
| "327 quantize_q8_1, one per matvec input" | 8 per layer, cache already on; 40 recoverable |

Revised order of work for the combo stays as the profile has it: matvec geometry (6.3 ms),
bf16 hc/shared (2.5 ms), then launches (1.5 ms).

## Residual risks

- The whole §1.3 attribution of the 904-launch residual is a source-derived estimate (±10%);
  measurement #1 in §6 replaces it.
- P2/P3/P4 all trade a launch for a numerical touch on a path that currently matches the
  reference; the PPL gate is the arbiter, and it must be pinned (`-p 0 -n 64`, one prompt, one
  seed) because these are sub-0.5% effects on tok/s.
- If measurement #3 shows the graph does *not* replay (per-token re-capture), the ordering in
  §5 changes: fixing graph stability is worth more than every fusion here combined, and it is
  a different patch (`qwen4exp.cpp:786-796` shape padding) than anything proposed above.
