# Proposal 04 — does the MoE weighted-reduction fusion apply to qwen4exp?

Date 2026-12-12. Input: proposal 03 §1.3 ("7 adds per layer = 280 launches/token"), the fork at
`810c9b821`. **Source reading only — no build, no GPU run** (a full op-suite gate owns the card).
Line numbers as of `810c9b821`.

## Verdict

**Yes — it already applies. No code change is needed, and there is nothing to A/B.** The
`moe_weighted_reduction` matcher (`ggml-cuda.cu:4453-4531`) was verified precondition-by-precondition
against the exact node sequence `qwen4exp` emits, and the sequence is identical to the one the
op-suite already covers (`test_moe_reduce`, `test-backend-ops.cpp:8169-8240`, cases at `:13507-13512`).
The 7 aggregation adds of 03 §1.3 are **7 graph nodes, 1 kernel launch** — 240 launches/token that
the budget in 03 §5 must not claim. Consequence: 03's per-layer inventory is now ~6 launches short of
the measured 59.3/layer, and that gap is the thing to find, not the adds.

## 1. The matcher's preconditions

`ggml_cuda_match_moe_weighted_reduction`, `ggml/src/ggml-cuda/ggml-cuda.cu:4453-4531`:

| # | precondition | line |
|---|---|---|
| 1 | first node `GGML_OP_MUL`, **F32**, contiguous | `:4456-4458` |
| 2 | that MUL is `experts * weights` (either operand order): `experts` F32 contiguous and same shape as the MUL; `weights` F32 contiguous with `ne[0]==1`, `ne[1]==mul->ne[1]`, `ne[2..3]` equal | `:4461-4483` |
| 3 | optional second form `(experts * expert_scale) * weights` (2 MULs) | `:4492-4506` |
| 4 | `n_expert_used = weighted->ne[1]`, must be **2..15** (`MOE_WEIGHTED_REDUCTION_MAX_EXPERTS`, `:4443`) | `:4515-4520` |
| 5 | span is exactly `2*k + mul_count - 1` nodes: `k` × `GGML_OP_VIEW` then `k-1` × `GGML_OP_ADD`, in graph order | `:4521-4570` |
| 6 | each VIEW: `src0 == weighted`, F32, `ne = [n_embd, n_tokens, 1, 1]`, `nb[0]==weighted->nb[0]`, `nb[1]==weighted->nb[2]`, `view_offs == expert*weighted->nb[1]` | `:4535-4546` |
| 7 | each ADD: `src0` = previous ADD (or VIEW 0), `src1` = VIEW `n_adds+1`, F32 — a strict left-to-right chain | `:4548-4560` |
| 8 | last ADD contiguous, shape `[n_embd, n_tokens, 1, 1]` | `:4567-4571` |
| 9 | `ggml_can_fuse_subgraph` over the span (single output, all uses inside, COMPUTE flags) | `:4573`, `ggml.c:7921-7978` |
| 10 | memory ranges: no src of the span may alias the dst unless it is itself in the span | `:5034-5036` → `:4344-4405` |

Gates that **do not** exist: no arch check, no `n_tokens == 1` requirement, no per-pattern env var.
Upstream added `GGML_CUDA_MOE_WEIGHTED_REDUCTION=0` as a kill switch (commit `3466812d1` message);
**it is not in this tree** — `grep -r MOE_WEIGHTED_REDUCTION` finds only the constexpr at `:4443`.
The only global switch is `GGML_CUDA_DISABLE_FUSION` (`:190-193`, checked at `:4987`).

Second consumer of the same matcher: `ggml_backend_cuda_graph_optimize`, `:6721-6731`, which pins
`experts`, `weights` and optional `expert_scale` live until `dst` via `add_alloc_dep`. That call is
**inside `if (!disable_fusion)` and outside the `GGML_CUDA_GRAPH_OPT` / `use_cuda_graph` guards**
(those start at `:6790-6812`, after the loop closes at `:6789`), so it runs by default — this is what
makes precondition 10 hold instead of depending on buffer placement.

## 2. What qwen4exp actually emits after `mul_mat_id`

`build_layer_ffn` (`src/models/qwen4exp.cpp:1224`) is a plain `build_moe_ffn` call with
`weight_before_ffn == false` (`llama-graph.cpp:2294`, LLAMA4 only):

| # | node | file:line |
|---|---|---|
| 1 | `MUL_MAT_ID` down → `experts` `[n_embd, 8, n_tokens, 1]` F32 | `llama-graph.cpp:2598` |
| 2 | `MUL` experts × router weights `[1, 8, n_tokens]` | `llama-graph.cpp:2624` |
| 3-10 | **8** × `VIEW_2D` (`n_embd × n_tokens`, stride `nb[2]`, offset `i*nb[1]`) | `llama-graph.cpp:2639-2643` (2638 = `n_expert_used(il)` = 8) |
| 11-17 | **7** × `ADD` left-to-right: `moe_out = add(moe_out, view[i])` | `llama-graph.cpp:2646-2651` |
| 18 | shared-expert path: `ffn_up/gate/down_shexp`, sigmoid gate, `MUL` | `qwen4exp.cpp:1246-1264` |
| 19 | `ADD` moe_out + shared → `ffn_out` | `qwen4exp.cpp:1265` |

**03 §1.3's "7 adds" is correct as a node count** (`:2648-2651`, 8 views → 7 adds). It is wrong only
if read as launches.

## 3. Does it match? Every precondition, yes

| precondition | emitted by qwen4exp |
|---|---|
| 1 F32 contig MUL first | `:2624`, dst F32 `[2048,8,1,1]`, dense |
| 2 `weights` `[1,8,1]`, F32, contiguous | `llama-graph.cpp:2397` (`get_rows`) → `reshape_3d(…,1,n_expert_used,n_tokens)` `:2404`/`:2426`; `ne[0]==1` holds by construction. A non-1.0 `expert_weights_scale` only inserts a `SCALE` before the MUL (`:2418-2421`) and does not affect the match |
| 3 single MUL form | no `expert_scale`/`post_exp_norm` for this arch (`qwen4exp.cpp:1228-1240` passes neither) |
| 4 k = 8 ∈ 2..15 | 256 experts, top-8 (03 §1.1) |
| 5 16 nodes, 8 VIEW then 7 ADD | `:2640`, `:2649`, gap-free (each expanded immediately, `:2628`, `:2643`, `:2651`) |
| 6 view geometry | `ggml_view_2d(experts, n_embd, n_tokens, experts->nb[2], i*experts->nb[1])` — exactly the test's `weighted->nb[2]` / `expert*weighted->nb[1]` |
| 7 left-to-right chain | `:2646-2651` |
| 8 last ADD contiguous `[2048,1,1,1]` | in-place on ADD 0 (`ggml-alloc.c:22` lists ADD; reuse needs `view_src->n_views == 1` at `:661`, and `experts` has 8 views → ADD 0 gets a fresh block, ADD 1-6 reuse it), contiguous |
| 9 `ggml_can_fuse_subgraph` | one output (`ffn_out`'s src, not an output flag); every VIEW/ADD use is inside the span; `experts` is `view_src` of the 8 views and is node 0 of the span (`ggml.c:7966-7977`); all nodes carry COMPUTE (`ggml.c:7399`) |
| 10 memory ranges | guaranteed by `:6722-6728` (alloc deps), and the `weights` alias would otherwise be the only way to fail this |

So the ADD chain is already one `moe_weighted_reduction_f32` launch per layer. **6 launches/layer are
already saved** (7 → 1); the 8 VIEWs were never launches (`ggml_cuda_is_view_or_noop`, `:6359`).

Why 03 could not settle it from the profile, and what to do about it: the kernel is 40 launches/token
and ~64 KB of traffic each, so it can never appear in a top-14 that ends at 1.5% — its absence proves
nothing. The row that *would* have proved it is `add_f32` at ~320 instances/token (8.4% of all
launches, ~0.5 ms/token); 03 does not report an `add_f32` row, which is consistent with 40 adds/token
(the shared-expert combine at `qwen4exp.cpp:1265` and nothing else).

The cost of being wrong here: none in code — the fusion is either already in the baseline (then there
is nothing to win) or it is not, and the only two vetoes (preconditions 6/7 structure and 10 ranges)
both demonstrably hold. There is no "one-line change" to write; the two candidate "fixes" that would
exist if a real graph broke the match are relaxing `is_weights`' `ne[0]==1` (`:4462-4466`) or adding the
alloc dep (`:6722-6728`) — both are already the case. Raising `MOE_WEIGHTED_REDUCTION_MAX_EXPERTS`
(`:4443`) is irrelevant at k=8.

## 4. Gate plan

**No gate.** A launch-count change that is already in the binary cannot be A/B'd against itself:
`bench/run.sh --arm-name moe-add --interleave baseline` would compare two identical binaries, and the
only way to make the arms differ is `GGML_CUDA_DISABLE_FUSION=1` — which disables 20 patterns, not one.

The confirmation is free and belongs in the next profile, next to the launch count 03 already takes:

1. In the nsys export, expect `moe_weighted_reduction_f32` at **1,600 instances** for a 64-token run
   (40/token, one per layer), and `add_f32` at **~40/token, not 320**. One `nsys stats --report
   cuda_gpu_kern_sum` line decides it. No new run needed — re-export the existing trace.
2. Numerics, if anyone ever touches the path: the fused kernel sums in the same expert order as the
   ADD chain (`moe-weighted-reduction.cu:15-22`) but contracts the multiply into the FMA, so it is
   **not bit-identical** (commit message, `3466812d1`); it is already in the current baseline, so no
   new risk and no token-hash noise to re-baseline.
3. If it is ever *disabled* (revert experiment), what catches it: `bench/gate.sh` op-suite first —
   `MOE_REDUCE` cases `test-backend-ops.cpp:13507-13512` (k=2..15, unaligned, with expert_scale, and a
   k=16 case that must stay on the per-op path), `ops_min 16000` in `bench/expected.json`. ppl/KLD
   would not: `ppl`, `band`, `kld_max` are all `null` there, i.e. **UNBASELINED**, so `gate.sh` prints
   UNBASELINED and passes. Do not rely on ppl for this.

## 5. What is left of the launch work

Since the 240 is already collected, 03 §5's MoE item drops out and the remaining reachable reductions
are the ones 03 already ranked: **40 `quantize_q8_1`** from the cache key (`03` §3) and nothing else
in the MoE. Do **not** touch the shared-expert add (`qwen4exp.cpp:1265`): its operand is a separate
subgraph and folding it would force `ffn_shexp_gated` into the reduction kernel's epilogue, i.e. the
`down × weight + shared` variant, for ~40 launches (`03` §2's "one launch per layer" is already
rejected on occupancy grounds).

**Unresolved and worth one grep:** with 7 adds → 1, 03's published inventory (`58-65` / `63-72` per
layer) no longer reaches the measured 59.3. Either ~6 launches/layer sit in the 11.2% of GPU time
outside the top-14, or one of the other fusions in 03 §1.3 is also already firing and the inventory is
short by 6 in a second place. The next nsys export answers both at once; do not re-plan launches
before it does.
