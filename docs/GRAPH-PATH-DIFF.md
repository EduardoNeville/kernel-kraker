# Graph path diff: CUDA graphs, stock vs fork, on a cc 6.1 card

Read from source only. No GPU, no binaries, no builds.

    B = ~/pkgs/src/llama.cpp-base   (stock ca89968a2)
    F = ~/pkgs/src/llama.cpp-p40    (fork 810c9b821)

Model under discussion: `qwen4exp` / Qwen4-35B-A3B-Q2_K, 40 MoE layers, top-8 of 256 experts, 30 GDN
layers, PLE table on host (`-ot per_layer_token_embd=CPU`), `-fa on`, single P40 (cc 6.1 = 610).

## Verdict, up front

1. Stock cannot use CUDA graphs on this card at all. Not a heuristic, an unconditional gate on
   compute capability (`B:ggml/src/ggml-cuda/ggml-cuda.cu:5118`).
2. The fork **can**, and on this model **nothing in the graph path bails** — the escape hatches all
   pass (§3). So the fork is the only one of the two that can be replaying a graph here.
3. But the fork only *enables* the bypass when `GGML_CUDA_GRAPHS_PRE_VOLTA` is exported. There is no
   compiled-in default of 3 (F:6520-6523 reads the env; unset ⇒ stock behaviour, graphs off). The
   "default 3" lives in launchers: `F:p100-handoff/release-sync/make-wrappers.sh:87` and
   `F:tools/depth-bench.py:117,138`. **`llama-bench` inherits whatever the shell exported and nothing
   else** — so whether the 2026-12-13 profile had graphs on is a question about the shell, not the code.
4. Consequence for the 5.5 ms: if that run had the env unset, the fork took the *stock* path
   (`graph->is_enabled()` false ⇒ even `check_compability` is skipped, F:6562), and the graph hit is
   zero by construction. If it had `=3`, the fork paid capture/replay. One env var separates the two,
   and it is a log grep, not a profile (§5).

## 1. The gate

### Stock

`B:ggml/src/ggml-cuda/ggml-cuda.cu:5114-5127`, in `ggml_cuda_graph_set_enabled`:

```c
5117    if (graph->instances.empty()) {
5118        if (ggml_cuda_info().devices[cuda_ctx->device].cc < GGML_CUDA_CC_VOLTA) {
5119            if (!graph->disable_due_to_gpu_arch && ggml_cuda_graph_debug_enabled()) {
5120                GGML_LOG_DEBUG("%s: disabling CUDA graphs due to GPU architecture\n", __func__);
5121            }
5122            graph->disable_due_to_gpu_arch = true;
```

`GGML_CUDA_CC_VOLTA = 700` (`B:ggml/src/ggml-cuda/common.cuh:52`), device is 610, so every graph is
disabled on first sight and `is_enabled()` (`common.cuh:1297-1300`) returns false forever after.
**No environment variable bypasses this in stock.** On a P40, stock is eager, always, per node.

### Fork

Same function, `F:ggml/src/ggml-cuda/ggml-cuda.cu:6513-6536`:

```c
6516    if (graph->instances.empty()) {
6520        static const bool pre_volta_graphs = [] {
6521            const char * s = getenv("GGML_CUDA_GRAPHS_PRE_VOLTA");
6522            return s && atoi(s) != 0;
6523        }();
6524        if (pre_volta_graphs) {
6525            // fall through: do not disable
6526        } else
6527        if (ggml_cuda_info().devices[cuda_ctx->device].cc < GGML_CUDA_CC_VOLTA) {
```

So: **any non-zero value skips the arch gate.** The value is then used in exactly one other place,
`F:3578-3639` `ggml_cuda_graph_check_compability`:

```c
3587    static const bool single_token_only = [] {
3588        const char * s = getenv("GGML_CUDA_GRAPHS_PRE_VOLTA");
3589        return s && atoi(s) == 3;
3590    }();
3591    if (single_token_only) {
3592        if (cgraph->n_nodes <= 1) { return false; }
3595        for (int i = 0; i < cgraph->n_nodes; i++) {
3600            if (node->op == GGML_OP_MUL_MAT && ggml_get_op_params_i32(node, 1) == GGML_HINT_SRC0_IS_HADAMARD) continue;
3603            if ((node->op == GGML_OP_MUL_MAT || node->op == GGML_OP_MUL_MAT_ID) && node->src[1] && node->src[1]->ne[1] > 1) return false;
3606            if (node->op == GGML_OP_FLASH_ATTN_EXT && node->src[0]->ne[1] > 1) return false;
```

- `0` / unset — graphs off on pre-Volta (stock behaviour).
- `1` and `2` — identical today: enable on pre-Volta, no extra filter. `=2` was a small-batch filter
  that was reverted (`F:OPTLOG.md:7515`, attempt 186); `=4` (5-token verify) was reverted
  (`F:OPTLOG.md:8540`, attempt 227). Neither value has code today, so **`1` and `2` differ only
  semantically, not mechanically.**
- `3` — enable on pre-Volta **and** refuse 1-node graphs and multi-token graphs. That is: MTP draft
  steps and plain decode in; verify and the tensor-parallel exchange ADDs out.

Only `=3` is special-cased. This is a one-parameter flag with three live meanings (`0`, `3`, `other`).

## 2. Per-token work

Per token, both builds run:

```
llama_context::process_ubatch                     F:src/llama-context.cpp:1692 / B:1677
  ggml_backend_sched_reset                        F:1729 / B:1706      (hash-table walk, fork is cheaper here)
  model.build_graph                               F:1734 / B:1711      (identical model code)
  ggml_backend_sched_alloc_graph                  F:1744 / B:1721
    -> ggml_backend_sched_split_graph             F:ggml/src/ggml-backend.cpp:1474
    -> new uid for every split                    F:ggml-backend.cpp:2009-2012 / B:identical
  res->set_inputs(&ubatch)                        F:1759 / B:1736      (host writes into pinned inputs)
  graph_compute -> sched_graph_compute_async      F:3025-3051 / B:2955-2980
    -> per split: input copies, then compute      F:ggml-backend.cpp:2160-2225 / B:2130-2200
```

### Input staging — identical design in both

There is no separate staging buffer for positions / `out_ids` / mask / PLE rows in either build.
Inputs are graph inputs allocated on the host (`F:src/llama-graph.cpp:371` for `out_ids`, `:39-48` for
the mask), and the scheduler copies each into a `tensor_copy` slot that the gallocr allocated once
(`ggml-backend.cpp:2090`, `tensor_copy(...)`), i.e. the same device addresses every token. The
**fork copies strictly less**: its compact causal mask is `I32 [n_tokens]` (`F:src/llama-graph.cpp:39-48`)
against stock's `F16 [n_kv_pad, n_tokens]` (`B:src/llama-graph.cpp:39-47`) — 4 bytes vs 2·n_kv_pad
bytes per token. Positions, `out_ids`, KV/indexer row indices and the PLE gather are byte-identical
between the two (`src/models/qwen4exp.cpp` and `src/llama-memory-hybrid-idx.*` are unchanged;
`src/llama-graph.cpp` differs only in the mask).

### Replay path (reached only in the fork, and only with `graph_captured`)

Per split, `ggml_backend_cuda_graph_compute` `F:6539-6611`:

| call | line | cost |
|---|---|---|
| `mmvq_q8_1_invalidate`, `mmvq_f16_invalidate`, conv/gdn/xchg reset | 6544-6548 | µs, fork-only |
| `ggml_cuda_graph_set_enabled` (env is static-cached; only `instances.empty()` re-checked) | 6559 / 6516 | ~0 |
| `ggml_cuda_graph_check_compability` — **walks every node, twice when `=3`** | 6563 / 3578-3639 | O(n_nodes), fork-only |
| `ggml_cuda_graph_update_required` | 6565 / 3645-3712 | see below |
| `cudaGraphLaunch` per chunk, ×`ceil(n_nodes/512)` | 6502-6504, chunk size 3741-3747 | ~2 µs per chunk |

No `cudaStreamSynchronize`, no `cudaMemcpyAsync`, no `cudaGraphExecUpdate` on a pure replay token.
`cudaGraphExecUpdate` (F:3716-3734) and `cudaGraphInstantiate` (F:3759) run **only inside
`ggml_cuda_graph_launch_chunk`**, i.e. only on a capture token (`cudaStreamBeginCapture` at F:6323 for
a mid-graph chunk cut, F:6602 for the first).

Whether a token is a replay token or a capture token is decided by `update_required` **and** by the
`uid` fast path at F:3658-3665:

```c
3658    if (cgraph->uid != 0 && cgraph->uid == graph->uid) { ... return false; }
```

`ggml_backend_sched_alloc_graph` calls `split_graph` for every ubatch, and `split_graph` stamps a
**fresh uid on every split** (`F:ggml-backend.cpp:2009-2012`). Therefore, on the single-GPU scheduler
path the uid fast path **never hits**: every token pays the full node-property scan, F:3669-3712,
which is a `memcpy` of a whole `ggml_tensor` plus 10 src ptr/ne/nb sets per node
(`sizeof(node_properties)` from `common.cuh:1325-1330`: `ggml_tensor` + 80 + 320 + 320 B
≈ 1 KB/node). At ~2400 nodes/token that is ~2.5 MB of copy+compare per token — order 0.2-0.5 ms,
not 5.5. The same uid renewal kills the fork's own fusion cache (F:6299-6309: `fce->uid == cgraph->uid`),
which is therefore only ever effective under the meta backend, not on one GPU.

### Eager path (stock always; fork whenever the gate, env or a bail-out says no)

`ggml_cuda_graph_evaluate_and_capture`, B:4884 / F:6179, node loop B:4924-5090 / F:6219-6470 (the
fork's loop body is ~2× longer: gdn state gather F:6377, glu-fold pre-check F:6423-6437,
gemm-fold partner lookahead F:6438-6446). Per node: `ggml_cuda_try_fuse` (16 `can_fuse` sites in
both files, F:6384 / B:5040) then `ggml_cuda_compute_forward` → one `cudaLaunchKernel`/cuBLAS call.
No capture, no exec update, no property scan.

## 3. Escape hatches: does the fork bail on `qwen4exp`'s graph?

Enumerated every condition in the fork that can stop capture, evaluated for one decode token on this
model. **None of them fires.**

| condition | file:line | this model | why |
|---|---|---|---|
| arch gate bypassed? | F:6520-6526 | passes | requires the env var to be exported |
| `n_nodes <= 1` | F:3592 | passes | every layer split has tens of nodes |
| `MUL_MAT` src1 ne[1] > 1 | F:3603 | passes | `src1` is `[n_embd, n_tokens]`, ne[1]=1 |
| `MUL_MAT_ID` src1 ne[1] > 1 | F:3603 | **passes, and not by luck** | `llama-graph.cpp:2439` reshapes to `[n_embd, 1, n_tokens]`; ne[1]=1. `ggml_mul_mat_id` asserts `ids->ne[1] == b->ne[2]` (`ggml/src/ggml.c:3469-3473`), so the token count lives in ne[2] for mmid, never ne[1] |
| `FLASH_ATTN_EXT` src0 ne[1] > 1 | F:3606 | passes | FA's q is `[n_embd_k, n_batch, n_head, ne3]` (`ggml/include/ggml.h:2499`), so ne[1] **is** n_batch = 1. Here the dim is right |
| `MUL_MAT_ID` needs a stream sync | F:3621-3631 → F:2683-2712 | passes | `dst->ne[2]` = n_tokens = 1 ≤ `MMVQ_MAX_BATCH_SIZE` 8; Q2_K on sm_61 ⇒ `get_mmvq_mmid_max_batch` = 4 (`F:mmvq.cu:389-414`), 1 ≤ 4 ⇒ vec-q, no sync. Belt and braces: `should_use_mmq(Q2_K, 610, ne11=1, 256)` is true (`F:mmq.cu:436-455`: no fp16 MMA on Pascal ⇒ MMQ), `should_use_mmf` false for any quantized type (`F:mmf.cu:139-141`) |
| allocation inside capture | — | none on this graph | the only `cudaMalloc` in the mmvq path is the q8_1 scratch (`F:mmvq.cu:2237-2248`), which is allocated during warmup and only re-allocated on growth, and a growth bumps `mmvq_q8_1_epoch` (F:3653-3656) which forces a re-capture instead of a stale replay |
| host sync inside a captured op | — | none on this graph | grepped every op this graph emits: `LIGHTNING_INDEXER` (`F:lightning-indexer.cu`), `TOP_K_MASK` (`F:top-k-mask.cu`), `DSV4_HC_PRE/POST/COMB`, `SSM_CONV`, `GATED_DELTA_NET` have no `cudaStreamSynchronize` and no D2H. The syncs in `fattn-gemm.cu:1526,1654,1702` are behind `GGML_CUDA_FA_DUMP` / `GGML_CUDA_FA_SPARSITY` / `GGML_CUDA_FA_ORACLE`, all default-off |
| properties change every token | F:3669-3712, via `B:src/llama-kv-cache.cpp:1312-1326` | stable | `get_n_kv()` pads n_kv to a multiple of 256 *exactly so the graph stays reusable*, and the fork's compact mask deliberately keeps n_kv out of the node properties (`F:src/llama-graph.cpp:41-46`, "the full mask's ne[0] is what makes graph reuse notice a changed n_kv"). Note this is per 256 tokens, not per token: one capture per 256 tokens |

So the log line `disabling CUDA graphs due to unsupported node type` (F:3628) **cannot** be the fork's
problem here: the mmid sync test passes, and with `=3` the single-token loop returns before the mmid
loop is even reached, so that message would be absent anyway. It is not a usable signal.

**The fork is, on this model, expected to capture and replay.** The hypothesis "the fork rebuilds the
graph every token" is not supported by the code.

## 4. The counter-hypothesis, and why the profile cannot settle it

Two facts have to be kept apart:

- **Kernel count is not host launch count.** CUDA graphs replay the same kernels: a replayed 2372-kernel
  graph still shows 2372 kernel executions in nsys. `151,832 vs 154,497 launches/64 tokens` measures
  *kernels*, so it says nothing about capture. (The 1.7% difference is the fork's fusions — MoE
  weighted reduction, SSM_CONV+SiLU, q8_1 reuse — not the graph.)
- The idle number is the one that discriminates: 10.6 ms idle / 2372 kernels = 4.5 µs of gap per
  kernel in the fork, 2.1 µs in stock. A graph replay cannot produce 4.5 µs inter-kernel gaps inside
  the graph; a stream sync every ~N nodes can, because `cudaStreamSynchronize` drains the stream and
  then the next enqueue has to refill it.

So the three outcomes and what the code predicts for each:

| outcome | what would have to be true | per-token host cost |
|---|---|---|
| graphs working and cheap | env exported, no bail, props stable | `check_compability` walk + ~1 KB/node prop scan + 1 `cudaGraphLaunch` per split. ≈1 ms. Launch cost ≈0 |
| graphs working and expensive | env exported, but `warmup reset` / `CUDA graph update: ... changed:` on every token | eager every token **plus** capture + `cudaGraphExecUpdate` + instantiate on alternate tokens (F:3750-3763). Multi-ms is plausible here |
| graphs not captured at all | env not exported (likely for `llama-bench`), or `GGML_CUDA_DISABLE_GRAPHS` set (`common.cuh:1334`) | eager, and then the fork ≈ stock on the CUDA side: `is_enabled()` false means `check_compability` is skipped entirely (F:6562) |

The code rules the MoE bail-out out (§3), so the fork's 5.5 ms is *either* outcome 2 *or* it is not the
graph path at all. Where else the fork is measurably different per token, from the diff:

- `GGML_SCHED_ASYNC_INPUTS` (default on), `F:ggml-backend.cpp:2087-2114,2183-2185`: host inputs are
  copied with `set_tensor_async` and then **one full `ggml_backend_synchronize(split_backend)` per
  split** after the input loop. Stock syncs before *each* host input and copies synchronously
  (`B:2089-2097`). With `-ot per_layer_token_embd=CPU` there is a host input on every layer's CUDA
  split, so the fork does one stream drain per split, stock does more. On paper the fork wins this;
  if it loses, the reason is *placement* (the fork's drain sits after the copies, so it also waits on
  the copies it could have overlapped), which is worth an A/B, not a rewrite.
- eager per-node body: gdn gather (F:6377), glu-fold pre-check (F:6423-6437), gemm-fold partner
  lookahead (F:6438-6446), `ggml_cuda_active_cols`; all fork-only, all O(1) each, but ×2372 nodes.
- `llama_context` per-ubatch extras: `set_active_tokens` only for 2 ≤ n_tokens ≤ 8 (F:1766-1779),
  `LLAMA_UBATCH_PROFILE` off by default (F:1686-1690).

This document cannot rank those. That needs the measurement below, done once.

## 5. The single experiment

One binary (fork), one command, one env var, one grep. Cold card, interleaved, same session:

```bash
CMD='~/pkgs/src/llama.cpp-p40/build/bin/llama-bench -m Qwen4-35B-A3B-Q2_K-00001-of-00003.gguf \
     -ngl 999 -fa on -ot per_layer_token_embd=CPU -p 0 -n 64 -r 1'

env GGML_CUDA_GRAPH_DEBUG=1 GGML_CUDA_GRAPHS_PRE_VOLTA=0 $CMD 2>&1 | tee /tmp/g0.log
env GGML_CUDA_GRAPH_DEBUG=1 GGML_CUDA_GRAPHS_PRE_VOLTA=3 $CMD 2>&1 | tee /tmp/g3.log

grep -c "CUDA graph warmup complete"    /tmp/g0.log /tmp/g3.log
grep -c "CUDA Graph id reused"          /tmp/g0.log /tmp/g3.log
grep -c "graph warmup reset"            /tmp/g3.log
grep -c "CUDA graph update:"            /tmp/g3.log   # per-token property change, with the field that changed
grep -c "unsupported node type"         /tmp/g3.log   # expected: 0 with =3 even on a bail-out
```

Decision table:

| `g0` | `g3` | reading |
|---|---|---|
| 0 hits | many `warmup complete` + `id reused`, t/s equal or better | **graphs working and cheap.** The 5.5 ms is not the graph path — spend it on the scheduler input-copy A/B (`GGML_SCHED_ASYNC_INPUTS=0`) and the eager per-node body |
| 0 hits | `warmup complete` then `warmup reset` / `CUDA graph update: ... changed:` repeatedly | **graphs working and expensive** — outcome 2. The line names the changing field; fix that property (or accept the capture cost) |
| 0 hits | 0 hits in `g3` | **not captured at all.** Then the profile of 2026-12-13 also ran without graphs, and the graph hypothesis is dead for the 12% |

Two notes so the numbers are not misread:

- `grep -c "CUDA Graph id reused"` counts *per split per graph compute*, not per token. A non-zero
  count is the only thing that proves replay.
- `GGML_CUDA_GRAPHS_PRE_VOLTA=1` is the second half of the same experiment: if `=3` shows nothing and
  `=1` shows replay, the single-token filter (F:3591-3609) is what excluded the graph — the only bail
  left that the code review could not clear on paper for a multi-token/verify graph.

## 6. Where the two builds are identical (say it explicitly)

- `src/models/qwen4exp.cpp`, `src/llama-memory-hybrid-idx.{h,cpp}`, `src/llama-kv-cache.*` (except the
  compact-mask helper) — the graph being captured is the same graph.
- `ggml_mul_mat_id_needs_sync` (`B:2320-2347` / `F:2683-2712`), `ggml_cuda_graph_get_key`,
  `node_properties`, `cudaGraphExecUpdate` wrapper, chunk size, the warmup state machine
  (`B:5145-5175` / `F:6562-6592`): line for line the same modulo the epoch check and debug print.
- The eager node loop's fusion calls (16 `can_fuse` sites each).
- Per-token input copies: same slots, same addresses, same counts; the fork's mask upload is smaller.

The whole behavioural difference on this axis is the 20 lines in §1 plus two walks per split per token.

## 7. What this cannot settle

- Whether the 2026-12-13 profile exported `GGML_CUDA_GRAPHS_PRE_VOLTA`. Nothing in the repo's
  `llama-bench` path sets it; only the two server launchers do.
- The absolute cost of the per-split `cudaStreamSynchronize` in the fork's scheduler path (needs
  `nsys`/`LLAMA_UBATCH_PROFILE`, both measurements, not source).
- Split count per token for this pack under `-ot`: not derivable from source without the tensor map.
