# Host-side suspects: why the P40 fork is 12 % slower than stock while its kernels are 6 % faster

Scope: source reading only, no GPU, no build. Fork = `~/pkgs/src/llama.cpp-p40` @ `HEAD`
(102 commits since `base-ca89968a2`). Stock = `~/pkgs/src/llama.cpp-base` @ `ca89968a2`.
Every claim below is pinned to file:line. "Fork differs" is not the same as "fork is slower";
the second is called out explicitly as **finding**.

The numbers being explained:

| | fork | stock |
|---|---|---|
| kernel time / 64 tok | 1621 ms | 1694 ms |
| launches / token | 2372 | 2414 |
| GPU busy | 70.5 % | 83.8 % |
| idle / token | 10.6 ms | 5.1 ms |
| host budget per launch | **4.5 µs** | **2.1 µs** |

So the fork spends **+2.4 µs per enqueued node**. That is the whole question: which fork-only
per-node / per-token host work costs ~2.4 µs? A 5.5 ms/token deficit equals, for example,
`2372 nodes × 2.3 µs`. Anything that costs microseconds per node wins; anything that costs
microseconds per *graph* only wins if it is milliseconds.

## 0. What I could not determine from source (read this before trusting the ranking)

1. **Whether the CUDA graphs actually replay per token in the measured run.** The fork gates
   pre-Volta graphs behind an env var, and the replay decision depends on runtime tensor
   addresses. Source cannot answer it; `GGML_CUDA_GRAPH_DEBUG=1` can (see §5).
2. **Whether the sampler chain in the measured run has a top-k at its head.** The block-verify
   loop in `common/sampling.cpp` is O(|P| · |dists|) per position and only cheap if `cur_p` is
   prefiltered (see §4).
3. **The sampling parameters and whether `-sm tensor` is used.** The host-staged P2P allreduce
   (`ggml-cuda/allreduce.cu`, `fbfe61863`) does D2H+H2D per exchange per layer; it is a different
   order of magnitude of host cost, but only on a multi-GPU run without P2P. The 2372-launch
   trace with 45 memcpys looks single-device, so I treat it as inactive.
4. Absolute per-call costs (`cudaEventRecord`, `cudaGraphInstantiate`) are driver/hardware
   dependent; the ranges below are my estimates, not measurements.

## 1. The host-side commits in the diff (filtered to CPU-per-token code)

Full history: `git -C ~/pkgs/src/llama.cpp-p40 log --oneline base-ca89968a2..HEAD` (102 commits).
This is the subset that runs on the CPU once per token / per node / per launch. "Gate" says
whether it is arch-gated to sm_60.

| commit | what it changes | host op added per token | gate |
|---|---|---|---|
| `5d27ef852` | `GGML_CUDA_GRAPHS_PRE_VOLTA=3`: graphs for single-token graphs on Pascal | **yes** — full node-property scan of every split graph (§2) | env-gated, no sm_60/61 gate |
| `b6b9a770c` | fuse-check cache, `thread_local` device cache, Hadamard exception in the graph gate | cache lookup per node (misses when uid changes, §2.3); device cache is a *win* | none |
| `3ba045898` | async host-input uploads, one sync per split; meta `set_tensor_async` fallback | **one `cudaEventRecord` per host input copy** (§3) + one sync per split (a *win* vs 9) | none |
| `c3e0cc0c7` | `ggml_backend_sched_reset` walks the used bitmap instead of memset | *removes* 100 µs/graph (win, `c3e0cc0c7` message: 94 ms / 800 graphs) | none |
| `9f7b27a8f` | compact I32 KQ mask + SSE2 one-pass full-mask fill | mask fill is *faster* (§4.4); compact path is **inactive at decode** | none |
| `4593db3cf`, `72a97be54`, `a8e890c9c` | GDN reads its recurrent state in place instead of after a GET_ROWS copy | forward scan per GET_ROWS node (§4.3); **no** new sync/get/set | Pascal only |
| `4cb43bf86` | batch the 5 conv-state rollback copies into one launch | bounded forward scan per CPY node (§4.3) | Pascal only |
| `866530392` + `src/llama-model.cpp` | `LLAMA_MTP_DRAFT_VOCAB` (default 81920) — draft head over a truncated vocab | **fork-only blocking sched sync + D2H of the logits every verify cycle** (§4.2) | none |
| `526106acd`, `188086d8e` | pin the nextn buffer at setup, reserve 64 output rows | removes a per-cycle re-pin (win) | none |
| `6d74e59a4` | `LLAMA_UBATCH_PROFILE` instrumentation in `process_ubatch` | off by default | none |
| `2700dfda8`, `715e36256`, `edffc3fa2`, `b59bdc8d0`, `a9c9e7ad1` | MTP stop-rule tables, sampled-draft block verification | per-cycle host work in the sampler (§4.5) | none |
| `8650f0fda` | repetition penalty visits only the window | win: removes O(n_vocab) per token | none |
| `qwen35/qwen35moe/qwen3next` graph reorder | 5 extra `ggml_build_forward_expand` per GDN layer | graph-build cost on the rebuild path (§4.6) | none |
| `527f8c250`, `GGML_BACKEND_META_MAX_DEVICES 4` | meta backend | only with `-sm tensor` | none |

Not host: the remaining ~70 commits are kernel/routing changes inside `*.cu` (mmvq, mmvq-f16,
fattn-gemm, gemm-fold, p60-moe-gemm, gdn-chunked, cpy-batch, concat, norm).

## 2. Candidate 1 — CUDA graphs on Pascal (fork-only code path)

### 2.1 Stock's gate (quoted)

`ggml/src/ggml-cuda/ggml-cuda.cu:5114-5126` (base):

```cpp
static bool ggml_cuda_graph_set_enabled(ggml_backend_cuda_context * cuda_ctx, const void * graph_key) {
    ggml_cuda_graph * graph = cuda_ctx->cuda_graph(graph_key);
    if (graph->instances.empty()) {
        if (ggml_cuda_info().devices[cuda_ctx->device].cc < GGML_CUDA_CC_VOLTA) {
            ...
            graph->disable_due_to_gpu_arch = true;
        }
    }
    return graph->is_enabled();
}
```

On a P40 (cc 6.1) stock therefore returns `false` and `ggml_backend_cuda_graph_compute`
(base:5133-5180) never even calls `ggml_cuda_graph_check_compability` or
`ggml_cuda_graph_update_required`. The whole block is skipped.

### 2.2 The fork's override

`ggml/src/ggml-cuda/ggml-cuda.cu:6516-6542` (fork) re-implements the same function with:

```cpp
static const bool pre_volta_graphs = [] { const char * s = getenv("GGML_CUDA_GRAPHS_PRE_VOLTA");
                                          return s && atoi(s) != 0; }();
if (pre_volta_graphs) { /* fall through: do not disable */ } else
if (cc < GGML_CUDA_CC_VOLTA) { graph->disable_due_to_gpu_arch = true; }
```

and `ggml-cuda.cu:3582-3603` narrows `=3` to single-token graphs. **Note it is env-gated, not a
compiled-in default**: with the variable unset the fork behaves exactly like stock here.
`HANDOFF.md:38` says `=3` is "now the default", i.e. the wrapper scripts set it
(`p100-docs/QUICKSTART.md`, `p100-handoff/release-sync/make-wrappers.sh`).

### 2.3 What is paid per token, with arithmetic

Node count per token ≈ number of launches ≈ **2372**. `node_properties`
(`ggml-cuda/common.cuh:1325-1331`) is

```
ggml_tensor node            ~336 B
void *  node_src_data_ptrs[10]        80 B
int64_t node_src_ne[10][4]           320 B
size_t  node_src_nb[10][4]           320 B
                            ~1056 B  (~1 KiB)
```

`ggml_cuda_graph_update_required` (fork `:3645-3725`) takes a fast path only when
`cgraph->uid == graph->uid` (`:3656-3664`). **That path is dead whenever the graph is rebuilt**:
`ggml_backend_sched_split_graph` renews every split's uid (base and fork:
`ggml-backend.cpp:2011`), and `llama_context::process_ubatch` calls
`ggml_backend_sched_reset` on every rebuild (`src/llama-context.cpp:1729`), which forces
`ggml_backend_sched_alloc_graph` → split → new uid. At decode the graph is rebuilt whenever
`can_reuse` fails; the fork's own comment at `src/llama-graph.cpp:44-45` says a changed `n_kv` is
exactly what invalidates reuse ("the full mask's ne[0] is what makes graph reuse notice a changed
n_kv"), and `n_kv` grows every token.

So per token, per split graph, the fork runs (stock does not):

```
for (i = 0; i < n_nodes; i++)
    memcpy(&prop.node, nodes[i], sizeof(ggml_tensor));   // :3677
    for (j < GGML_MAX_SRC) copy src data/ne/nb
    memcmp(&graph->node_props[i], &prop, sizeof(prop))   // :3691+
```

```
2372 nodes × (1 KiB memcpy + 1 KiB memcmp)
    = 4.6 MB moved + 4.6 MB compared per token
  tiny (~1 KiB) memcpy/memcmp pairs: ~0.15-0.6 µs each
    => 0.35 - 1.4 ms / token          (6 - 25 % of the 5.5 ms deficit)
```

plus `ggml_cuda_graph_check_compability` (`:3578-3640`), which walks the same nodes and, for every
`MUL_MAT_ID`, calls `ggml_cuda_mul_mat_id_needs_sync` → `ggml_cuda_should_use_*` (tens of µs).

### 2.4 The dangerous sub-case: does it replay?

`ggml_backend_cuda_graph_compute` (fork `:6553-6605`):

* properties changed → `graph->warmup_complete = false` (`:6582`) → **eager launch of all 2372
  kernels**, no replay, but the scan above was still paid;
* properties stable on two consecutive calls → `use_cuda_graph = true`,
  `cuda_graph_update_required = true` (`:6591-6594`) → `cudaStreamBeginCapture` (`:6602`) and, at
  the end of the capture, `cudaGraphInstantiate` (`:3734`, `:3759`).

A capture of a ~2400-node graph plus `cudaGraphInstantiate` is milliseconds, not microseconds. If
the property set alternates between "changed" and "stable" — for example because one node's source
pointer or `op_params` differs on odd tokens — the fork would re-capture every second token and
that alone would be several ms/token. **This is the single highest-variance hypothesis and the
one experiment in §5 settles it in one run.**

Corroboration from the fork's own log: `common/speculative.cpp` (comment near `p_cum_min`) states
"every change of draft length rebuilds the target graph (~26 ms)". A graph *rebuild* is ~26 ms in
this code base, which is why `LLAMA_SPEC_PAD` exists. If the measured trace had a rebuild per
token, the deficit would be tens of ms — so a rebuild is per *cycle*, not per token, and the
property scan still runs once per rebuild.

### 2.5 Fork vs stock kernel counts

Stock cannot replay (arch gate) and the fork reports 42 *fewer* launches/token. 42 is far less
than the ~500-600 kernels a replayed single-token graph would swallow, which suggests the draft
steps were **not** replaying in the traced run and the graph machinery was pure overhead there.
That is inference from a launch count, not proof — see §5.

## 3. Candidate 2 — one `cudaEventRecord` per host-input upload

`3ba045898` turned host→device input copies into `set_tensor_async`
(`ggml-backend.cpp:2104-2113`) and made the CUDA backend record a stream event on every one of
them:

* `ggml/src/ggml-cuda/ggml-cuda.cu:3300-3308` — `ggml_backend_cuda_set_tensor_async` ends with
  `cuda_ctx->record_work();`
* `ggml_backend_cuda_set_tensor_2d_async` — same, `:3329`
* `ggml-cuda/common.cuh:1512-1519` — `record_work()` = `cudaEventRecord(work_event, stream())`
* `ggml-cuda.cu:6609` — `record_work()` after **every** graph compute

Both traces show **45 `cudaMemcpyAsync` per token** (the `-ot per_layer_token_embd=CPU` gather, one
copy per layer + a few). In the fork each of those is now preceded by an event record:

```
45-50 cudaEventRecord/token × ~1-3 µs = 0.05 - 0.15 ms/token   (~1-3 % of the deficit)
```

Stock pays zero (its copy path is `ggml_backend_cuda_buffer_set_tensor`: memcpyAsync + stream
sync). The fork trades 45 stream syncs for 45 event records + 1 sync per split
(`ggml-backend.cpp:2183-2185`), which is a net win on paper — the event record is the residual
cost. **Finding: fork-only, small, and on exactly the PLE path in question.**

Stock's per-copy sync is the reason this change was made (`3ba045898` message: draft-step enqueue
0.91 → 0.77 ms); it is not a regression, only a leftover.

## 4. The four specific questions

### 4.1 CUDA graph capture on pre-Volta

* Stock's gate: quoted in §2.1 (`base:5114-5126`, `cc < GGML_CUDA_CC_VOLTA` ⇒ disabled).
* Fork: env-gated override at `fork:6516-6542`, narrowed to single-token graphs at
  `fork:3582-3603`.
* Per-token rebuild vs patch: the fork does **not** patch node parameters per replay. It
  re-captures when properties change (`:6591-6602`) and otherwise replays the cached
  `cudaGraphExec_t` (`cudaGraphLaunch`, `:6500-6505`). `cudaGraphExecUpdate` is only used inside
  the capture path (`ggml_cuda_graph_update_executable`, `:3711-3740`) — i.e. one update per
  capture, not per token.
* Whether a *capture* happens per token depends on property stability; see §2.4 and §5.

### 4.2 The PLE path (`-ot per_layer_token_embd=CPU`), 45 memcpy/token

* No copy in the fork becomes synchronous: the only `ggml_backend_tensor_set` the diff adds is the
  meta-backend fallback (`ggml-backend-meta.cpp:1995-2004`, `set_tensor_async` now falling back to
  the blocking `ggml_backend_tensor_set`), which is not on a single-device run.
* **Finding:** each of the 45 copies now also records a CUDA event (§3).
* **Finding (independent of PLE):** `LLAMA_MTP_DRAFT_VOCAB` is **on by default** —
  `src/llama-model.cpp:2176-2179` (`getenv("LLAMA_MTP_DRAFT_VOCAB")`, default `81920`) — and that
  changes the logits extraction path in `src/llama-context.cpp:2311-2328`:

```cpp
} else {                                     // t_logits->ne[0] != n_vocab
    ...
    } else {                                 // n_outputs > 1  (the verify batch)
        std::vector<float> tmp(nd*n_outputs);
        ggml_backend_sched_synchronize(sched.get());
        ggml_backend_tensor_get(t_logits, tmp.data(), 0, ...);   // blocking D2H
        for (r...) { std::copy(...); std::fill(logits_out + r*n_vocab + nd, ..., -INFINITY); }
```

  Per verify cycle (once per token): a heap allocation of 1.3-1.6 MB, a **full scheduler
  synchronize**, a blocking 1.3-1.6 MB D2H, and `n_outputs × (n_vocab - nd) ≈ 4 × 70 k = 280 k`
  float writes. Estimated 0.3-0.8 ms/cycle. Stock has no such branch (`base:2285-2292` does a
  single `ggml_backend_tensor_get_async`).
* Where the PLE gather is copied: it is a host tensor copied into each split by
  `ggml_backend_sched_copy_input` (`ggml-backend.cpp:2086-2125`); the fork's scheduling differs
  from stock only by the async branch and the trailing single sync (`:2183-2185`), which is a
  *reduction* in syncs, not an addition.

### 4.3 GDN / gated-delta-net host work (30 of 40 layers)

Verified by scanning the whole diff for host primitives:

```
git -C ~/pkgs/src/llama.cpp-p40 diff base-ca89968a2..HEAD -- ggml/src/ src/ \
  | grep '^+' | grep -E 'Synchronize|tensor_get|tensor_set|cudaMemcpy'
```
returns only three added lines, all in `ggml-backend.cpp` (the meta fallback and the async-input
path). **No GDN commit adds a `ggml_backend_tensor_get/set`, a sync, or an allocation on the host.**

What the GDN commits *do* add on the host, per node:

* `ggml-cuda.cu:4881-4970` — `ggml_cuda_try_gdn_state_gather` is called for **every** GET_ROWS node
  (`:6377`) and, when the shape checks pass, scans *forward* from `i` to the consumer
  (`for j = i+1; j < n_nodes; j++`, `:4913`) testing up to `GGML_MAX_SRC` sources plus views.
  30 GDN layers ⇒ 30 such scans/token, each ~20-60 nodes ⇒ ~1-2 k node visits/token, ~10-30 µs.
* `cpy-batch.cu:27-76` — `ggml_cuda_try_cpy_batch` per CPY node, bounded by `CPY_BATCH_MAX`.
* The conv-state batching (`45ce42144`, `4cb43bf86`) is one launch instead of 5 — a GPU win.

**Finding: fork differs here, but at ~10-30 µs/token it is not the 5.5 ms.**

### 4.4 The compact causal mask

* It is **not active at decode or at MTP verify**: `src/llama-kv-cache.cpp:3282-3293`
  (`kq_mask_compact`) returns `false` when `ubatch.n_tokens < n_min`, and `n_min` defaults to
  **32** (`:3285`, `LLAMA_KQ_MASK_COMPACT_MIN`). Decode is 1 token, verify is 4-5. So `n_tokens=1`
  ⇒ full f16 mask, identical to stock.
* Bytes per token at 4096 context, decode: the mask is `f16 [n_kv × n_tokens]` = `4096 × 1 × 2` =
  **8192 bytes**, built **once per graph** as a single leaf and shared by all attention layers —
  *not* per layer. If the compact path were enabled it would be `4 × n_tokens` = **4 bytes**.
* The fork's mask *fill* is faster than stock's: `src/llama-kv-cache.cpp:1784-1836` replaces the
  per-cell `cells.seq_has()` loop (32-byte seq set per cell) with SSE2 over `pos_data()`
  (`:1799-1830`). `LLAMA_KQ_MASK_FAST=0` reverts it.
* Small own-goal, not a finding: the fast path still pushes one entry per visible cell into `idxs`
  (`:1836`) although `idxs` is only consumed when a sequence repeats inside one ubatch
  (`prev`, `:1775-1782`), which never happens at 1 token — and `idxs.reserve(n_tokens + n_swa + 32)`
  (`:1782`) is sized for 33 entries, so it reallocates ~7× up to `n_kv`. ~20-40 µs/token.

## 5. Ranked summary and the three most likely causes

Ranked by (fork-only) × (scales with 2372 nodes or with a hard sync) × (plausible µs per unit):

| # | mechanism | fork line | stock line | cost/token (est.) | confidence |
|---|---|---|---|---|---|
| 1 | CUDA-graph precondition scan, and any per-token capture | `ggml-cuda.cu:6516-6542`, `:3645-3725`, `:6553-6605` | gate `:5114-5126` (disabled) | 0.35-1.4 ms; **+ms** if a capture fires | medium-high |
| 2 | draft-vocab logits path: sched sync + blocking 1.35 MB D2H + 280 k fills per verify cycle | `llama-context.cpp:2311-2328`, on by default `llama-model.cpp:2176` | absent | 0.3-0.8 ms | high (that it exists), medium (that it dominates) |
| 3 | one `cudaEventRecord` per host-input copy (45/token) + per graph compute | `ggml-cuda.cu:3307`, `:3329`, `:6609`, `common.cuh:1512` | absent | 0.05-0.15 ms | high |
| 4 | sampler: block verification is O(G · \|P\| · \|dists\|) with full-vocab `P` unless a top-k prefilter is at the chain head | `common/sampling.cpp:1030-1072`, `:973-1002` | per-token rule only | ≤0.1 ms with `LLAMA_SPEC_DRAFT_TOPK=20`; **ms-scale to catastrophic** without | low for this run |
| 5 | graph-build extras: 5 extra `ggml_build_forward_expand` per GDN layer + changed node order | `src/models/qwen35.cpp:391-395`, `:447-459` (same in `qwen35moe`, `qwen3next`) | absent | 0.1-0.3 ms per rebuild | low |
| 6 | GDN gather / cpy-batch forward scans, `conv_decode_pending()` map, per-MUL_MAT activation-cache checks | `ggml-cuda.cu:4881-4970`, `cpy-batch.cu:27-76` | partly absent | 0.02-0.1 ms | low |

The fork also *wins* host time in places, which is why the net is 12 % and not 40 %:
`sched_reset` bitmap walk (~100 µs/graph, `ggml-backend.cpp:2345-2378`), one sync per split instead
of ~9 (`:2183-2185`), `GGML_BACKEND_META_MAX_DEVICES 4`, the `thread_local` device cache
(`ggml-cuda.cu:133-150`), the SSE2 mask fill, the repetition-penalty window, `output_reserve`
64-row headroom and the MTP KV-only catch-up.

### The three most likely causes, with the cheapest confirming experiment

All three experiments are **env vars or one-line reverts, no rebuild**. The fork already ships the
instrumentation needed (`LLAMA_TL` host timeline, `LLAMA_UBATCH_PROFILE`, `GGML_CUDA_GRAPH_DEBUG`,
`GGML_CUDA_OP_PROFILE`).

**A. CUDA-graph machinery on Pascal** — `ggml/src/ggml-cuda/ggml-cuda.cu:6516-6542` +
`:3645-3725` + `:6553-6605`; stock's offline gate is `base:5114-5126`.
Mechanism: with graphs enabled on cc 6.1 every graph compute pays a ~1 KiB memcpy + memcmp per
node (≈4.6 MB/token at 2372 nodes, ~0.35-1.4 ms), because the uid fast path is defeated by the
per-token rebuild; and if the property set is unstable the fork either burns the scan for nothing
(no replay) or re-captures + `cudaGraphInstantiate`s (ms-scale).
Expected: **0.35-1.4 ms/token; up to 5 ms/token in the capture alternation case.**
Experiment (no rebuild): run the same workload with `GGML_CUDA_GRAPHS_PRE_VOLTA` set as now, then
with `GGML_CUDA_DISABLE_GRAPHS=1` (read at `common.cuh:1332-1335`), and separately with
`GGML_CUDA_GRAPH_DEBUG=1` to count `CUDA Graph id N reused` vs `CUDA graph warmup reset` lines per
token. If "warmup reset" appears once per token, the machinery is pure overhead and cause A is
confirmed.

**B. `LLAMA_MTP_DRAFT_VOCAB` verify-path sync + blocking D2H** —
`src/llama-context.cpp:2311-2328`; enabled by default at `src/llama-model.cpp:2176-2179`.
Mechanism: for `n_outputs > 1` the fork allocates a 1.3-1.6 MB `tmp`, calls
`ggml_backend_sched_synchronize` (a **full** scheduler sync, i.e. every stream drained), does a
blocking `ggml_backend_tensor_get`, then scatters into `logits_out` with a 70 k-float `-INFINITY`
fill per row. Stock's single `get_async` (`base:2285-2292`) is on the async path and free.
Expected: **0.3-0.8 ms/token.**
Experiment (no rebuild): `LLAMA_MTP_DRAFT_VOCAB=0` A/B on the same trace; the sync disappears from
the host timeline and the launch/memcpy counts stay identical.

**C. Per-host-input `cudaEventRecord` (the PLE copies)** —
`ggml/src/ggml-cuda/ggml-cuda.cu:3307` (and `:3329`), via `common.cuh:1512-1519`; reached from
`ggml-backend.cpp:2104-2113`.
Mechanism: all 45 `cudaMemcpyAsync` of the `per_layer_token_embd=CPU` gather now go through
`set_tensor_async`, and each records an event on the compute stream — 45 extra driver calls per
token, plus one after every graph compute (`:6609`), all absent in stock.
Expected: **0.05-0.15 ms/token** — real but not sufficient; it matters mainly because it is on the
same path as the trace's 45 copies, and because event records also order the copy stream.
Experiment (no rebuild): delete the two `record_work()` calls in
`ggml_backend_cuda_set_tensor_async/_2d_async` and A/B; or (softer) `GGML_SCHED_ASYNC_INPUTS=0`
(`ggml-backend.cpp:2104-2107`) to send the inputs back through stock's blocking path and see
whether the idle gap widens or narrows.

**Accounting honesty:** A+B+C ≈ 0.7-2.3 ms of the 5.5 ms. The remainder is either the capture
sub-case of A (which alone can cover it) or work spread across the per-node enqueue loop that a
static read cannot attribute. The next measurement I would run is not another code reading but
`LLAMA_UBATCH_PROFILE=1` plus `GGML_CUDA_GRAPH_DEBUG=1` on the fork binary, which splits the
per-ubatch host time into build+alloc / set_inputs / compute-enqueue and reports graph reuse
explicitly — that distinguishes "host work inside enqueue" (causes B, C) from "graph machinery"
(cause A) in one 60-second run.
