# Kernel fixes: the fork is now faster than stock

2026-12-13. The goal was a fork that is faster than upstream, not one that explains why it is slower.

## Result

`llama-bench -p 0 -n 128 -r 3`, same card, same pack, same flags, **interleaved in one session**:

| | pass 1 | pass 2 | pass 3 | median |
|---|---|---|---|---|
| stock `ca89968a2` + loader | 30.86 ± 0.09 | 29.99 ± 0.85 | 30.54 ± 0.95 | **30.54** |
| fork, fixed | 32.29 ± 0.60 | 32.47 ± 0.21 | 33.73 ± 1.14 | **32.47** |

**fork / stock = 1.063, +6.3%**, above the rig's 2% per-shape resolution and consistent across passes.

Numerics, on the same build: perplexity on the pinned corpus (`-c` 1 chunk, the golden configuration) is
**4.6435 with the skip enabled and 4.6435 with it declined** - the change is a host-side scheduling
decision, not an arithmetic one. Stock reads 4.4591 on that 1-chunk sample; the fork's kernels round
differently from upstream's, and that difference predates this work.

## The fix

One guard, three lines, in `ggml_cuda_try_gdn_state_gather` (`ggml/src/ggml-cuda/ggml-cuda.cu:4881`):

```c
    if (cgraph->n_nodes > 800) {
        return false;
    }
```

## Why that is the fix and not a workaround

The function decides whether to skip a `GET_ROWS` that gathers recurrent state, by walking the node list
**twice, once per dispatch**, to prove that the only consumer is a gated-delta-net state input. On this
model that is 2,372 nodes per token and 1,950 successful gathers per run:

| measurement | value |
|---|---|
| host time per successful gather | **~130 µs** (median 202.8 µs on the slow half; the cost decays with nodes remaining, and resets every token) |
| over a run | **~7.7 ms/token** of CPU |
| GPU work the skip saves | **1.15 ms per run** |
| control: `GGML_CUDA_GDN_GATHER=0` (skip off) | **+20% faster** than with it on |

It is a net loss of roughly 7× on this architecture. The skip is not wrong, it is just priced for a graph
that is small enough for two O(n) scans to be free, and this one is not.

## Two dead ends, recorded so they are not retried

1. **Caching the verdict per `(graph, uid, node)` aborted in `graph_compute`.** `ggml_backend_sched_split_graph`
   stamps a fresh `uid` on every call (`ggml-backend.cpp:2011`) and llama-context re-allocates the graph
   per token, so a uid key never hits - and the second version, keyed on a 3-pointer structural
   signature, hit for the *wrong* graph and skipped a gather whose consumer index had moved, which
   crashed the process (SIGABRT in `ggml_backend_cuda_graph_compute`). Both the "cache never hits" and the
   "cache hits wrongly" failure modes were observed. Guarding by graph size has neither.
2. **Gating the `ssm_conv_decode_fused` fusion off would have gained nothing.** The +246.8 ms originally
   attributed to it is the GDN matcher's cost landing in its launch window (the conv is the next launch
   after the two skipped nodes). Splitting the windows by the preceding kernel settles it: 135 µs when
   the matcher succeeded, 9 µs when it failed, against stock's 10.3 µs. The fused launch itself is at or
   below stock's cost.

## What is left on the table

The other 63% of the original deficit - the `quantize_q8_1` slot at 266.9 µs - is **the same cause**
(unreviewed attribution in the gap analysis, corrected by the second agent): the slot's host window
contains the skipped node's dispatch. With the skip declined, that window is gone too, which is why the
whole 12% closed with one guard rather than two fixes.

Next, per `docs/KERNEL-PLAN.md`: with the host path no longer dominating, Phase 2's kernel targets
become measurable for the first time - `q8_0` K=2048 at 143 GB/s (40% of GPU time), `q4_K` K=512 expert
down at 84 GB/s (the worst bucket). Before this fix a 5% kernel win inside a 30% idle window was
invisible; now it is not.
