# Phase 0: the fork's kernels are faster. Its wall clock is not.

Profiled 2026-12-13, back to back, same command, same card, same pack:

    llama-bench -m Qwen4-35B-A3B-Q2_K-00001-of-00003.gguf -ngl 999 -fa on \
                -ot per_layer_token_embd=CPU -p 0 -n 64 -r 1

| | fork `810c9b821` | stock `ca89968a2` |
|---|---|---|
| GPU kernel time, 64 tokens | **1621 ms** | 1694 ms |
| launches | 151,832 (**2372/token**) | 154,497 (**2414/token**) |
| tg128, same-session bench | 27.83 t/s | 31.67 t/s |
| wall per token | 35.9 ms | 31.6 ms |
| **GPU busy share** | **70.5%** | **83.8%** |
| **idle per token** | **10.6 ms** | **5.1 ms** |

**The fork does the same work in less GPU time and loses anyway.** It even issues fewer launches.
The entire 12% deficit, plus a little, is the difference between 10.6 and 5.1 ms of idle per token:
**5.5 ms/token that the fork spends waiting and stock does not.**

That kills the plan's Phase 1 as written. The 12% is **not** a kernel regression - it is host-side
pipelining: graph replay, per-token copies, synchronisation, or the enqueue path. The fork's own
`HANDOFF.md` listed exactly this class as its oldest open thread ("per-GPU enqueue threads", "the host
waits", "draft-step host prep"), which is consistent.

## What this changes

1. **Phase 2 is not the fix for the deficit.** Making matvecs faster would widen a gap that is already
   in the fork's favour and leave the wall clock where it is. Phase 2 still matters for absolute speed,
   but it cannot be evaluated until the host gap is closed - a 5% kernel win inside a 30% idle window is
   invisible.
2. **Phase 1 becomes: find the 5.5 ms.** Candidates, cheapest first:
   - single-token CUDA graph replay (`GGML_CUDA_GRAPHS_PRE_VOLTA=3`, on by default in the fork);
   - the 2895 `cudaMemcpyAsync` per 64 tokens (45/token) - the PLE gather path is the obvious source,
     and stock does the same count, so the difference is what happens *around* them;
   - the fork's host-side sampler/mask plumbing (`LLAMA_TL=1` gives a host timeline).
3. **The graphs evidence is contradictory and must be re-measured cold.** Two readings:
   hot session (all four arms ~21-23 t/s): fork graphs off **21.97** vs on **21.02** - graphs cost 4.5%;
   earlier cooler session at tg32: graphs on **30.60** vs off **27.34** - graphs gained 12%.
   Different thermal states, opposite conclusions. Until an interleaved cold A/B settles it, no claim.

## Method note, so this is not repeated

The first attempt compared an nsys profile of the fork taken on 2026-12-12 with one of stock taken on
2026-12-13. That is invalid - the totals differ by 4% and thermal state alone can move them more. Both
were re-taken in one session before anything was concluded. The table above is the second attempt.

## The next measurement

`LLAMA_TL=1` on both builds for one 64-token run, and count the wall time in three buckets: GPU busy,
GPU-to-GPU gaps inside a graph, and host time between graphs. That localises the 5.5 ms to a component
instead of a suspicion, and it is a half-day job - not a week of kernel work.
