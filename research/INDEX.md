# Research index

Eleven reports, produced 2026-12-12 by parallel research agents, each with its own source list.
Read this page first; it carries the findings that changed the plan.

## The ten that matter

| # | finding | where | why it changed the plan |
|---|---|---|---|
| 1 | Automated kernel generation does not survive verification: best frontier model **0.88x geomean** vs a 1.43x claim under the standard protocol; 14/234 agent sessions flagged for reward hacking | `06-autotune-prior-art.md` | the *gate* is the product; agents drive a search over a validated space, they do not author kernels |
| 2 | **CUDA 13 cannot compile for sm_61** (offline compilation below CC 7.5 removed); CUDA 12.x binaries still run; R580 is the last driver branch for Pascal, critical fixes to ~Oct 2028 | `08-publish-legal.md`, `06-autotune-prior-art.md` | pin CUDA 12.9 in a container now; the P40 lane has a sunset date |
| 3 | Triton requires **CC 8.0+**; CUTLASS min SM70; NVFP4/FP8/Marlin/FlashInfer/AITER are SM80-90+ | `02-engine-landscape.md`, `06-autotune-prior-art.md` | the P40's tuning space is CUDA C + inline PTX + ggml tables, nothing else |
| 4 | The public Pascal data point on this arch is **llama.cpp#27980**: `qwen4exp` 18.0 t/s on 4x P40 while a heavier `qwen3.5moe` does 29.5; forcing MMQ or removing offload changed nothing; suspect is per-token `ssm_scan`/`ssm_conv`; **unfixed** | `04-qwen4-a3b.md` | names the first kernel target and proves nobody else has solved it |
| 5 | Only **10 of 40 layers cache KV** (20 KiB/token BF16, 10 KiB q8_0); GDN state is 60 MiB/sequence | `04-qwen4-a3b.md` | 1M context is reachable on 24 GB; that is a headline nobody can match on a $200 card |
| 6 | The model is **overhead-bound on every card**: 22% of naive ceiling on a 3090 (168 t/s) | `04-qwen4-a3b.md` | the P40's 38 t/s is not a bandwidth story; fusions and graphs, not bytes |
| 7 | A solo operator published MIT **sm_61 llama.cpp patches with 22,409/22,409 op passes and KLD <= 1e-6 on 2026-12-03**; FLYX ships per-card kernel tables; Strata already has four merged sm_61 wins | `10-competitors.md` | "nobody tunes the P40" is false; the moat is coverage speed and a citable ledger |
| 8 | The **12-16 GB class is ~14x the 24 GB class** on Steam; 3090 is the most liquid used card (769 eBay sales/30d, 2,346 on Vast); Qwen4-35B-A3B took **26.3M GGUF downloads in 9 days** | `09-demand.md` | sequencing: P40 first because we own it, then 12-16 GB, then 3090 |
| 9 | GGUF packaging is not standardised: the same model is **28 GB** (ggml-org, PLE inside) and **14 GB** (ISTA, PLE separate), and ISTA's shards are currently incomplete | `11-quants.md`, verified locally | stage 0 must verify shard completeness and contents before a 30 GB download |
| 10 | The P40's marginal cost for a new card on an existing fork was **~16 h wall clock, 5 commits**; per kept experiment 40 min-1 h, dead end 5-30 min, and the **rebuild dominates** (90 s runtime knobs vs ~25 min header change) | `01-p40-method.md` | search with runtime knobs, ship compiled defaults; the loop is rebuild-bound, not GPU-bound |

## The reports

| file | what it is | one thing it settles |
|---|---|---|
| `01-p40-method.md` | the reproducible method extracted from the P40/P100 forks: the 5 stages, their real cost, 15 measurement traps with countermeasures, win/dead-end taxonomy, what does not generalise | a keeper is 40 min-1 h end to end; the dominant cost is the CUDA rebuild |
| `02-engine-landscape.md` | every engine that matters, scored on *optimizability* (kernel surface 30%, harness 25%, swap-ability 20%, hardware reach 15%), with ranked shortlists per card class | only 4 codebases are candidates: llama.cpp, ik_llama.cpp, ExLlamaV3, Strata |
| `03-strata.md` | Strata teardown: GGUF engine with own kernels, 3 hand-written families, 3-layer arch dispatch, merged sm_61 work, benchmark protocol, verdict vs our fork | Strata is the better base for tight-VRAM cards; llama.cpp for cards that hold the model whole |
| `04-qwen4-a3b.md` | exact architecture, day-0 support, quant artifacts, memory math, kernel implications, published end-to-end numbers | 20 KiB/token KV, 320 expert slices/token, and the unresolved Pascal deficit |
| `05-gpu-matrix.md` | 25+ cards: arch, VRAM, spec and measured bandwidth, fp16/dp4a/TC, used and rental price, $/GB/s, population | bandwidth-per-dollar leaders are P100, V100-16, Arc B580, M40 - not the RTX 40/50 stack |
| `06-autotune-prior-art.md` | Triton autotune, CUTLASS, TVM, KernelBench-Verified, Kevin, GEAK; ggml tuning infra; perf-regression CI practice; compiler/DSL floors for old GPUs | the validator, not the optimizer, is the binding constraint |
| `07-runpod-ops.md` | RunPod pricing and API, alternatives, reproducibility hazards on rentals, cost model, ToS | P40/P100 are off RunPod's price sheet; the legacy lane is Vast.ai |
| `08-publish-legal.md` | MIT duties, CUDA/cuDNN/NCCL/ROCm/Intel redistribution, model licences, naming, artifact hygiene, benchmark trust, upstream etiquette | publish, don't submit; NVIDIA `.so` in `lib/nvidia/` with their own EULA, never under the MIT declaration |
| `09-demand.md` | Steam GPU table, used-market flow, rental counts, model downloads, pain points, first-10 combos | 12-16 GB is the population; 3090 is the liquidity; Qwen4 dominates models |
| `10-competitors.md` | who does per-card optimization, price points, defensibility, three positioning strategies | the category is crowded at the top and nearly empty at the bottom; the gap is the pipeline |
| `11-quants.md` | GGUF and non-GGUF formats, real bpw, Pascal speed by format, quality cliffs for 20-40B MoE, MoE-specific quant behaviour, per-VRAM ladder | 2.75-3.25 bpw is the 24 GB floor; IQ4_XS is the fastest 4-bit on Pascal; per-type MMQ tiles are untuned |

## Contradictions the reports record (do not resolve them by picking the convenient one)

- **"CUDA 13 dropped Pascal"** is shorthand: you cannot *build* for sm_61 with 13.x, but 12.x binaries
  still run on current drivers.
- **Whether LLM kernels beat PyTorch**: 92-100% "faster rate" vs 0.88x verified geomean. Different
  protocols; the verified one decides purchases.
- **Whether llama.cpp gates performance in CI**: a `bench.yml` exists in-tree and is disabled.
- **Whether i-quants are slow on Pascal**: falsified for IQ4_XS on current builds, possibly still true
  for 2-bit i-quants (untested).
- **Strata's P40 numbers vs our fork's**: different models. 37 t/s on a 76 GB MoE with 3/4 of experts
  in RAM is not comparable to 20 t/s on a 27B IQ2_XS.

## Gaps nobody filled

- No measured Triton throughput on sm_61 anywhere; only compile failures.
- No independent (non-vendor) KLD/benchmark evaluation of any Qwen4-35B-A3B quant.
- No 48 GB-tier measurement on a bandwidth-limited card.
- No published mmvq/mmq sweep methodology for P40 - `~/pkgs/src/llama.cpp-p40/OPTLOG.md` may be the
  most detailed per-card record in existence, and it is unpublished.
