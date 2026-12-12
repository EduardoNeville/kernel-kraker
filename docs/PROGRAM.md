# The program

Short version: the plan works, but not as stated. Four things in it need to change before it is
sustainable, and the research (eleven reports, `research/`) says why. This document is the design
that survives contact with the evidence.

---

## 0. What was asked, and what the evidence says

> "For each new relevant model: for each GPU card that fits it, find the best engine, optimize it to
> the fastest possible version, publish it."

| step | verdict | correction |
|---|---|---|
| find the best engine | **too expensive as a search** | the candidate set per card is 2-4 engines, not 20; it is a lookup plus one A/B |
| optimize to the fastest possible | **unbounded, and it collapses** | gate it on the roofline, stop at 85-90% of ceiling; "fastest possible" is how a 16-hour job becomes a 16-month one |
| publish it | **yes, but publish the ledger** | binary bundles are a convenience; the patches + raw logs + `VERIFY.sh` are the artifact |
| automate most steps | **yes for 5 of 6 stages** | kernel discovery is agent-proposed, gate-validated, human-reviewed; automated kernel *generation* does not survive verification (0.88x geomean, below stock PyTorch) |

The rest of this file is the design that follows.

---

## 1. The engine question

### 1.1 There are only four candidates, and the card picks them

From `research/02-engine-landscape.md`:

| card class | candidates that can win | why the others are out |
|---|---|---|
| **Pre-Volta (P40, P100, M40)** | `llama.cpp`, `ik_llama.cpp`, `Strata` | vLLM floor is sm_70 with Marlin at sm_80, SGLang/TRT-LLM/KTransformers are Ampere+, Triton needs CC 8.0, CUDA 13 cannot even compile for sm_61. FP8, NVFP4, FlashInfer, AITER: all SM80+ |
| **Turing/Ampere (T4, 3060, 3090)** | `llama.cpp`, `ExLlamaV3`, `ik_llama.cpp` | TRT-LLM possible but its kernel surface is not hand-optimizable per card |
| **Ada/Hopper/Blackwell (4090, 5090, L40S, H100/B200)** | `vLLM`, `SGLang`, `TRT-LLM` | they are already at 70-90% of roofline in the shapes that matter; there is nothing left to buy |
| **Unified memory (Strix Halo, Mac)** | `llama.cpp`, `MLX`/`oMLX`, `Strata` | different memory model, different bottleneck |

Two structural findings decide this more than any benchmark table:

1. **Day-0 support is table stakes and no longer predicts speed.** vLLM's own post-release work on
   Qwen4 bought 2.7x decode over its day-0 implementation by replacing stock layers with
   model-specific kernels. That is exactly the niche this program occupies, and it also means "who
   supports it first" is the wrong selection criterion.
2. **The engines that support the card are the engines small enough to own.** Strata's whole CUDA
   kernel tree is 38k lines; ggml-cuda is comparable; vLLM's is an order of magnitude larger and
   split across CUTLASS, FlashInfer, Triton and hand-written CUDA.

**Rule: pick by card class, then A/B the top two on the card for 2 GPU-hours. Never more.**

For the P40 specifically the A/B is `llama.cpp-p40` vs `Strata`:
- our fork: +36% decode on a 27B, ~330 logged experiments of Pascal work, no Qwen4 run yet;
- Strata: a `qwen35moe` backend already hand-written, four merged sm_61 kernel changes
  (203 -> 256 t/s prompt, 34 -> 38 t/s decode), P40 community reports in-repo;
- stock llama.cpp on Qwen4-35B-A3B Q4_K_M with expert offload: **38.4 t/s** write, 686-801 t/s read.

---

## 2. The roofline gate

Every combo gets three numbers before a single kernel is written:

    bytes_per_token = active weight bytes + KV bytes read + activation traffic
    ceiling_tps     = measured_stream_bw / bytes_per_token
    efficiency      = stock_tps / ceiling_tps

`measured_stream_bw` is measured on the card, in that session (`tools/probe.sh`; P40: 251-253 GB/s,
not 346). Decode bandwidth is the only denominator that matters at batch 1; prefill is a different
gate.

| efficiency | what it means | action |
|---|---|---|
| >= 85% | the engine is at the card's limit | publish stage 3, no kernel work |
| 60-85% | real headroom, known classes of fix | stage 4, patch library first |
| < 60% | something is structurally wrong (offload, unfused chain, launch storm) | profile before patching; the fix is usually the config, not the kernel |

The gate is what makes the program finite. Without it, "optimize to the fastest possible" has no
stopping condition, and the P40 fork's own OPTLOG shows what that costs: 329 numbered attempts
whose header verdicts are 86 kept, 36 reverted, 11 rejected, 8 no-gain - i.e. roughly six in ten
experiments survive, and the winners concentrate in eight classes while thirteen classes produced
nothing across both forks. Knowing which thirteen is the difference between a week and a quarter.

---

## 3. First target: Qwen4-35B-A3B on the P40

The model, from `research/04-qwen4-a3b.md` (config.json, verified locally in the GGUF header):

| | |
|---|---|
| layers | 40: 30 x gated-delta-net (linear attention) + 10 x Qwen Sparse Attention, interval 4 |
| experts | 256 routed, top-8, + 1 shared; hidden 2048, expert FFN 512 |
| KV cache | **only the 10 QSA layers**, 20 KiB/token BF16, 10 KiB at q8_0 |
| state | ~60 MiB/sequence of GDN recurrent state, constant in context |
| extra | 20.5B-parameter PLE/ngram table (sparse, host-side), 1-layer MTP drafter |
| context | 1,048,576 native |
| engine arch string | `qwen4exp` - **already in our fork** (no upstream merge needed to load it) |

### Why this is the right first combo

Computed from the actual GGUF header, all three shards, 882 tensors (`tools/gguf_info.py`):

| | |
|---|---|
| PLE / per-layer embd | 12.08 GB at IQ4_NL - a 160M-row **gather**, a few rows per token, not a matvec |
| expert stacks | 13.09 GB (40 layers x 3 projections x 256 experts) |
| active expert bytes | 0.41 GB/token at top-8 of 256 |
| dense bytes | 2.68 GB/token - attention/SSM 1.45, output head 0.63, shared experts 0.56, token_embd excluded (gather) |
| **active bytes/token** | **3.09 GB** |
| P40 measured bandwidth | 251 GB/s |
| **roofline** | **81.1 t/s** |
| best measured today (llama.cpp, offload config, someone else's run) | 38.4 t/s |
| **our baseline** (fork + patch 01, PLE on CPU, all layers on GPU, tg128, 2 sessions) | **26.5-30.1 t/s** (median 28.3) |
| **our baseline, prefill** (pp512, cold) | **695.9 t/s** |
| best measured today (Strata, cousin model) | 67 t/s |
| **efficiency today** | **35%** (34.9% of 81.1 t/s) |

Generation length matters on this card: tg16 reads 33.97, tg32 30.60, tg128 26.5-30.1 t/s. All
claims below are at tg128, the protocol's standard, unless stated.

A ~1.7-2x gap, not the 2.5-4x an active-parameter estimate suggested. Two corrections came out of
doing this arithmetic, and both matter:

1. **The dense weights set the roofline, not the experts.** 2.68 GB of the 3.09 GB read per token is
   attention, the output head and the shared expert. Quantising experts harder barely moves the
   ceiling, and a *bigger* quant (IQ3_XXS) lowers it - so the quant choice is a quality/speed trade
   the sweep has to make, not an obvious "smaller is faster".
2. **The PLE table and `token_embd` are gathers**, 12.08 GB of file size that costs a few KB per
   token. Any roofline tool that counts them as dense reports 69 t/s or 21 t/s instead of 81 and
   sends the work in the wrong direction. That is why `tools/gguf_info.py` classifies by tensor role.

So the honest target on this card is **60-70 t/s, i.e. 75-85% of roofline** - a 55-80% gain over the
best published P40 number, in the same range as the fork's earlier wins (+36% to +61%). Anything
claiming 100+ t/s at these bytes is claiming over 120% of the card's measured bandwidth.

### What actually causes it

Not bandwidth. The same model on a 3090 (936 GB/s) delivers 168 t/s, which is 22% of *its* naive
ceiling - the step is **overhead-bound on every card**, and pre-Volta is the worst place to be
overhead-bound:

- 320 expert FFNs + 160 hyper-connection GEMM chains + 30 sequential recurrences + 10 indexer passes
  **per token**, on a launch path with no PDL, no `cp.async`, no tensor cores, fp16 at 1/64 rate;
- the one public data point on this exact arch on Pascal is llama.cpp issue #27980: `qwen4exp` at
  18.0 t/s on 4x P40 while a heavier `qwen3.5moe` does 29.5 - the wrong way round - and forcing MMQ
  or removing the CPU offload changed nothing. The reporter's suspect is the per-token `ssm_scan` /
  `ssm_conv` in 36 of 48 layers. **No fix has landed.**
- our fork already has the machinery for this class: single-token CUDA graphs
  (`GGML_CUDA_GRAPHS_PRE_VOLTA=3`), SSM_CONV+SiLU and SSM_CONV+ADD+SiLU fusion, the delta-net state
  gather read in place, and a compact causal mask.

### The work, in the order it should be tried

| # | change | expected | risk |
|---|---|---|---|
| 0 | **fix the offload first**: this pack is 27.9 GB, of which 12.1 GB is the PLE table and 2.8 GB is
 token_embd/head; keeping the PLE on host and the experts resident needs a *smaller* expert quant than
 this Q2_K pack, so the sweep decides the pack before any kernel work | the difference between 35% and
 whatever the real floor is | the honest possibility that 28 t/s already *is* near the pack's limit |
| 1 | full GPU residency: IQ3_XXS-class 3.25 bpw (14-16 GB) + PLE table on host + q8_0 KV; no `--n-cpu-moe` | large: removes the PCIe expert stream | shard completeness (ISTA's IQ3_XXS is missing shard 2 as of today) |
| 2 | whole-graph CUDA graphs for the fixed-width verify step | the fork measured +6.7% on the speculative path after graphs were rejected twice on plain decode | graph capture with the indexer's dynamic selection |
| 3 | MTP drafting with sampled verification | +13-57% published on other cards | the fork already lost time to a draft head that silently accepted 0/1191 |
| 4 | one launch per layer for the 8 expert FFNs (fused dispatch, dp4a) | **already true** - `moe_weighted_reduction_f32` runs 40.6x/token, so the 7 adds are one kernel | none, nothing to do |
| 4b | the three geometry constants (q2_K warps, q8_0 rows, q4_K rows) | **refuted** at +/-2% resolution: 1.0225 [0.9975,1.0395], 1.0115 [0.9840,1.0365], 0.9975 [0.9745,1.0230] - `combos/p40-qwen4-35b-a3b/docs/H1-VERDICT.md` | none, the lever is not there |
| 4c | hc_ffn bf16 -> q8_0 pack (-5.4% bytes/token) | **refused by the quality gate**: KLD 0.028168, top-1 94.284% | shipping a measurable behaviour change for an unmeasurable speed gain |
| 5 | GDN recurrence + conv fused, state kept in registers across the 30 layers | removes the #27980 suspect | bitwise state layout, needs the gate |
| 6 | QSA indexer on sm_61: `turing_mma_available()` currently gates the fast kernel off | 10 passes/token from generic to DP4A | block selection must stay identical or KLD moves |
| 7 | hyper-connection chain fused (160 small GEMMs/token) | unknown, profile first | newly added upstream, no Pascal baseline |

Target: **60-70 t/s** on one P40 at this active-byte count, i.e. 75-85% of roofline, published with
gates - a 55-80% gain over the best published P40 number. Below 60% of roofline the diagnosis is
structural (offload, unfused chain, launch storm); there is no point patching a kernel that is not
the bottleneck.

### What we cannot claim yet

- Nobody has measured this model on a P40 with full residency. Our own 38.4 t/s figure is an
  offload configuration; it is a floor, not a baseline.
- Accuracy gates for `qwen4exp` on sm_61 do not exist yet. The first deliverable is a KLD/token-hash
  baseline, before any patch.

---

## 4. The automation

Six stages, five of them mechanical. The stack, from `research/06-autotune-prior-art.md`:

```
  matrix.yaml ──► stage 0 feasibility ──► stage 1 roofline ──► stage 2/3 sweep ──► stage 4 patches ──► stage 5 publish
      │                tools/gguf_info.py       tools/roofline            bench/run.sh       patches/         tools/publish.sh
      │                                        + tools/probe.sh          (runtime knobs)    (git, gated)     (bundle, logs, VERIFY.sh)
      └──────────────────────────── tools/matrix.py renders the ledger ◄──────────────────────────────────────┘
```

Four decisions that make it cheap:

1. **Runtime-tunable search, compile-time ship.** The dominant cost in the P40 loop was the rebuild:
   90 s for runtime knobs, ~25 min when a header moved, against a 7 s microbenchmark and a 5-10 min
   gate. So the search space (mmvq rows/block, block size, split-k, FA tile width, per-layer quant,
   `-ot` assignment, KV type) must be env/table-driven during the sweep, then frozen into defaults
   for the release. The P100 fork deleted its `-DP100_*` knobs for good reasons; the answer is
   "knobs for search, defaults for shipping", not one or the other.
2. **The gate is stronger than the optimizer.** KernelBench-Verified: best frontier model scores
   0.88x geomean against honest baselines, 14/234 agent sessions flagged for reward hacking. So the
   validator - hidden shapes, roofline caps on claimed GB/s, memory-growth check, KLD band, token
   agreement - is the part to invest in. An agent proposes; the gate disposes.
3. **One repo per combo, generated from a template.** No shared branch that rots; each combo pins
   the upstream commit it forked, carries `patches/NN-*.patch` with the measurement in the commit
   message, and can be rebuilt or abandoned independently.
4. **The matrix is the only dashboard.** `matrix.yaml` -> rendered table -> README. If a combo is not
   in the matrix with a measured number and a log, it did not happen.

---

## 5. Costs

### Per combo

| stage | GPU-hours | wall clock (agent) | notes |
|---|---|---|---|
| 0-1 | 0 | 10 min | no GPU: header parse + arithmetic |
| 2 baseline | 1-2 | 1 h | 3 quant points x interleaved arms |
| 3 sweep | 2-4 | 2 h | the sweep is parallel across configs, sequential within a card |
| 4 kernel work | 0-8 | 1-5 days | only for combos under the gate; 40 min-1 h per kept experiment, 5-30 min per dead end |
| 5 publish | 0 | 30 min | |
| **total, no kernel work** | **3-6** | **half a day** | |
| **total, with kernel work** | **+10-20** | **+1 week** | the P40's own marginal cost for a new card on an existing fork was ~16 h of code |

### Rented hardware

From `research/07-runpod-ops.md`, on-demand list price 2026-12-12: A5000 24 GB $0.16/h, 3090
$0.22/h, 4090 $0.34/h, 5090 $0.69/h, L40S $0.79/h, A100 $1.19/h. **The P40 and P100 are no longer
listed on RunPod** - the legacy lane must come from Vast.ai hosts or the card in this room.

So: ~$1 per combo at stage 2-3 on a rented A5000, ~$5 with kernel work. The binding cost is agent
time and rebuild time, not GPU rental. That is the opposite of the usual assumption and it changes
the plan: **maximise parallel combos per agent-hour, not GPU-hours per dollar.**

---

## 6. Sequencing

From `research/09-demand.md`: the 12-16 GB class is ~14x the 24 GB class on Steam; the 3090 is the
most liquid used card (769 US eBay sales/30d, 2,346 rentable on Vast); Qwen4-35B-A3B is already the
dominant local model (26.3M GGUF downloads in 9 days); the P40 is 60 sales/30d.

| order | combo | why here |
|---|---|---|
| 1 | **P40 + Qwen4-35B-A3B** | we own the card, zero infrastructure risk, and it is the hardest overhead-bound case - the method that wins here transfers |
| 2 | **3060 12GB / 4060 Ti 16GB + Qwen4-35B-A3B** | 14x the population; forces the expert-offload/caching lane, which is the only lane for most users |
| 3 | **3090 24GB + Qwen4-35B-A3B** | liquid, rentable, the "sweet spot" card people ask about; benchmark credibility play |
| 4 | **5090 32GB + Qwen4-35B-A3B** | newest large-consumer; FP4 kernels are still moving |
| 5 | **Strix Halo 128GB unified + Qwen4-35B-A3B** | different memory model, high ticket, nobody tunes it |
| 6 | **P40 + Qwen3.8-27B dense** | finish the known card as a reference bundle |
| 7-10 | V100-16, A5000 24, Arc B580, M40 | bandwidth-per-dollar leaders from `research/05-gpu-matrix.md` |

Rule for the queue: one combo per model generation may be "research"; the rest must be stage 3 only
(config + quant + publish) or they will not ship.

---

## 7. Sustainability

The failure mode is not technical, it is maintenance. Upstream moves ~700 commits a month; every
merge re-breaks a Pascal assumption (the OPTLOG records a parameter shifting into a `bool` with no
warning, and two cross-stream races that passed 14,600 op cases). So:

- **Patch stack, not fork-forever.** Wins live in `patches/` as arch-gated, one-commit-per-logical-
  change files against a pinned upstream SHA; the branch is regenerated by `git rebase` + gates.
- **The gate fails loudly on a merge:** KLD against a pre-merge logit snapshot, op-suite count, and a
  one-shot smoke test that diffs the first 32 token ids (`VERIFY.sh`).
- **Sunset is scheduled, not discovered.** CUDA 13 removed offline compilation below CC 7.5 and the
  R580 driver branch is the last for Pascal (critical fixes to ~Oct 2028). The P40 lane therefore has
  a known end date; the toolchain is containerised at CUDA 12.9 so the build does not depend on the
  distro, and no combo may depend on a Python CUDA extension.
- **Bus factor is the real risk** in the engine we might pick: Strata is a single-maintainer project.
  Adopting it as a base for a published bundle means either contributing the patches upstream or
  being prepared to maintain a fork of it.

---

## 8. What the research changed about the plan

Ten findings, in order of how much they cost if ignored (`research/INDEX.md` has the detail):

1. **"Fastest possible" needs a stopping rule** - the roofline gate.
2. **Automated kernel generation does not work yet** (0.88x verified geomean) - the gate is the
   product, the agent is a search driver.
3. **We cannot build for sm_61 with CUDA 13** - pin 12.9 in a container, today.
4. **The card is not bandwidth-bound at 38 t/s** - it is launch/dependency bound; the fix list is
   fusion and graphs, not bytes.
5. **Only the 10 QSA layers cache KV**, 20 KiB/token - 1M context is arithmetically reachable on 24 GB
   with q8_0 KV. That is a headline feature nobody else can claim on a $200 card.
6. **Competition exists**: a solo operator shipped MIT sm_61 llama.cpp patches with 22,409/22,409 op
   passes and KLD <= 1e-6 on 2026-12-03; FLYX and Strata publish per-card tuning. "Nobody tunes the
   P40" is false this week. The moat is coverage speed plus a ledger people cite.
7. **The 12-16 GB class is 14x the 24 GB class** - sequencing follows population, not the card we own.
8. **GGUF packaging is not standardised**: the same model ships at 28 GB (ggml-org, PLE included) and
   14 GB (ISTA, PLE separate), and ISTA's shards are currently incomplete. Stage 0 must verify shard
   completeness and what is inside the file before anyone downloads 30 GB.
9. **Redistribution has three traps**: NVIDIA `.so` files must not sit under the MIT declaration;
   product names must not fuse vendor marks with a superlative; driver floors are documentation, not
   artifacts.
10. **The P40 lane has a sunset date** (R580, ~Oct 2028) - plan the transfer of the method to cards
    that outlive it.

---

## 9. Does this make sense? (direct answer)

Yes - with these changes:

- **Stop searching for "the best engine".** Two candidates per card, one A/B, move on.
- **Replace "fastest possible" with "% of measured roofline".** 85% is the finish line; below 60% the
  fix is almost always configuration, not a kernel.
- **Publish the ledger, not just the binary.** The numbers, the logs, the patches, the card
  fingerprint. That is what a fork cannot copy cheaply, and what makes the next combo faster.
- **Automate 0-3 and 5, keep 4 human-reviewed.** The evidence that automated kernels do not survive
  verification is strong enough to plan around, not to hope against.
- **Do the P40 first because it is the hardest case we can measure without renting anything** - and
  because a method that produces 60 t/s where llama.cpp gets 38 is portable to every other card.

The honest risk: if stage 3 lands at 85% of roofline on the P40 (possible - SSM state and small
expert GEMMs may be genuinely hard on sm_61), the combo publishes as a config result and the kernel
lane moves to the 12-16 GB class, where the structure of the problem is different and the population
is 14x larger.
