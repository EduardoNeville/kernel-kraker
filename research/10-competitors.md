# Research: "Optimized inference engine per model per GPU card" — who does it, and how would we differentiate?

Date: 2026-12-12. Priced and dated where evidence exists.

## Summary

The category is real and crowded at the top: Strata (Niko1221) downloads a per-card engine on first start, FLYX ships "measured kernel tuning tables for 16 NVIDIA GPUs", ik_llama.cpp publishes a per-model-family × per-card map of what runs on the GPU, and Together's TKCC re-optimizes a model for new hardware in under 24 hours with agents. The specific gap — a gated per-(model, card) bundle for an abandoned card like the Tesla P40 — is **not empty**: a solo operator published MIT sm_61 llama.cpp patches with `22,409/22,409` backend-op passes and mean KLD ≤ 1e-6 on **2026-12-03**, nine days ago, and a second repo publishes reproducible P40 numbers. "Nobody tunes the P40" is false this week. What is still missing is coverage at speed plus a measurement ledger others cite — the pipeline, not the first patch. Payment evidence points away from selling bundles to owners of a $200–250 card and toward selling credibility or pipeline to someone else.

## Method and evidence standard

Claims are tagged **direct evidence** (the source says it), **interpretation** (I am reading the source), or **inference** (my reasoning, no source). High confidence requires a primary source I read myself. Upwork and G2 block automated fetches (HTTP 403), so contractor and Nexa rates rest on secondary pages and are labelled low.

## 1. The field

### 1.1 Engine vendors

**ggml-org/llama.cpp** is the substrate everyone forks. It tunes at *build* time (`-DCMAKE_CUDA_ARCHITECTURES`) and dispatches at *runtime* by compute capability, but publishes **no per-card artifacts and no per-card matrix**. Per-card numbers live in community threads — e.g. [Discussion #15013](https://github.com/ggml-org/llama.cpp/discussions/15013), an RTX 3090 owner posting 7B Q4_0 at 5153.91 t/s pp512 / 168.95 t/s tg128. Direct evidence, but user-supplied, single-card, no maintainer guarantee. CI runs `test-backend-ops`; no per-release KLD gate per card. **Gap:** legacy architectures get generic fallbacks and nobody is accountable for a given (model, card) pair.

**ik_llama.cpp** is the performance fork — SOTA quants, repacking, MLA, fused delta-net, tensor parallel, MTP, DFlash, many landing here first. It also holds the most useful document in the field: [`docs/pascal-volta.md`](https://github.com/ikawrakow/ik_llama.cpp/blob/main/docs/pascal-volta.md) is a per-model-family × per-card (P100/P40/V100) × per-KV-type × per-batch-size table of whether flash attention runs on the GPU or falls back to the CPU. It states that sm_61 lacks `fast_fp16_available` and always uses f32 kernels, and that *"Please do not enter issues related to ... old Nvidia GPUs ... They will not get resolved unless you roll up your sleeves."* (direct). And: *"sm_61 FA placement comes from a P100 that reports compute capability 6.1 ... No model was run this way"* (direct). **Gap:** it documents the P40's deficiencies precisely and declines to fix them; the P40 column is inferred from a P100.

**Strata (Niko1221)** is the closest thing to our product. MIT, free, ~57.6k stars (third-party [star-history](https://www.star-history.com/niko1221/strata)). Per-VRAM model packs ("Compact 11.49 GB → 12 GiB card", "Balanced → 24 GiB", "Ultra → 32 GiB"), and **the app downloads the engine for your card on first start** — community reports name targets `windows-x86_64-hip-rdna3`, `q4-lite/sm_70`, `sm_86`, `sm_120`, `gfx906`, `gfx1100`, `gfx1201`. It ships [`BENCHMARK_PROTOCOL.md`](https://github.com/Niko1221/Strata/blob/main/docs/COMMUNITY_BENCHMARKS.md) with fixed prompts, twelve sanity checks, `results.json`, and reports carrying hardware, driver, engine version and per-request JSON. Two weaknesses are in its own docs: the protocol *"is still a draft until a pilot has run on two kinds of hardware"*, and older reports *"were made before it existed and are not standard results."* Its hardware table lists **RTX 20/30/40/50, RX 7700–9070, RX 6800/6900 (experimental), Arc Linux, Apple Silicon, Strix Halo, DGX Spark — no Pascal, no sm_61**. Community reports do cover V100 (sm_70), MI50 and Radeon VII, so old datacenter cards are in scope by community effort, but I found no P40 entry.

**FLYX (enwove)** is the newest direct entrant. Apache-2.0, ~66 MB `.exe`. Its claim is exactly ours: *"Tuned per GPU, zero manual flags — Ships measured kernel tuning tables for 16 NVIDIA GPUs."* It publishes per-card numbers for 4 GPUs (5090/4090/3090/5070 Ti) and a numerics gate: *"Every GPU kernel is tested against a float64 reference; default FP8 K/V stays within KL 0.0009–0.0016 of 16-bit on 27B."* Day-0 Qwen4. **But:** `sm_80`–`sm_120`, driver ≥ 580, one GPU per process. Pascal excluded by construction.

**llamafile** contributes `tinyBLAS` (hand-written GEMM with runtime dispatch) — per-family kernel work, not per-card tables. **KoboldCpp** wraps llama.cpp with UI/image/voice. **LM Studio** wraps llama.cpp and MLX and monetizes cloud, not tuning. **Ollama** has its own engine plus a llama.cpp runner and VRAM-based scheduling; hardware docs, no per-card performance. **Jan** is a frontend. **Nexa** is an on-device SDK (Qualcomm NPU/GPU/CPU) — phones and PCs, not datacenter cards.

### 1.2 Hardware-vendor teams

**NVIDIA TensorRT-LLM** is the strongest per-architecture kernel effort in existence, and its [support matrix](https://nvidia.github.io/TensorRT-LLM/reference/support-matrix.html) is the cleanest statement of the field's boundary: **GB200 NVL72, Blackwell, Grace Hopper, Hopper, Ada, Ampere (SM80/SM86)** — and *"If a GPU architecture is not listed, the TensorRT-LLM team does not develop or test the software on the architecture."* No Turing, Volta or Pascal; precision table stops at Ampere. `trtllm-bench` makes published numbers reproducible on supported cards only. **AMD** does the analogue via Quark + ROCm for Instinct (recent TurboQuant 4-bit KV in vLLM, native HIP kernels on RDNA3); **Intel** funds the SYCL backend and Arc work (Oct 2026 double-MXFP4 MoE decode merges); **Qualcomm** ships QNN/Genie/AI Hub with per-SoC compiled graphs. Each tunes its own silicon and stops at the generation it still sells.

### 1.3 Cloud providers

Together, Fireworks, Groq, Cerebras, SambaNova, DeepInfra, Nebius, Modal, Baseten and RunPod all tune per GPU — for *their* fleet, publishing throughput claims, not downloadable per-card builds. Together is the most threatening: [Together Compiler (TKCC)](https://www.together.ai/blog/together-compiler-continual-compilation-for-ai-inference), 2026-11-04, is *"the first truly continual optimization loop"* — **up to 2.6× TPS in under 24 hours**, 1111 TPS on MiniMax M3.1-Flash, and **252× higher experiment throughput** than baseline agentic systems, by keeping engines resident and hot-reloading candidate forward passes instead of restarting vLLM/SGLang/TRT-LLM (start times "tens of minutes"). Fireworks ships FireOptimizer. Groq/Cerebras/SambaNova tune per *chip*, so their work is real but structurally closed. None serve a P40; none publish a card-specific artifact a user can run.

### 1.4 Boutiques and MLPerf contributors

This is where money changes hands. [RightNow AI](https://www.rightnowai.co/blog/kernel-optimization-fine-tuned-models) (read 2026-11-30): *"We tune the model to your target speed, down to the GPU kernel, and deploy it only if it meets that target. Tuning is included."* Baseten: *"We benchmark and tune the serving stack for your model and hardware"*, naming fused kernels. Modular's forward-deployed engineers write custom kernels in the customer's cloud. Independent CUDA contractors advertise **$60–120/hr** ([aitrainer.work](https://aitrainer.work/jobs/micro1/cuda-engineering-expert), single posting). MLPerf Inference v6.0 (2026-04-01) remains the only cross-vendor audited per-accelerator reproducible benchmark — datacenter/edge parts, benchmark's own model list.

### 1.5 Automated tuning, and the Chinese ecosystem

`pytorch/helion` compiles a Python tile DSL to autotuned Triton for NVIDIA and AMD; PyTorch reports an **LLM-guided autotuner matching LFBO-level performance (geomean 1.009×) with ~10× fewer configurations in ~6.7× less wall-clock** ([PyTorch blog](https://pytorch.org/blog/from-minutes-to-seconds-llm-guided-autotuning-for-helion-kernels/)). Triton autotune, TVM/Ansor and vendor compilers cover the same ground — all for *supported* hardware; Triton will not compile sm_61. MNN (Alibaba) and ncnn (Tencent) are mobile/edge engines with per-SoC backends — a different axis. PowerInfer/PowerInfer-2 exploit activation sparsity for single-consumer-GPU and smartphone inference, claiming up to ~11× over llama.cpp.

### 1.6 Two operators already in our exact niche

1. **[s1mply-parad0x1cal/llama-cpp-sm61-optimizations](https://github.com/s1mply-parad0x1cal/llama-cpp-sm61-optimizations)** — MIT, published 2026-12-03, documented at [nocthoughts.com](https://nocthoughts.com/2026/12/03/pascal-sm61-cuda-optimizations-for-llama-cpp.html). Three patches on upstream `llama.cpp` `ee46715` (b12927): native `dp4a` GQA flash attention (`B=1..8`, D∈{128,256}, Q8_0/Q4_0/Q4_1 KV), `lop3.b32` unpackers plus `mul_mat_q_few_dp4a`, and MMQ `lop3` tile unpackers with a `by1` prefetch. Reported **+38.1–38.6% pp2 @ d=16384**, +26.3% pp8 @ 16k, **4.19×–22.67× on 16K `kpool=4` sparse QSA masks**, gated by **0 new spills across 8,304 kernels**, **22,409/22,409 `test-backend-ops`**, bit-exact WikiText-2 PPL, **mean KLD ≤ 1e-6**. It publishes four *reverted* ablations with regression numbers. Tesla P40 is in its supported list, and its v3 doc narrates a *"twin-Tesla-P40 rig"* community re-test that found three defects (`Inkling` Q3_K MoE −6.49%, 16K B=1 QSA −20.86%, Flash-Next IQ2_XS −0.7..−10.1%) which v3 fixed.
2. **[schmared/tesla-p40-wsl2-cuda-llamacpp](https://github.com/schmared/tesla-p40-wsl2-cuda-llamacpp)** — MIT, verified P40-on-WSL2 stack with numbers: Qwen3.6-35B-A3B UD-Q3_K_XL at **51.6 tok/s** with MTP `n-max 2` (baseline 37.9), prefill 982 t/s, 128K context at ~50.5 tok/s for ~1 GB of KV, needle 9/9. It documents the blockers: Teslas are licence-locked to WDDM (MCDM required), **CUDA 13.x cannot target Pascal**, CUDA 12.9 needs a glibc ≥ 2.41 patch, **vLLM's Pascal PR #4409 was closed unmerged**, Triton refuses sm_61.

Interpretation: the *kernel work* on sm_61 is nine days old and MIT, with a gate stricter than most vendors'. The *product* — a per-(model, card) bundle with a stable identity, a ledger, and coverage across many combos — still does not exist for this card.

## 2. Findings

1. **The "engine per card" shape already ships and excludes Pascal.** Strata downloads a per-card engine (hardware table RTX 20–50); FLYX ships per-GPU tuning tables at `sm_80`–`sm_120`. Sources: [Strata](https://github.com/Niko1221/Strata), [FLYX](https://github.com/enwove/flyx). Direct evidence for both; the P40 gap is **inference** from sm_61's absence in both lists. Confidence: high.
2. **NVIDIA's own engine stops at Ampere**, so "tuned by the vendor" is unavailable below sm_80. [Support matrix](https://nvidia.github.io/TensorRT-LLM/reference/support-matrix.html). Direct. High.
3. **The most performance-focused fork documents the P40's gaps and refuses to fix them.** [ik_llama.cpp](https://github.com/ikawrakow/ik_llama.cpp). Direct (quoted refusal; "No model was run this way"). High.
4. **A solo operator published MIT sm_61 patches with a gate at or above our inherited bar, nine days ago.** [repo](https://github.com/s1mply-parad0x1cal/llama-cpp-sm61-optimizations), [writeup](https://nocthoughts.com/2026/12/03/pascal-sm61-cuda-optimizations-for-llama-cpp.html). Direct for artifacts; numbers self-reported, not reproduced. High on existence, medium on magnitudes.
5. **Reproducible P40 end-to-end numbers already exist publicly.** [schmared](https://github.com/schmared/tesla-p40-wsl2-cuda-llamacpp) — 51.6 tok/s, an `n-max` sweep with a speculation-off control, needle 9/9. Direct. High.
6. **Pascal is on a terminal driver/toolchain branch, capping any P40 moat.** [CUDA 13.0 release notes](https://docs.nvidia.com/cuda/archive/13.0.1/cuda-toolkit-release-notes/index.html): *"Architecture support for Maxwell, Pascal, and Volta is considered feature-complete. Offline compilation and library support ... have been removed in CUDA Toolkit 13.0"*; corroborated by the [NVIDIA arch-support blog](https://developer.nvidia.com/blog/navigating-gpu-architecture-support-a-guide-for-nvidia-cuda-developers/). `source_check` retrieved these passages (automated scoring unavailable; read directly). Direct. High.
7. **The incumbent automation threat is agent-driven kernel search at datacenter scale.** Together: 2.6× TPS in <24h, 252× experiment throughput via persistent engines. [TKCC](https://www.together.ai/blog/together-compiler-continual-compilation-for-ai-inference). Direct claim, vendor benchmark. Medium.
8. **Local-inference vendors monetize cloud, not tuning.** LM Studio: Free / Bionic+ $20/mo / Pro $100/mo, and the paid tiers buy US-hosted cloud models and usage; local inference is free. Strata is MIT + donations; FLYX Apache-2.0. [lmstudio.ai/pricing](https://lmstudio.ai/pricing), read 2026-12-12. Direct. High.
9. **People do pay for kernel optimization — as a target-speed service, not a download.** [RightNow AI](https://www.rightnowai.co/blog/kernel-optimization-fine-tuned-models), Baseten dedicated inference, Modular custom models. Direct on the offer, **no public price**. High on offer, low on price.
10. **Independent CUDA kernel work prices ~$60–120/hr.** [aitrainer.work posting](https://aitrainer.work/jobs/micro1/cuda-engineering-expert). Single data point; Upwork returned 403. Low–medium.

## 3. Is this a real market?

**(a) Local-inference software: real users, thin per-seat money.** LM Studio charges $20/$100 per month and gives away the thing we would sell. Strata and FLYX are free. A P40 owner is, by revealed preference, optimizing dollars-per-GB on a **$200–250 used card** ([localaimaster](https://localaimaster.com/blog/tesla-p40-local-llm), [electronics.alibaba](https://electronics.alibaba.com/buyingguides/tesla-p40-guide-for-local-llm-inference-in-2026)) — the least price-tolerant segment in the stack. **Inference:** a paid per-card bundle for the P40 is the hardest possible first sale.

**(b) Hosted inference: real money, wrong shape.** H100-class capacity rents near $6.49/hr (Together, dedicated) to $7.00/hr (Fireworks) per a June 2026 comparison; Baseten's changelog lists H100 from $9.984/hr. None of these buyers want a P40 build; they want their own fleet tuned — precisely what RightNow AI, Baseten, Modular and TKCC sell.

**(c) Services: real money, proven willingness to pay.** The unit is a target-speed guarantee or an engineer-hour: $60–120/hr or a negotiated contract, deliverable is a number that meets a target, tuning included. That maps onto what we produce (measured, gated, per-combo results) far better than a storefront.

**Verdict:** real market, but a services/credibility market rather than a storefront market — and for the P40 specifically close to a donation market. Per-card bundle revenue from P40 owners is unsupported by the price evidence.

## 4. Defensibility

**Coverage speed is a treadmill, not a moat.** FLYX shipped day-0 Qwen4. TKCC claims re-optimization in under 24 hours. llama.cpp absorbs new architectures within days because architecture authors do the work. Nobody does day-0 on a legacy card, but that is worth little alone — the users are few and patient.

**Benchmark credibility is the most durable asset, and it is contestable.** The sm_61 competitor already publishes `22,409/22,409` backend-ops, bit-exact PPL, mean KLD ≤ 1e-6, 0 new spills across 8,304 kernels, and four honest reverted ablations. Our inherited bar (interleaved same-session A/B, cold cards, clock/temp reported, KLD vs fp32) is **comparable, not superior**. The one place we can be strictly better is ceiling discipline: reporting each result as a fraction of the card's *measured* bandwidth (253 GB/s on our P40, not the 346 GB/s spec) makes "how much is left" legible in a way nobody in this list does. That is formatting, copyable in a week.

**Community is slow and winner-take-all.** Strata at ~57.6k stars and FLYX's Discord/WeChat show the shape: one project per niche absorbs the attention. Being second to a nine-day-old MIT repo with the same gate is a bad starting position for a community play.

**"Optimized for a card nobody else tunes" is durable only while the card is numerous, cheap and abandoned.** The P40 satisfies all three today and fails *longevity*: CUDA 13 removed offline compilation, the 580 branch is the last driver, there is no bf16, fp16 runs at 1/64 of fp32. **Inference:** a melting ice cube with a ~2–4 year horizon, shrinking each driver branch. Worse, the moment a card is interesting enough to be worth tuning, an incumbent absorbs it — Strata added V100/MI50/Radeon VII through community reports without touching its supported-hardware table.

**The only compounding asset is the pipeline** — a harness that turns "rent the card, run the gate, publish" into a repeatable operation. That is defensible in a way a patch set is not, because it makes coverage cheap, and coverage is the only axis where a small team beats a funded one. Our ~7 s per iteration on the single-kernel P40 matvec harness is the seed; TKCC's 252× experiment throughput is proof that this is the axis that matters at the top of the market.

**Bottom line:** kernel diffs are not defensible; the gate, the ledger and the pipeline are — and only until someone else builds the same pipeline. On legacy cards, nobody has yet.

## 5. Three positioning strategies and risks

**A. Legacy-card performance authority (P40 → P100 → V100 → T4 → MI50 → A2000).** Own the abandoned tail, one gated per-(model, card) bundle each.
*Works because:* no one's supported-hardware table reaches these cards; ik_llama.cpp explicitly won't; TRT-LLM won't; vLLM's Pascal PR was closed. The sm_61 patches prove speedups are large (+38% at speculation-relevant batch sizes) because the baseline is so bad.
*Risks:* TAM shrinks by construction (driver EOL, CUDA 13). A nine-day-old MIT repo already holds the sm_61 position with a stronger stated gate, so we would argue about who is second. Zero pricing power with $200-card owners. CI hardware costs real money (used cards, cooling, WDDM/MCDM quirks).

**B. The measurement ledger — sell credibility, not speed.** Per-(model, card) bundles whose product is the *number*: cold-card, interleaved, clock/temp reported, KLD vs fp32, expressed as a percentage of measured ceiling. Become the citation forum posts and vendors link to.
*Works because:* the field's numbers are demonstrably weak — Strata's own docs call the protocol a draft and disown prior reports; llama.cpp per-card numbers are anonymous posts; FLYX publishes 4 cards while claiming 16 tables. A rigorous, boring ledger is scarce.
*Risks:* authority is slow to earn, fast to lose on one bad number. Format is copyable — Strata already ships a protocol and `results.json` and could tighten it faster than we build an audience. No direct revenue; monetization is sponsorship, consulting, or being acquired as a credibility asset.

**C. The pipeline as the product.** Treat the P40 as demo, not market: productize "rent card → run harness → publish/verify" and sell coverage to those who need per-card numbers (engine vendors, clouds, boutiques, hardware resellers), including cards we don't own.
*Works because:* it is the only strategy whose asset compounds, aimed at the segment with proven willingness to pay ($60–120/hr, target-speed guarantees, "tuning included"). Our gate makes output sellable as an audit rather than a claim.
*Risks:* direct competition from agent-driven automation at the funded end (TKCC, Helion); if agent search gets cheap on supported cards, the service collapses to "legacy cards only" — strategy A with extra steps. Customers may build in-house. Portability across vendors is a far bigger engineering commitment than one card's kernel work.

**Inference on sequencing:** B and C share one asset (a trustworthy, fast harness); A does not. A is cheapest to start and fastest to a first artifact, but the only one whose value strictly decays. Start with A for the first bundle, and make every artifact double as evidence for B and a test case for C.

## Contradictions

- **Strata's coverage.** A third-party summary says it supports *"all Intel, AMD, Nvidia and Apple"* hardware ([star-history](https://www.star-history.com/niko1221/strata)); Strata's own hardware table lists only RTX 20–50, RX 7700–9070, RX 6800/6900 (experimental), Arc on Linux, Apple Silicon, Strix Halo, DGX Spark, while its community index includes V100, MI50 and Radeon VII. "All hardware" is marketing; Pascal appears genuinely absent. Recorded, not resolved.
- **Whether the sm_61 patches are "P40-tuned".** The repo lists Tesla P40 as supported and its v3 doc discusses P40 defects from a twin-P40 rig, but the Gate 3 microbenchmark tables are measured on `CUDA0` on a stated GTX 1070 FE (GP104). "sm_61-validated with P40 community feedback" is accurate; "P40-validated" overstates it.
- **llama.cpp "per-card benchmarks".** Discussion #15013 reads like a resource but is one user's RTX 3090 on one build. Not an official matrix.
- **LM Studio pricing.** One secondary page says the desktop app is "completely free ... as of September 2026"; LM Studio's own page puts local inference on Free and sells cloud models at $20/$100. The primary page settles it.

## Missing evidence

- **Nexa SDK pricing** — G2 returns 403, the vendor publishes none, and the name collides with four unrelated companies. No price asserted.
- **Any revenue or unit figure** for a per-card tuning product (Strata, FLYX, sm_61). Adoption inferred from stars and community reports only.
- **Whether anyone pays specifically for P40-class optimization** — no listings, job posts or marketplace entries found. Absence of evidence.
- **FLYX's "16 GPUs"** — only 4 cards appear in published tables.
- **Strata's star count** — third-party tracker, not the GitHub API.
- **Contractor rate band** — one posting; Upwork blocked.
- **TKCC's 2.6×/252×** — vendor-reported, not independently reproduced.

## Sources

- **Kept:** [llama-cpp-sm61-optimizations](https://github.com/s1mply-parad0x1cal/llama-cpp-sm61-optimizations) — closest existing competitor; MIT sm_61 patches, gates, negative results, P40 claims.
- **Kept:** [nocthoughts sm_61 writeup, 2026-12-03](https://nocthoughts.com/2026/12/03/pascal-sm61-cuda-optimizations-for-llama-cpp.html) — register/occupancy reasoning and reverted ablations.
- **Kept:** [tesla-p40-wsl2-cuda-llamacpp](https://github.com/schmared/tesla-p40-wsl2-cuda-llamacpp) — reproducible P40 numbers plus hard blockers (MCDM, CUDA 13, glibc, vLLM PR closed).
- **Kept:** [ik_llama.cpp pascal-volta.md](https://github.com/ikawrakow/ik_llama.cpp/blob/main/docs/pascal-volta.md) — best public per-(card, model-family, KV-type) capability map, plus explicit refusal.
- **Kept:** [Strata](https://github.com/Niko1221/Strata) — per-card-download product, packs, protocol, stated weaknesses.
- **Kept:** [FLYX](https://github.com/enwove/flyx) — "tuning tables for 16 NVIDIA GPUs", per-card numbers, KL gate, day-0 Qwen4.
- **Kept:** [TensorRT-LLM support matrix](https://nvidia.github.io/TensorRT-LLM/reference/support-matrix.html) — authoritative stop at Ampere.
- **Kept:** [Together Compiler, 2026-11-04](https://www.together.ai/blog/together-compiler-continual-compilation-for-ai-inference) — the automation threat, with numbers.
- **Kept:** [CUDA 13.0 release notes](https://docs.nvidia.com/cuda/archive/13.0.1/cuda-toolkit-release-notes/index.html) + [NVIDIA arch-support blog](https://developer.nvidia.com/blog/navigating-gpu-architecture-support-a-guide-for-nvidia-cuda-developers/) — Pascal feature-complete, offline compilation removed.
- **Kept:** [LM Studio pricing](https://lmstudio.ai/pricing) — the only hard local-inference price points and what they buy.
- **Kept:** [RightNow AI comparison, 2026-11-30](https://www.rightnowai.co/blog/kernel-optimization-fine-tuned-models) — what boutiques sell, provider by provider.
- **Kept:** [llama.cpp Discussion #15013](https://github.com/ggml-org/llama.cpp/discussions/15013) — example of community-only per-card numbers.
- **Kept:** [Helion LLM-guided autotuning](https://pytorch.org/blog/from-minutes-to-seconds-llm-guided-autotuning-for-helion-kernels/) — open automated-tuning frontier and its cost curve.
- **Rejected:** star-history Strata page (third-party, contradicts repo); Upwork/G2 (403); "Nexa" name collisions; llamaperf/deploybase/local-llm.net SEO aggregators (no claim rests on them); MLPerf secondary explainers (superseded by MLCommons).

## Next steps

1. **Reproduce the sm_61 competitor's headline number on a P40** (pp2 @ d=16384, +38%) before claiming an advantage. If it holds, the argument must be coverage/pipeline, not speed — decide that before writing positioning copy.
2. **Read `COMMUNITY_FEEDBACK.md` and `AGENTS.md` in that repo** — an agent-adoption prompt suggests they are automating the same pipeline; learn how far along.
3. **Time one full (rent → gate → publish) cycle on a second card.** If a combo costs more than a few hours, strategy C is not viable and the plan stops at B.
4. **Ask two P40 owners what they would pay** (r/LocalLLaMA, Strata and FLYX Discords). The price evidence predicts "nothing"; one conversation is cheaper than a storefront.
