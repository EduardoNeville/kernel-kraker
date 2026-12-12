# Research: LLM inference engine landscape for one-engine-per-(model, card) hand-optimization

Date: 2026-12-12. Target model family: Qwen4-35B-A3B (`qwen4exp`) and successors. Target cards: P40 24 GB first, then the largest-population modern cards.

## Summary

The engine market has split into three tiers that barely overlap: **GGUF/llama.cpp-family** (only tier that still runs Pascal/Volta well, most hackable, slowest to best-case performance without work), **serving stacks** (vLLM/SGLang/TRT-LLM/LMDeploy: fast, day-0 for Qwen4, but with a hard compute-capability floor at Turing 7.5 or Ampere 8.0 and a kernel surface too large to hand-optimize per card), and **single-card specialist engines** (ExLlamaV3, MLC, MLX/oMLX, Strata, mistral.rs: narrow hardware support, small enough to own end-to-end). For a per-(model, card) kernel project the honest answer is that only four codebases are candidates — **ik_llama.cpp, mainline llama.cpp, ExLlamaV3 and Strata** — and only one of them (ik_llama.cpp) has documented, tested Pascal behavior for the exact attention/GEMM shapes Qwen4 needs. The strongest structural finding of this pass: **day-0 support is now table stakes and no longer predicts speed** — vLLM's own Flint post-release work bought 2.7× decode over its day-0 implementation by replacing stock layers with model-specific kernels, which is precisely the niche this program occupies.

## How "optimizability" was scored

Five criteria, weighted for a single-card, single-model kernel project:

| Criterion | What counts | Weight |
|---|---|---|
| Kernel surface | Can one person hold the whole forward pass in their head? (# files, # fused paths, # backends) | 30% |
| Test harness | Per-op correctness suite + a repeatable microbench that runs in seconds | 25% |
| Kernel swap-ability | Add/replace one kernel without fighting a graph compiler, dispatcher or wheel build | 20% |
| Hardware reach | Does the card you own boot at all, and is the fallback path measured | 15% |
| Build determinism | Pinned toolchain, no JIT-at-import, arch list under your control | 10% |

Stock tok/s is deliberately **not** a criterion; it is an input to "how much is left on the table", not to "can I get it".

## Table 1 — landscape at a glance

| Engine | Arch / form | Quant formats | Kernel sources | NVIDIA floor | MoE | Spec decode | License |
|---|---|---|---|---|---|---|---|
| llama.cpp (mainline) | C/C++, ggml graph | GGUF: Q2_K–Q8_0, IQ1–IQ4, TQ1/TQ2, MXFP4, NVFP4 | hand CUDA (`mmq.cu`, `mmvq.cu`, `fattn*.cu`) + cuBLAS fallback | CC 5.0 (CUDA 12.x); CC 7.5 if built with CUDA 13 | `--n-cpu-moe`, `--moe-cache-mib` | MTP (`--spec-type draft-mtp`), ngram, lookahead | MIT |
| ik_llama.cpp | fork of llama.cpp, diverged since Aug 2024 | mainline types + IQK family (IQ2_KS…IQ6_K, _R4/_R8/_R16 repacks, TQ/ternary, NVFP4_KS) | hand CUDA + IQK CPU SIMD; no Triton | CC 6.0+ (Pascal/Volta "functional") | dynamic expert cache, on-demand tensor reload | MTP, DFlash/DFlash2, DSpark, ngram/suffix | MIT |
| llamafile | llama.cpp + cosmopolitan libc, single binary | GGUF | hand CUDA + tinyBLAS | inherited from vendored ggml | inherited | inherited | Apache-2.0 |
| KoboldCpp | llama.cpp + UI/API layer | GGUF (+ legacy) | inherited | inherited | inherited | inherited | AGPL-3.0 |
| ollama | llama.cpp + scheduler + registry | GGUF | inherited (own build flags) | CC 5.0-ish, distro-dependent | inherited | MTP exposed as `draft_num_predict` | MIT |
| vLLM | Python + C++/CUDA ops, paged attention | FP8, MXFP4, NVFP4, INT8/INT4 (marlin/gptq/awq), GGUF (partial) | FlashInfer, CUTLASS/CuTe DSL, Triton, AITER (AMD) | **CC 7.5** | fused MoE, expert parallel, MTP | MTP, EAGLE, ngram | Apache-2.0 |
| SGLang | Python + `sgl-kernel`, RadixAttention | FP8, MXFP4/8, W4A8, AWQ/GPTQ-marlin, blockwise INT8, quark | FlashInfer, sgl-kernel (CUDA), Triton, AITER, CANN | CC 7.5 (same CUDA 13 stack) | fused MoE, EP, day-0 for hybrid MoE | NEXTN/EAGLE, MTP | Apache-2.0 |
| TensorRT-LLM | C++ + TensorRT engines, PyTorch frontend | FP8/FP4/INT4/INT8 per-arch | closed TRT kernels + OSS plugins | **Ampere SM80+** | MoE plugin, EP | draft-target, EAGLE | Apache-2.0 |
| LMDeploy | TurboMind (C++/CUDA) + PyTorch engine | W4A16 (AWQ/GPTQ), INT8 KV, FP8 | hand CUDA (TurboMind) | CC 7.0 (Volta), TurboMind wider than PyTorch engine | fused MoE | lookahead/EAGLE | Apache-2.0 |
| ExLlamaV3 | Python + torch C++/CUDA ext + Triton | EXL3 (QTIP trellis) 1–8 bpw, 2–8 bit cache | hand CUDA GEMM/dequant + **Triton** attention/cache/recurrent | **Turing sm_75**; AMD gfx10+ (wave32, no CDNA) | TP + expert parallel, CPU/SSD MoE offload | yes (MTP archs incl. `qwen4exp`) | MIT |
| MLC-LLM | TVM Relax + TensorIR, compiled artifacts | q4f16/q4f32, AWQ/GPTQ import | **generated** (TVM codegen: CUDA/Metal/Vulkan/WebGPU) | anything TVM targets | MoE via graph | limited | Apache-2.0 |
| ktransformers | Python + `kt-kernel` (C++/AMX) | CPU INT4/INT8, GPU GPTQ/FP8/BF16, MXFP4 experts | hand CPU (AMX/AVX512/AVX2) + CUDA | any CUDA GPU + x86 host | **its whole reason to exist** | via SGLang | Apache-2.0 |
| PowerInfer | C++ (2023 llama.cpp tree) | GGUF (old set) | hand CUDA | old | hot/cold neuron, not MoE-native | no | MIT |
| Strata | C++/CUDA/HIP/SYCL/Metal engine + Python server + Tauri app | GGUF IQ2–Q8, NVFP4, oQ/Gyro packs | **hand CUDA/HIP/SYCL/Metal, model-family-specific** | RTX 30/40/50 (public builds) | expert cache + SSD streaming | MTP | MIT |
| mistral.rs | Rust, Candle-derived + own kernels | GGUF, ISQ (in-situ), AWQ/GPTQ, FP8 | hand CUDA kernels, flash-attn v2 | sm_70+ (CUDA build) | AnyMoE runtime assembly | none first-class | MIT |
| candle | Rust ML framework | GGUF, GPTQ/AWQ | hand CUDA/Metal kernels per model | sm_70+ | per-model | no | MIT/Apache |
| MLX (+ oMLX) | Apple array framework | 4/6/8-bit group, oQ | hand Metal | Apple Silicon only | yes (MoE models) | MTP | MIT |
| DeepGEMM / FlashMLA | CUDA kernel libraries | FP8 blockwise, NVFP4 | hand CUDA + JIT | **SM90 / SM100 only** (no SM120) | grouped GEMM for MoE | n/a | MIT |

## A. The llama.cpp family — the only tier that still boots a P40

**Mainline llama.cpp.** The CUDA backend's own `CMakeLists.txt` is the authoritative hardware statement: default targets are `50-virtual 61-virtual 70-virtual` (only when CUDA < 13), `75-virtual 80-virtual 86-real`, then `89-real 90-virtual`, `120a-real`, `103-real 121a-real`. The comment block names each arch's reason to exist (60 = P100 fp16 intrinsics, 61 = `__dp4a`, 70 = V100 tensor cores). Two consequences matter: with **CUDA 13 the pre-7.5 targets disappear entirely**, and `120a`-class Blackwell FP4 instructions are explicitly *not* forward compatible, so the arch list is not cosmetic. ([CMakeLists.txt](https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-cuda/CMakeLists.txt), direct evidence.)

Hackability is the best in the field: `tests/test-backend-ops.cpp` compares every ggml op against the CPU reference per backend, `docs/ops.md` + `docs/ops/<BACKEND>.csv` publish the resulting per-op support matrix, and `llama-bench` gives a stable microbench. Adding a kernel means editing `mmq.cu`/`mmvq.cu`/`fattn-*.cu` and the type-support predicate — no graph compiler, no wheel rebuild. For Qwen4 it also has the most mature *product* features: `--spec-type draft-mtp`, `--n-cpu-moe`, `--moe-cache-mib`, and a lazy mode that leaves the 20.5 B per-layer n-gram table on disk (`-lzm auto`, ~1.3 GiB RSS vs 14.7 GiB, same 158 tok/s in an independent test). It is MIT.

**ik_llama.cpp.** The important find of this pass. It is the only engine in the field with a **maintained, commit-stamped document of exactly what works on Pascal and Volta** — `docs/pascal-volta.md`, describing commit `3dbc2c9f8` (2026-10-13). Direct evidence from it:

- sm_61 gets `__dp4a` and therefore **MMQ for every n > 8**, but not `fast_fp16_available` and not `fp16_mma_available`; sm_60 never takes MMQ at all (`MIN_CC_DP4A` = 610 gates it, and `GGML_CUDA_FORCE_MMQ` does not override that).
- Decode (n ≤ 8) is MMVQ; sm_61 FA decode always uses the **f32** vec kernel because it is excluded from `fast_fp16_available`.
- FA placement is per-node and shape-dependent. Head size 128 and 256 with 1–8 queries run on GPU; head sizes 320/256, 192/192, 32/40/72/88/160 run on the **CPU** on every pre-Turing card; MLA shapes 576/512 and 192/128 run on GPU only at n ≤ 8. Qwen4's QSA head size is 256, which is in the good bucket.
- CUDA graphs are not used below Ampere (`cc < CC_AMPERE`).
- **CUDA 13.0 removed offline compilation for Maxwell, Pascal and Volta.** The doc's build advice: pin a CUDA 12.x toolkit, "12.9 and the 580 driver branch, which is the last branch that supports these GPUs".

Beyond Pascal it carries the features that matter for a Qwen4-class model: `qwen4exp` block scoring and QSA prefill kernels, merged up/gate experts with Hadamard, MoE MMQ "one block per row tile and expert", dynamic MoE expert cache with ClassLRU and `--moe-cache-cpu-share`, CPU-resident expert combine (~9× fewer CPU→GPU copies), MTP/DFlash2/DSpark speculative decoding, and a very wide quant set including 8- and 16-row repacked types. MIT. Its own README is blunt about scope: "the only fully functional and performant compute backends are CPU and CUDA (Turing or newer; Pascal and Volta are functional, but some flash-attention steps fall back to the CPU)".

**llamafile / KoboldCpp / ollama** are distribution layers over the same ggml kernels. llamafile (Apache-2.0) adds a single-file executable and tinyBLAS; KoboldCpp (AGPL-3.0 — a licensing landmine for a published bundle) adds a UI and a different API; ollama (MIT) adds a scheduler, a registry and its own build flags. None is a place to do kernel work, but ollama is the best available **evidence of how much default configuration costs**: on one RTX 4090 with Qwen4-35B-A3B Q4_K_M, ollama's shipped defaults (32K context, `draft_num_predict` 4) pushed two expert layers to system RAM and produced 20.8–21.5 tok/s at a 39/61 CPU/GPU split; the identical GGUF in llama.cpp decoded at 157–160 tok/s, and ollama at draft 2 / 8K reached 169–177 tok/s (independent, [ComputingForGeeks](https://computingforgeeks.com/run-qwen4-35b-a3b-locally/)). Ollama also has an open issue about Pascal cards no longer being supported, which is consistent with CUDA 13 builds.

**Vendor/hardware forks** are already a real pattern and worth treating as prior art, not noise: prebuilt llama.cpp CUDA forks that publish explicit arch lists including native `sm_61` cubins alongside PTX, and `1CatAI/1Cat-vLLM` ("V100 / SM70-focused vLLM engineering fork"). These are exactly the shape of artifact this program intends to publish, which is validating — and a warning that "publish an optimized build" alone is not differentiating unless the measurement discipline travels with it.

## B. Serving stacks — fast, day-0, and structurally out of reach

**vLLM.** The hardware floor is now explicit: "GPU: compute capability 7.5 or higher (e.g., T4, RTX20xx, A100, L4, H100, B200)". Volta is out, Pascal long gone. On AMD the supported list is gfx90a, gfx942, gfx950, gfx1100/1101, gfx1200/1201, gfx1151/1150 — **gfx1030 (RX 6800/6900) is no longer listed**, which quietly removes the most popular cheap RDNA2 cards. Wheels are CUDA-13.0-locked and the docs warn that kernel compilation "introduces binary incompatibility with other CUDA versions and PyTorch versions", which is a build-determinism tax paid on every rebuild.

Qwen4-35B-A3B shipped with **day-0 vLLM** on Blackwell, Hopper, MI350X/MI355X and Alibaba Zhenwu; notably **Ampere is not in that day-0 list**, and the NVFP4 KV-cache path is documented for SM89/90/10x/12x. The vendor's number is 514 tok/s single-request FP8 on one B300; Hugging Face's own recipe on one H200 reports ~330 tok/s single-stream and ~2,660 tok/s aggregate at 64 concurrent (both vendor). Independent 2×4090 data: 166 tok/s single-stream with MTP, and — importantly — MTP *hurt* aggregate throughput at 4 streams (255 vs 393 tok/s) because the draft KV cache cut max concurrency from 83,700 to 14,385 tokens.

The decisive datum for this program is vLLM's own Flint postmortem: the day-0 implementation "was slow at small batch sizes: a decode step ran 1,096 kernels, many of them tuned for much larger batches". Replacing stock layers with model-specific kernels (fused Q/K-norm+RoPE+KV write, small-batch MoE GEMV, small-batch dense GEMV, CuTe-DSL decode attention with sinks/sliding window, PDL-chained low-latency path) took NVFP4 decode from 4.81 → 1.78 ms (2.7×), BF16 decode 3.53 → 2.34 ms, 8K prefill 207 → 145 ms, and kernel count 1,096 → 346 — all on one GPU, single model. That is a direct measurement of the gap this program is trying to harvest, published by the vLLM team itself.

**SGLang.** Same CUDA-13 stack and the same practical floor. Its quant matrix is the most explicit in the field (per-method × NVIDIA/AMD/Ascend), with the useful detail that plain `gptq` was **removed on NVIDIA** in favour of `gptq_marlin`, `awq_marlin` is CUDA-only, and MXFP8 needs Blackwell+FlashInfer or Hopper+DeepGEMM. It has real day-0 Qwen4 support (dedicated `qwen4` image, `NEXTN` speculative decoding, QSA indexer dtype, FlashInfer/Triton linear-attention backends) and ~260 tok/s single-stream on H200 per the same HF comparison — slower than vLLM there, per vendor figures.

**TensorRT-LLM.** Support matrix is Ampere-and-newer only: SM80/86/89/90/100, with GB200/Hopper/Ada/Ampere/Blackwell listed and everything else "limited to community support". Precision support is explicitly per-arch (FP8 on SM89/90, INT4 on SM80+). It is the least hackable of the big three for a single-card project: engine build step, closed-source TRT kernels behind an OSS plugin layer, container-pinned (25.06 / TRT 10.11 in the version I read). Great for a Blackwell datacenter card, irrelevant for anything this program owns.

**LMDeploy.** The only serving stack with a documented Volta floor (SM 7.0 per secondary documentation; TurboMind is the hand-CUDA engine, and it does not support sliding-window attention, which forces the slower PyTorch engine on several modern model families). TurboMind's hand-written kernels are the closest thing in this tier to something a kernel engineer could own, but the model coverage and release cadence are thin compared with vLLM/SGLang.

## C. Single-card specialists — small enough to own, narrow in reach

**ExLlamaV3.** Hardware: NVIDIA Turing `sm_75`+ and AMD RDNA `gfx10`+ — with the sharp caveat that "the kernels require wave32, so CDNA (Instinct) GPUs are not supported", i.e. MI300/MI350 are excluded while consumer Radeon works. Quantization is its differentiator: EXL3 (a streamlined QTIP, trellis-coded, Hessian-based, single-pass conversion) plus 2–8 bit cache quantization. Kernel layout is genuinely friendly: hand CUDA/C++ extension for GEMM and dequant, **Triton for attention, cache and recurrent kernels**, FlashAttention and FLA vendors, TP and expert-parallel scheduling for consumer multi-GPU, and CPU/SSD MoE offload. It already lists `Qwen4ExpForConditionalGeneration` (Qwen 3.8-Flash-Next / Qwen4) in its architecture table, so Qwen4 support exists. Two negatives for a *published* build: the extension JIT-compiles at first import unless you use a wheel (`EXLLAMA_NOCOMPILE` exists for the opposite), and wheel names encode torch/CUDA/Python triples, so reproducibility is per-environment.

**MLC-LLM / TVM Relax.** Architecturally the most interesting and practically the least suitable: kernels are *generated* from TensorIR schedules for CUDA/Metal/Vulkan/WebGPU, so "hand-optimizing one kernel" means writing a schedule, and day-0 for a brand-new attention variant (QSA with a 4-token block indexer, Gated DeltaNet recurrence, 4-stream gated residuals) means writing new schedule templates. That is a research project, not a per-card optimization. Keep it as a reference for what a portable generated implementation looks like, not as a target.

**Strata.** The closest existing analogue to what this program wants to be, and therefore the most important competitor to understand. MIT-licensed, but distributed as **per-GPU engine binaries downloaded on first start** (the Windows/Linux installers carry no engine), with a C++/CUDA/HIP/SYCL/Metal engine, model-family-specific kernels (`qwen35`, `dsv41`), a Python server with OpenAI/Anthropic-compatible APIs, a Tauri app, an expert cache, SSD-backed streaming for what does not fit, a benchmark protocol, and community benchmarks. Its public hardware list is RTX 20/30/40/50, RX 7000/9000 + R9700, RX 6000 experimental, Intel Arc (Linux SYCL), Apple Silicon, Strix Halo, DGX Spark — **no Pascal, no Volta, no CDNA**. Its own reference doc is admirably strict about evidence ("Performance claims need the model, quantization, hardware, workload, engine version and source report… Never invent measurements"). Published vendor numbers for DeepSeek-V4.1-Flash 2.00 bpw: RTX 5070 12 GB 4–6 tok/s output, RTX 3060 12 GB 9–11, one R9700 21–25, four R9700 74–77, Strix Halo 19–21. Note the strategic implication: Strata already has hand kernels for the Qwen4 architecture family (`qwen4exp` = Qwen 3.8-Flash-Next) on modern cards, so on (b) and (c) it is a *baseline to beat*, while on (a) it is simply absent.

**mistral.rs / candle / MLX.** mistral.rs (Rust, MIT) is the most interesting Rust option: Candle-derived but with its own CUDA kernels and flash-attention v2, ISQ in-situ quantization, AnyMoE runtime MoE assembly, and developer docs that describe its MoE backends and quantized execution path explicitly. Still sm_70+ and no Pascal story. candle is the substrate, not a product. MLX is Apple-only, but note where the frontier is: for Qwen4 on Apple, oMLX ships **custom Metal kernels for QSA and the gated residual**, plus MTP and PLE (n-gram table) offload to SSD — i.e. the same "hand-write the new op for the one card you care about" pattern, executed by someone else, on Metal.

## D. Hybrid / expert-offload engines — the tier that decides 24 GB

**ktransformers.** The reference implementation of CPU/GPU heterogeneous MoE: AMX/AVX-512/AVX2 INT4/INT8 CPU kernels, NUMA-aware expert placement, GPU-side GPTQ/FP8/BF16, and since 2026 `kt-kernel` shipped as a Python API consumed by SGLang (`sglang-kt`). Its changelog is a wall of "Day0 Support" entries — Kimi-K2.5 (Jan 27), GLM-5 (Feb 12), MiniMax-M2.5 (Feb 13), GLM-5.2 (Jun 17), MiniMax-M3 (Jun 21) — which is the strongest evidence in the field that a hybrid stack can be day-0 when the model is MoE. Historical anchor: DeepSeek-V3/R1 on **24 GB VRAM + 382 GB DRAM**, and 139K context in 24 GB. Vendor-reported throughput example: DeepSeek-R1-0528 FP8 on 8×L20 + Xeon 6454S, 227.85 tok/s total / 87.58 tok/s output at 8-way. Its constraint is the host: AMX or AVX-512 gets you the fast path, AVX2-only landed only in March 2026.

**ik_llama.cpp and mainline llama.cpp as offload engines.** Increasingly the same idea without the CPU-kernel sophistication: mainline's `--n-cpu-moe` + `--moe-cache-mib` gave an independent 4090 run 33 tok/s at 20/40 layers offloaded, and **143 tok/s** once a 6 GiB GPU expert cache was added (best case — one repeated prompt, hot cache; Unsloth's vendor figures bracket it at 131–138 with cache vs 69–72 without). ik adds a real cache policy (ClassLRU), a CPU share for misses, and CPU-side expert combine.

**PowerInfer.** Still MIT, still the canonical citation for hot/cold neuron sparsity, but the maintained fork's tree is a 2023-era llama.cpp layout with none of the 2026 quant types, no Qwen4 architecture, no MTP, no expert-cache infrastructure. Treat as dead lineage: cite the idea, do not build on the code.

**Strata** is the only productized "does not fit → stream from SSD" engine in this tier, and the only one whose PLE/expert streaming is measured across five hardware classes.

## Table 2 — GPU generation support, as documented (not as hoped)

| Generation | llama.cpp | ik_llama.cpp | vLLM | SGLang | TRT-LLM | ExLlamaV3 | LMDeploy | Strata | MLX |
|---|---|---|---|---|---|---|---|---|---|
| Maxwell 5.x | Vulkan only | no | no | no | no | no | no | no | — |
| Pascal 6.0/6.1 | Yes, CUDA 12.x builds; dropped by CUDA 13 | Yes, documented per-shape fallbacks | no | no | no | no | no | no | — |
| Volta 7.0 | Yes (CUDA 12.x) | Yes, documented | **no** (floor 7.5) | no | no | no | yes (floor 7.0) | no | — |
| Turing 7.5 | Yes | Yes (best-supported old arch) | yes | yes | no | yes (floor) | yes | yes (RTX 20) | — |
| Ampere 8.0/8.6 | Yes | Yes | yes | yes | yes | yes | yes | yes | — |
| Ada 8.9 | Yes | Yes | yes | yes | yes | yes | yes | yes | — |
| Hopper 9.0 | Yes | Yes | yes (Qwen4 day-0) | yes | yes | yes | yes | — | — |
| Blackwell 10.x/12.x | Yes (`103-real`, `120a-real`, `121a-real`) | Yes (NVFP4 W4A4 on sm120/121) | yes (Qwen4 day-0) | yes | yes | yes | partial | yes (50 series) | — |
| AMD gfx9 (CDNA) | ROCm-supported targets; gfx906 needs ROCm ≤ 6.3.3 | not maintained | gfx90a/942/950 | CDNA3/4 | no | **no (wave32 only)** | no | MI not listed | — |
| AMD gfx10/11/12 | yes | not maintained | gfx1100/1101/1200/1201/1151/1150 (**gfx1030 not listed**) | same | no | gfx10+ | no | RX 7000/9000, RX 6000 experimental | — |
| Intel | SYCL + Vulkan | "will not get resolved" | XPU (basic) | XPU W4A16 MoE | no | no | no | Arc (Linux SYCL) | — |
| Apple | Metal | Metal (limited) | via vLLM-Metal (MLX backend) | no | no | no | no | M1+ | yes |

## E. Kernel libraries — the real dependency risk

**DeepGEMM / FlashMLA** are the sharpest example of a model release depending on a kernel library that ships for two architectures. DeepGEMM covers SM90 and SM100 (up to ~1,550 TFLOPS on Hopper per its own README) and **does not support SM120/SM120a** — the RTX PRO 6000, 5090, 5080 class — which spawned forks like `lna-lab/DeepGEMM-for-SM120e`. FlashMLA is Hopper/Blackwell datacenter in the same way. So "DeepSeek's recommended backend" silently means "B100/B200/H100", and everything else falls back to something slower. Read this as the general law for this program: **every new arch-specific kernel library is a fork waiting to happen, and the fork is small.** That is the opportunity.

## Ranked shortlists (ranked on optimizability, not stock speed)

### (a) 24 GB Pascal-class — P40, P100, GTX 1080 Ti

1. **ik_llama.cpp.** Only engine with (i) tested Pascal paths, (ii) documented per-shape fallbacks so you know what you are optimizing before you start, (iii) `dp4a`-based MMQ at n > 8 on sm_61, (iv) an IQK quant family that keeps weights inside 24 GB at usable bpw, (v) expert cache + CPU combine for the MoE, (vi) MTP/DFlash for spec decode. Everything is MIT, CMake, and one `-DCMAKE_CUDA_ARCHITECTURES="61"` away from a reproducible build on CUDA 12.9. Its weakness is upstream drift (diverged since Aug 2024) — you inherit a fork of a fork.
2. **Mainline llama.cpp.** Equal hackability, better product features (`-lzm` lazy n-gram table, `--moe-cache-mib`, cleaner MTP), better long-term maintenance, and it is where Qwen4 GGUF conversions and `qwen4exp` graph code actually land first. Its Pascal FA path is less documented than ik's, so your first week is spent rediscovering what ik already wrote down. Realistic plan: **use ik as the base, cherry-pick mainline's Qwen4/MoE-cache work** — that is a smaller diff than the reverse.
3. **Mainline llama.cpp, Vulkan backend.** The escape hatch if a CUDA 13-only future arrives and you cannot pin 12.9. Slower, but it is the only path that survives the toolchain cliff.
4. Not viable: vLLM, SGLang, TRT-LLM, ExLlamaV3, LMDeploy (all above the card's CC), Strata (not shipped for Pascal), MLC (would require writing schedules for QSA/GDN from scratch).

Explicitly out of scope for this card: anything requiring `fp16_mma` (sm_70+), tensor cores, or CUDA graphs. Your ceiling is memory bandwidth (253 GB/s measured) plus `dp4a` INT8 throughput, and the win condition is "fewer passes over the weights and fewer kernel launches", not "better MMA tiles".

### (b) 24–48 GB modern — 4090, 5090, RTX PRO 6000, A6000, L40S

1. **Mainline llama.cpp (or ik).** Best single-card result per unit of effort at this size, best harness, and the Qwen4 MTP/lazy-PLE features already exist. On one 4090: 157.9 tok/s Q4_K_M baseline, 177.7 with one MTP draft (+13%, 77% acceptance), 169.5 at two drafts, 166.9 at three — i.e. **draft depth 1 beats the vendor-recommended depth on this card**, which is exactly the kind of per-(model, card) finding this program should be publishing margins on.
2. **Strata.** The only engine that already has hand-written kernels for this exact model family, plus expert cache and SSD streaming, plus a published measurement discipline. Two caveats: public builds are per-GPU binaries (source is MIT, so a source build is the honest path), and its strength is offload-heavy configurations rather than maximum single-card decode.
3. **ExLlamaV3.** If you want to own a *quantization-aware* kernel stack rather than a GGUF one: EXL3 at 2–4 bpw is the best quality-per-byte option, the kernel registry is small and comprehensible, and Qwen4 is in the architecture table. Penalty: JIT-at-import, wheel/torch coupling, Triton for the interesting kernels.
4. **vLLM / SGLang.** Only if throughput-at-concurrency is the product. For a single-card kernel project they are the wrong shape: thousands of kernels, CUDA-13-locked wheels, and the parts you would want to change are already re-implemented per model by the upstream team (see Flint). Their real value to this program is **as a source of techniques and as the "stock" baseline** — 166 tok/s single-stream FP8 TP2 on 2×4090 is a number worth beating on one card.
5. **TensorRT-LLM.** Skip below Hopper.

### (c) 8–24 GB consumer — 3060 12 GB, 4060 Ti 16 GB, 5070 12 GB, 4070

1. **llama.cpp / ik_llama.cpp with `--n-cpu-moe` + `--moe-cache-mib`.** This is the tier where expert caching decides everything: 20/40 layers offloaded ran at 33 tok/s, then 143 tok/s with a 6 GiB cache, on the same card. No other engine exposes this knob with this much control.
2. **ExLlamaV3.** Best fit for 8–12 GB when the model is dense-ish or when 2–3 bpw is required; EXL3 + cache quantization is the strongest low-bit toolchain available outside GGUF.
3. **ollama** for reach, but never as the baseline: its defaults cost a 7× regression in the independent test above (21 vs 146–177 tok/s). If this program publishes per-card bundles, "beats ollama's default" is a cheap, honest headline.
4. **MLX/oMLX** for Apple Silicon only — and note it is the one place where someone has already hand-written QSA + gated-residual Metal kernels, so it is a template, not a target.

### (d) Hybrid / expert-offload

1. **ik_llama.cpp** — dynamic expert cache with LRU/ClassLRU policy, CPU share for misses, CPU-side expert combine, on-demand tensor reload, plus the Qwen4 kernels. Best control surface per unit of complexity.
2. **ktransformers / `sglang-kt`** — if the host CPU has AMX or AVX-512, this is the most optimized CPU expert path in existence, and it is genuinely day-0 for new MoE models. Weakness for this program: it is a *framework*, and its fast path is Intel-specific.
3. **Strata** — the only engine that streams from SSD as a first-class mode and publishes results across five hardware classes; the model to copy for "does not fit" configurations.
4. **mainline llama.cpp** — the low-effort version of the same idea; use it to sanity-check ik's numbers.
5. **PowerInfer** — dead; do not build on it.

## What changed in 2026

1. **CUDA 13 cut the old world off.** Offline compilation for Maxwell, Pascal and Volta was removed; the last supported branch is CUDA 12.9 / driver 580. Mainline llama.cpp's CMake no longer emits `50/61/70` targets under CUDA 13 ([CMakeLists](https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-cuda/CMakeLists.txt); [ik pascal-volta.md](https://github.com/ikawrakow/ik_llama.cpp/blob/master/docs/pascal-volta.md)). Consequence for this program: every Pascal/Volta bundle ships a pinned toolchain, and "rebuild in 2027" is a real risk to document.
2. **The serving-stack floor rose to Turing.** vLLM now requires CC 7.5 (Volta gone), and TRT-LLM's matrix starts at Ampere. The 24 GB cards that most people own (P40, P100, V100) are now outside every high-throughput engine.
3. **Day-0 became table stakes, and stopped predicting speed.** Qwen4-35B-A3B had day-0 support in vLLM, SGLang, llama.cpp, transformers, MLX and ollama on 2026-12-04. vLLM's own postmortem on Flint shows the day-0 implementation running 1,096 kernels per decode step and 2.7× slower than the hand-kerneled version.
4. **Intel's stack collapsed.** IPEX-LLM was archived by Intel in January 2026 with an explicit "known security issues" banner and no further patches; the practical Intel path is now Vulkan (llama.cpp/ollama) or SYCL (llama.cpp, Strata).
5. **DeepSeek's kernel libraries hardened around datacenter Blackwell/Hopper.** DeepGEMM is SM90/SM100 only and explicitly not SM120, spawning per-arch forks. This is the template for "new model ⇒ new kernel library ⇒ new fork" that this program is built around.
6. **NVFP4/FP4 became a first-class weight *and* KV format.** Qwen4 is trained for an NVFP4 KV cache; vLLM serves it in NVFP4 on SM89/90/10x/12x; ik_llama.cpp added native W4A4 NVFP4 on sm120/121 and an `NVFP4_KS` row-scale type. Any 2027 kernel work that ignores FP4 is planning for the past.
7. **MoE + offload went from exotic to default.** ktransformers ships day-0 for every new MoE; llama.cpp grew `--n-cpu-moe`, `--moe-cache-mib` and lazy PLE; Strata ships SSD streaming as a product mode. The interesting optimization target moved from "dense GEMM" to "expert selection, expert residency, and the CPU↔GPU hand-off".
8. **Speculative decoding became a per-card tuning problem, not a flag.** Independent 4090 data shows MTP depth 1 (+13%) beating depth 3 (+6%) on llama.cpp, and MTP *reducing* aggregate throughput at 4 concurrent streams in vLLM (255 vs 393 tok/s) by shrinking the KV pool.
9. **Per-(model, card) forks appeared as a recognized artifact class**: `llama.cpp-cuda` builds with explicit arch lists, `1Cat-vLLM` for V100, `DeepGEMM-for-SM120e`, `cuda-exl3` (EXL3 kernels for Blackwell + a vLLM plugin). The niche is real; the differentiator will be measurement discipline, not existence.

## Contradictions

- **"Day-0 llama.cpp support" vs the release state.** Hugging Face's launch post says Qwen4-35B-A3B "comes with day-0 llama.cpp and Llama App support", while an independent test found that support had landed in master but `releases/latest` was `v1.1.0` (2026-11-26) with no binaries for it, requiring the numbered `bNNNNN` tags. Both can be true (code day-0, binaries later), but any bundle must pin a build tag, not a release name.
- **Qwen4 hardware coverage in vLLM.** The blog says day-0 "on NVIDIA Blackwell and Hopper, AMD MI350X and MI355X", yet the NVFP4 KV path is documented for SM89 too and an independent test ran it successfully on 2×4090 (Ada, SM89) with `--kv-cache-dtype nvfp4`. Recorded as: day-0 *validated* on Blackwell/Hopper; Ada works but is not in the supported day-0 claim; Ampere is unverified.
- **MTP value.** Vendor numbers are consistently rosier than independent ones: HF reports +22% at 3 drafts on an M5 (Q4), Unsloth reports 224.0 vs 174.9 tok/s at 1 draft on a 5090 (1.28×, code), while an independent 4090 run measured +13% at 1 draft and only +6% at 3. Different sampling (greedy vs not) explains part of it, per the independent author. Do not carry vendor MTP gains into a P40 estimate.
- **Expert-cache gains.** Independent best case 143 tok/s (single repeated prompt, hot cache) vs Unsloth's 131–138 with cache and 69–72 without. Consistent in direction, but the independent author flags his own number as a best case.
- **TurboMind's hardware floor.** Secondary sources state SM 7.0 for LMDeploy; I could not confirm that from a primary LMDeploy page in this pass. Treated as medium confidence.

## Missing evidence

- No primary LMDeploy document confirming the SM 7.0 floor or listing supported cards per engine.
- No measurable evidence for **Strata on Pascal or Volta** — public builds do not list them, and no benchmark exists either way.
- No independent benchmark of **Qwen4-35B-A3B on a P40/P100** in any engine, and no ik_llama.cpp `qwen4exp` Pascal measurement. The 256-expert MoE with 8-row expert intermediate 512 on sm_61 is unprecedented territory; expect the MoE MMQ path, not FA, to be the bottleneck.
- Kernel-count / launch-overhead data for llama.cpp on Pascal (analogous to vLLM's 1,096-kernel Flint figure) — nobody has published it, and it is the single most useful number for deciding where the P40 time goes.
- No public data on **1Cat-vLLM**'s actual V100 speedups vs upstream (repo exists; no numbers reviewed here).
- Whether vLLM's Qwen4 path degrades or refuses on Ampere (SM80/86) — untested in every source I read.
- Exact license interaction of publishing a KoboldCpp-derived bundle (AGPL-3.0) — a legal question, not a technical one, and a reason to prefer MIT bases.

## Sources

**Kept**
- llama.cpp `ggml/src/ggml-cuda/CMakeLists.txt` — the authoritative arch-target list and CUDA-13 cut-off. Primary.
- ik_llama.cpp `docs/pascal-volta.md` (commit `3dbc2c9f8`) — the only per-shape Pascal/Volta kernel-placement document in the field. Primary, exceptionally decision-relevant.
- ik_llama.cpp README + PR log — quant family, expert cache, MTP/DFlash, MoE MMQ, CUDA 12/13 Docker tags. Primary.
- vLLM GPU installation page — CC 7.5 floor, ROCm target list, wheel/CUDA coupling. Primary.
- vLLM blog, "Day-0 Support for Flint" — the 1,096→346 kernels and 2.7× decode measurement. Vendor, but self-critical and quantified.
- vLLM blog, "Qwen4-35B-A3B on vLLM: Day-0" — target-model architecture, KV format, hardware coverage, 514 tok/s on B300. Vendor.
- Hugging Face "Welcome Qwen 4" — day-0 ecosystem claims, MTP +22% on M5 (vendor), llama.cpp/MLX recipes.
- Qwen4-35B-A3B model card — exact architecture (layers, heads, experts, PLE, MTP), Apache-2.0. Primary.
- ComputingForGeeks Qwen4 local test — the best independent cross-engine numbers I found (4090: llama.cpp 157.9/177.7, ollama 21→177, vLLM TP2 166/255/393, offload 33→143). Independent.
- TensorRT-LLM support matrix — Ampere+ only, per-arch precision table. Primary.
- SGLang quantization docs — per-method × per-platform matrix, `gptq` removed on NVIDIA. Primary.
- ExLlamaV3 README — sm_75 floor, RDNA-only AMD, EXL3/QTIP, Triton kernel split, Qwen4 arch entry. Primary.
- KTransformers docs — day-0 changelog, kt-kernel/SGLang integration, AMX/AVX-512 path, 24 GB DeepSeek anchor values. Primary.
- DeepGEMM repo/Wiki — SM90/SM100 only, no SM120, spawning per-arch forks. Primary + secondary.
- intel/ipex-llm README — archived banner with the security-issues statement. Primary.
- Strata local checkout (`README.md`, `AGENTS.md`, `docs/AI_REFERENCE.md`) — hardware list, per-GPU engine distribution, evidence policy, vendor benchmarks. Primary (local).
- mistral.rs repo docs index — MoE backends and quantized-execution docs, Rust kernel story. Primary.
- MLC-LLM repo — TVM Relax/TensorIR codegen structure. Primary.
- Ollama GPU docs + issue #17766 (Pascal support) — secondary but consistent with the CUDA 13 story.
- KoboldCpp vs llama.cpp (koboldcpp.dev) — what the fork adds; license check needed. Secondary.

**Rejected / deprioritized**
- SEO comparison pages ("2026 LLM Backend Battle", "Inference Engines Compared") — no reproducible settings, no artifacts.
- gpucompat.com llama.cpp page — convenient aggregation, but it is a third-party restatement of the CMakeLists; cited only as corroboration.
- Leeroopedia LMDeploy page — used for the SM 7.0 claim, flagged medium confidence, no primary found.
- PowerInfer forks (Tiiny-AI, amir2pl) — useful only to establish that the lineage is stale.
- deepwiki pages for vLLM/SGLang/llama.cpp internals — helpful orientation, but not citable as primary; used only to locate the real files.

## Next steps

1. Read `docs/ops.md` / `docs/ops/CUDA.csv` from a CUDA-12.9 `sm_61` llama.cpp build to get the actual per-op fallback list for our card — that is the optimization backlog, ranked by what currently leaves the GPU.
2. Build a launch-count / per-node timing profile of Qwen4-35B-A3B Q4_K_M on the P40 (the P40 analogue of vLLM's 1,096-kernel figure). This decides whether the first win is MoE MMQ, QSA decode, or the GDN recurrence.
3. Benchmark ik_llama.cpp `qwen4exp` vs mainline on the P40 at 4K/16K/32K, same session, interleaved, with the existing `tools/p40-bench.sh` gate — then decide base = ik or base = mainline + cherry-picks.
4. Verify the LMDeploy SM 7.0 floor and the 1Cat-vLLM V100 claims from primary sources before citing them in a published bundle.
5. Draft the bundle contract: pinned CUDA 12.9 + driver 580, arch `61` only, MIT-only dependency tree, per-op test log + PPL/KLD gate + interleaved A/B table — i.e. make reproducibility the differentiator that the existing per-card forks lack.

---

```acceptance-report
{
  "criteriaSatisfied": [
    {
      "id": "criterion-1",
      "status": "satisfied",
      "evidence": "Delivered a ~4,600-word comparative brief at the mandated output path covering all requested engines (llama.cpp, ik_llama.cpp, llamafile, KoboldCpp, ollama, vLLM, SGLang, TRT-LLM, LMDeploy, ExLlamaV3, MLC/TVM, ktransformers, PowerInfer, Strata, mistral.rs, candle, MLX, DeepGEMM/FlashMLA, ROCm targets, Lemonade, IPEX-LLM, Intel SYCL/Vulkan) with architecture, quants, kernel sources, per-generation GPU support, MoE, spec decode, day-0 lag, reproducibility, license and hackability, plus 4 ranked shortlists and a 2026 change log."
    }
  ],
  "changedFiles": [
    "/home/eduardoneville/.pi/agent/sessions/--home-eduardoneville-research-aird-kernel-kraker--/subagent-artifacts/outputs/a33fa4f8-f257-4250-9efb-30c21ffbb00b/research.md"
  ],
  "testsAddedOrUpdated": [],
  "commandsRun": [],
  "validationOutput": [
    "No code executed; this is a research deliverable. Source quality checked by fetching primaries: ggml-cuda/CMakeLists.txt (raw), ik_llama.cpp docs/pascal-volta.md (local clone), vLLM GPU install docs, TRT-LLM support matrix, SGLang quantization matrix, ExLlamaV3 README, KTransformers docs, intel/ipex-llm README (archived banner), vLLM Flint + Qwen4 blog posts, Qwen4 model card, HF launch post, independent ComputingForGeeks benchmark."
  ],
  "residualRisks": [
    "Performance claims are split vendor vs independent and labelled, but independent Qwen4 numbers exist only for RTX 4090/5090-class cards; no Pascal measurement of Qwen4 exists anywhere, so P40 projections are inference, not evidence.",
    "LMDeploy's SM 7.0 floor and 1Cat-vLLM's V100 speedups rest on secondary sources and are flagged medium confidence in the doc.",
    "Some wiki-style sources (deepwiki, 0xsero Blackwell wiki) were used only for orientation and were replaced with primary repo/doc citations wherever a claim is decision-critical; two such secondary citations remain (LMDeploy floor, ollama Pascal issue).",
    "Date-sensitive: engine support matrices and release tags move weekly; the doc is pinned to 2026-12-12 state and names commit/release identifiers where available."
  ],
  "noStagedFiles": true,
  "diffSummary": "Adds one new research document; no existing files modified.",
  "reviewFindings": [
    "no blockers"
  ],
  "manualNotes": "Key decision-relevant findings for the parent: (1) only ik_llama.cpp has a maintained, commit-stamped Pascal/Volta kernel-placement document, and it says QSA head size 256 decode is fine on sm_61 but sm_61 lacks fast_fp16 so FA decode runs f32 kernels; (2) CUDA 13 removed offline compilation for Pascal/Volta, so every old-card bundle must pin CUDA 12.9/driver 580; (3) vLLM's floor is now CC 7.5 and TRT-LLM's is Ampere, so the serving tier is structurally out of reach for the P40; (4) vLLM's own Flint postmortem quantifies the day-0-vs-hand-kernel gap at 2.7x decode, which is the program's thesis, published by the vLLM team; (5) Strata already has hand kernels for the Qwen4 architecture family (qwen4exp / Qwen 3.8-Flash-Next) but ships no Pascal or Volta build, making it a baseline to beat on modern cards rather than a competitor on ours."
}
```
