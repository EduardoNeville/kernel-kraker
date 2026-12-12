# Research: Qwen4-35B-A3B as an inference-engineering target (as of 2026-12-12)

## Summary

Qwen4-35B-A3B (Apache-2.0, released 2026-12-04) is a 40-layer multimodal MoE whose text decoder is 10 blocks of `3 × (Gated DeltaNet → MoE)` + `1 × (Qwen Sparse Attention → MoE)`, 256 routed experts (top-8) + 1 shared, hidden 2048, expert FFN 512, vocab 248,320, native 1,048,576-token context, plus a 20.5B-parameter per-layer n-gram (PLE) table and a 1-layer MTP drafter. Only 10 of 40 layers keep a KV cache, so KV cost is ~20 KiB/token in BF16 (measured, not inferred) — the single most important fact for small cards. Day-0 support exists in llama.cpp (PR #33626, merged 2026-12-03), vLLM, SGLang, MLX/oMLX, and (community, same day) Strata; TensorRT-LLM, LMDeploy, ktransformers and ExLlamaV3 have no confirmed Qwen4 MoE path. On a 24 GB card, llama.cpp with a 3.25-bit GGUF and MTP drafting is the demonstrated best configuration (168.6 tok/s median in real agent work on an RTX 3090), and the decode path on sm_61 is an open, unprofiled problem.

---

## 1. Exact architecture (from `config.json` and the model card)

All values below are **direct evidence** from `config.json` (`Qwen/Qwen4-35B-A3B`, `transformers_version 5.26.0.dev0`) and the model card, unless labelled otherwise.

| Field | Value |
|---|---|
| `architectures` / `model_type` | `Qwen4MoeForConditionalGeneration` / `qwen4_moe` (text sub-config `qwen4_moe_text`) |
| Layers | 40, `layer_types` = 30 × `linear_attention` + 10 × `full_attention`; `full_attention_interval: 4` |
| Hidden size | 2048; `head_dim` 256 on full-attention layers |
| Gated DeltaNet | 16 QK heads / 32 V heads, key & value head dim 128, `linear_conv_kernel_dim: 4`, `mamba_ssm_dtype: float32` |
| Qwen Sparse Attention (QSA) | 16 Q heads / 2 KV heads, head dim 256; indexer = MQA with 4 Q heads × 1 shared K head, indexer head dim 128; `indexer_budget: 2048` tokens (512 blocks), `indexer_compress_ratio: 4` |
| MoE | `num_experts: 256`, `num_experts_per_tok: 8`, `moe_intermediate_size: 512`, `shared_expert_intermediate_size: 512` (1 shared expert), `router_aux_loss_coef: 0.001` |
| Gated residual ("hyper-connections") | `hc_count: 4` streams, `hc_lowrank: 256`, `output_gate_type: sigmoid` |
| PLE / n-gram embeddings | `ngram_size: 3`, `ngram_vocab_size_base: 10,000,000`, `ple_embed_dim: 2048`… table width 128, `ple_layer_ids: [2]`, `split_ngram_parts: 128`, `heads_per_ngram: 8`, `ple_conv_kernel_size: 4`; 160,003,584 × 128 = 20.5B params |
| Vocab | 248,320 (padded), `tie_word_embeddings: false`; bos/eos 248044, vision_start/end 248053/248054, image 248056, video 248057 |
| Context | `max_position_embeddings: 1048576` |
| RoPE | `rope_theta: 1e7`, `partial_rotary_factor: 0.25` (64 of 256 dims rotated), `mrope_interleaved: true`, `mrope_section: [11, 11, 10]`, `rope_type: default` — i.e. native 1M, no YaRN |
| MTP | `mtp_num_hidden_layers: 1`, `mtp.layer_types: ["full_attention"]`, own `rope_theta: 1e7`, `mtp_use_dedicated_embeddings: false`, trained multi-step |
| Vision encoder | `qwen4_moe_vision`: depth 27, hidden 1152, 16 heads, FFN 4304, patch 16, `spatial_merge_size: 2`, `temporal_patch_size: 2`, `out_hidden_size: 2048`, `num_position_embeddings: 2304`, `deepstack_visual_indexes: []` (no deepstack) |
| Tokenizer | Reference `Qwen4Tokenizer` (tiktoken-based, `trust_remote_code=True`); GGUF pre-tokenizer id `qwen4` with `ignore_merges`; a Jinja template exists in `tokenizer-compat/` but produces different token IDs for control tokens |

Parameter accounting: **35B core (3B active per the model card, ~3.8B active per the HF launch blog — sources disagree), + 20B PLE + 2B MTP ≈ 57B total**; the BF16 checkpoint is 113.6 GB. Total active per token is therefore ~3B, i.e. ~9% of the 35B core and ~5% of the whole 57B.

Structural details that matter for kernels, from primary descriptions: the QSA indexer averages keys in groups of 4 tokens, picks the top 512 groups, and attends the individual tokens in those groups plus the current partial group (≤2,048 + 3 tokens); each token starts as four copies of its 2048-d embedding and learned gates mix/scale the four residual streams around every sublayer; the PLE layer reads **16 rows per token** (8 encoding the last two tokens, 8 the last three) and folds them in through a gate and a k=4 convolution.

Confidence: **high** on all config values (machine-readable primary source); **medium** on the 3B-vs-3.8B active-parameter figure (documented disagreement between Qwen's card and HF's blog).

---

## 2. Runtime support: who shipped, when, how

**Very strong day-0 coverage; the gap is everything below SM80.**

1. **llama.cpp — merged 2026-12-03, one day before weights.** PR [ggml-org/llama.cpp#33626](https://github.com/ggml-org/llama.cpp/pull/33626) ("model: qwen4", author ngxson) opened 2026-12-03T17:59Z and merged 2026-12-03T18:18Z, commit `c1ba741`, +451/−10 across 9 files: `src/llama-vocab.cpp` (the `qwen4` pre-tokenizer), `models/templates/Qwen4-35B-A3B.jinja` (+220), `common/parsers/qwen3-coder.cpp`, `conversion/qwen4exp.py`, `src/models/qwen4exp.cpp`, `tests/test-chat.cpp`. **Interpretation (mine):** the PR is the *enablement delta*, not the whole architecture — the tensor path lives in the pre-existing `qwen4exp` model (Qwen3.8-Flash-Next), which is why the diff is small; the model card, Unsloth and ISTA-DASLab all cite #33626 as the "requires Qwen4 support" marker. Runtime features observed in the wild: `--spec-type draft-mtp --spec-draft-n-max N`, `--ple <engram.gguf>`, `-ot per_layer_token_embd=CPU`, `--load-mode mmap --lazy-mode on` (default `auto`), `--n-cpu-moe`, and a newer `--moe-cache-mib` GPU cache for CPU-side experts. Confidence: **high** (GitHub API metadata) for the dates/commit; **medium** for the "small diff because arch predates it" reading.
2. **vLLM — day 0, but only from a nightly.** The recipe states **vLLM ≥ 0.36.0, not yet released**; use `--extra-index-url https://wheels.vllm.ai/nightly` or `vllm/vllm-openai:qwen4`. Day-0 blog: [vllm.ai/blog/2026-12-04-qwen4-35b-a3b](https://vllm.ai/blog/2026-12-04-qwen4-35b-a3b). Native **NVFP4 KV cache** on SM89/SM90/SM10x/SM12x (FlashInfer CAKE/PrimTS kernels), FP8 QSA indexer cache, engram table in pinned host memory gathered over a side stream, MTP-3 (`{"method":"mtp","num_speculative_tokens":3}`), and several small-model overhead fixes with PR numbers: in-place GPU metadata update for MTP draft steps ([#58449](https://github.com/vllm-project/vllm/pull/58449)), SM-split sampling masks ([#66792](https://github.com/vllm-project/vllm/pull/66792)), PDL overlap across the gated-residual and GDN chains. Qwen4 arch inherits from Qwen3.8-Flash-Next support ([#53896](https://github.com/vllm-project/vllm/pull/53896), August 2026). Confidence: **high**.
3. **SGLang — day 0.** Day-zero source PR [sgl-project/sglang#55182](https://github.com/sgl-project/sglang/pull/55182); image `lmsysorg/sglang:qwen4`; ROCm image `v0.5.23-rocm10-mi35x-Qwen4`. Flags worth noting for kernel work: `--qsa-indexer-dtype fp8_e4m3` (SM90/SM100/SM12x only), `--linear-attn-prefill-backend|decode-backend flashinfer`, `--mamba-ssm-dtype bfloat16`, `--speculative-algorithm NEXTN` (3 steps / top-k 1 / 4 drafts) or `DFlash2` block-diffusion drafter (`RadixArk/Qwen4-35B-A3B-Dflash2`), `--monokernel` on AMD, Marlin auto-selected for ModelOpt NVFP4 on SM12x. Confidence: **high**.
4. **MLX / oMLX — day 0 on Apple Silicon.** HF blog: oMLX ships **custom Metal kernels for QSA and the gated residual**, plus MTP and PLE offload to SSD, with `oQ` quants (`mlx-community/Qwen4-35B-A3B-oQ4e`); mlx-lm support "on its way to the official repository"; the Unsloth MLX path needs a `mlx_qwen4_moe` patch module. Confidence: **high** for the claim, **medium** on the exact mlx-lm upstream status.
5. **Strata — same day, community PR.** [Niko1221/Strata#7808](https://github.com/Niko1221/Strata/issues/7808) filed 2026-12-04T09:32Z, closed COMPLETED 2026-12-04T14:47Z (PR #7790). Notably it required *no kernel changes*: fused Qwen4 tensors (`attn_qkv_gate`, `ssm_beta_alpha`, `hc_*_down_inject`) split into exact row/column ranges, the in-file `blk.40` MTP block re-packed for the drafter, `nextn_predict_layers` subtracted from `block_count`, and a `qwen4` tokenizer pre-rule. Validated on an RTX 4090 at **224 tok/s with MTP** and 400k context. Confidence: **high** (issue metadata + validation tables).
6. **TensorRT-LLM — no Qwen4 MoE entry.** The supported-models table lists `Qwen4ExpForCausalLM` / `Qwen4ExpForConditionalGeneration` (Qwen3.8-Flash-Next) but **no `Qwen4MoeForCausalLM`/`Qwen4MoeForConditionalGeneration`**. Gated-DeltaNet support in TRT-LLM has been historically shaky (open issues on Qwen3-Next GDN warmup failures on sm120). Confidence: **medium** — absence of an entry is not proof of an in-flight PR.
7. **No support located:** LMDeploy, ktransformers, ExLlamaV3 upstream. ExLlamaV3 has a *quant format* (see §3) whose card says "requires an ExLlamaV3 build with Qwen4 support", but I found no upstream commit. **ktransformers** docs list Qwen families without Qwen4. Treat all three as unverified.
8. **Other engines seen in the wild (single-source, lower confidence):** `colibri` (C engine, GGUF-compatible, Qwen3.8 engine path, v2.4.0-dev), `basalt` (support "available but not officially released" per its issue #1440), `ollama` (requires ≥ 0.40.21, ships Q4_K_M with `draft_num_predict 4`, architecture string `qwen4exp`), `TokenSpeed` (Qwen-recommended), `LiteRT-LM` (Qwen links a blog).

---

## 3. Quantized artifacts and published quality deltas

**GGUF (the only format with credible published KLD/accuracy curves).**

- **Unsloth Dynamic v3.1** (`unsloth/Qwen4-35B-A3B-GGUF`), 21 builds, split so file 2 of 2 is the engram. Selected points (download size / weights-with-engram-on-disk / mean KLD / top-1 agreement / 4-benchmark accuracy):

| Quant | Download | Weights (engram on disk) | Mean KLD | Top-1 | Accuracy vs BF16 |
|---|---|---|---|---|---|
| UD-IQ1_S | 21.3 GB | 9.8 GB | 0.3008 | 80.10% | 89.6% (−5.8) |
| UD-IQ2_XXS | 23.4 GB | 11.9 GB | 0.1935 | 84.00% | 93.6% (−1.8) |
| UD-IQ2_XS | 24.5 GB | 13.0 GB | 0.1616 | 85.42% | 93.8% (−1.6) |
| UD-IQ3_XXS | 28.7 GB | 17.2 GB | 0.0760 | 89.96% | 94.8% (−0.5) |
| UD-IQ4_XS | 32.0 GB | 20.5 GB | 0.0532 | 91.83% | 95.2% (−0.1) |
| UD-Q4_K_XL | 36.2 GB | 24.7 GB | 0.0375 | 93.20% | 95.0% (−0.3) |
| UD-Q6_K_XL | 52.2 GB | 30.5 GB | 0.0247 | 94.52% | 94.9% (−0.4) |
| UD-Q8_K_XL | 62.3 GB | 40.5 GB | 0.0171 | 95.49% | 94.8% (−0.5) |

  Ensloth's own summary: 4-bit keeps ~95% of BF16 on GSM8K/MATH-500/CRUXEval-O/MMLU-Pro (95.0 vs 95.3) and scores 1.000 on RULER-style 32K/64K/128K; the only clear degradation is UD-IQ1_S. Engram precision has a measurable effect: Q8_0 table vs IQ4_NL reduces mean KLD by ~6% on UD-Q4_K_XL; BF16 adds nothing over Q8_0. MTP head is embedded in every quant (0.49–1.72 GB depending on quant).
- **ISTA-DASLab GSQ-RCO** (`ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF`): bpw 2.75 / 3.00 / 3.25 / 3.50 with per-tensor type assignment chosen by gradient search; on-GPU weights **11.88 / 12.96 / 14.03 / 15.11 GB** (+1.02 GB token embedding kept BF16 *in system memory*), n-gram table separate at 40.96 GB BF16 or 21.76 GB Q8_0, mmproj 0.90 GB. Quality vs BF16 over AIME25, GPQA-D, LiveCodeBench v6, Terminal-Bench 2.1, DeepSWE 1.1 at `reasoning_effort=xhigh`: **IQ3_XXS 76.08 vs 75.91 = 100.2%** (i.e. no measurable loss), IQ3_S 98.4%, Q2_K_XL 96.0%, IQ2_S 95.3%. This is the strongest published "smallest quant that keeps quality" claim: **~3.25 bpw / 14 GB on-GPU**.
- **ggml-org reference GGUFs**: Q4_K_M, Q6_K, Q8_0 (a later re-conversion split Q4_K/Q8_0 and dropped Q4_K_M; the tested files moved to `ggml-org/Qwen4-35B-A3B-GGUF-old`, with MTP as a separate `mtp-*.gguf` sidecar for the old layout).
- **`bartowski` GGUF: not found.** I located no bartowski build; do not assume one exists.

**Non-GGUF.** BF16 113.6 GB; official **FP8** (`Qwen4-35B-A3B-FP8`) 39.7 GB weights + 20.5 GB host engram; **NVFP4** builds at ~**44–47 GB** (SGLang's figure of 44 GiB includes a 19 GiB PLE; `Jackrong/...-NVFP4` measures 46.9 GB from 113.6 GB with experts at NVFP4 group-16 and PLE at FP8; `RadixArk/...-NVFP4` is the one SGLang validates; also an `Integral-Inference` build); **GPTQ W4A16** exists (`OpenTensorLab/...-GPTQ`, AutoRound-based, RTN without SignRound) with **no published quality numbers**; **EXL3** exists (`tekosML/Qwen4-35B-A3B-EXL3-16GB`: 13.21 GiB GPU text weights incl. MTP, 14.04 GiB with vision, 38.15 GiB BF16 PLE in CPU RAM) with a proper full-vocab eval: **mean KLD 0.0627, top-1 agreement 95.13%, top-5 99.74%, PPL 2.166 vs 2.140**; **MLX 4-bit** (`unsloth/...-MLX-4bit`, 34.0 GB, text-only, no MTP) with **mean KLD 0.0432 vs 0.3356 for a vanilla `mlx_lm.convert -q` 4-bit** — an 87% KLD reduction from doing the recipe properly; `mlx-community` 4-bit / 6-bit (6-bit ≈ 6.6 bits/weight, ~47 GB peak on M3 Ultra).

**AWQ: not found.** Flag as missing.

---

## 4. Memory math

### Per-token cache cost (the number that decides everything)

- **KV cache:** only the 10 QSA layers cache. Per token per layer: 2 KV heads × 256 dim × 2 (K and V) = 1,024 elements → 20,480 B = **20 KiB/token** in BF16. **Direct confirmation, not just arithmetic:** an independent 4090 measurement reports "the attention KV cache was 5,120 MiB in f16" at a 262,144-token context = 20.0 KiB/token; q8_0 halved it to 2,720 MiB (10 KiB/token). So BF16 ≈ 20 GiB per 1M tokens, q8_0 ≈ 10 GiB, NVFP4 ≈ 5 GiB + scales.
- **GDN recurrent state (my computation, medium confidence):** 30 layers × 32 V-heads × 128 × 128 × 4 B (`mamba_ssm_dtype: float32`) = **60 MiB per sequence**, or 30 MiB if the engine keeps it in BF16 (SGLang's `--mamba-ssm-dtype bfloat16`). Fixed, independent of context — the reason 1M context is possible at all.

### Weight footprints and card fit

| Card | Fits comfortably | Fits tightly | Does not fit |
|---|---|---|---|
| **12 GB** | IQ1_S (9.8 GB) + small ctx | IQ2_XXS (11.9 GB) with `--n-cpu-moe` | IQ3+ whole |
| **16 GB** | IQ2_XXS/IQ2_S (11.9–14.0 GB) | IQ3_XXS w/ expert offload, `--moe-cache-mib 2048` | Q4_K_XL whole (24.7 GB) |
| **24 GB** | IQ3_XXS (17.2 GB) — measured 17.2 GiB @64K, 19.0 GiB @131K on a 3090 | IQ4_XS (20.5 GB); Q4_K_XL only with experts partly in RAM | Q6+ |
| **48 GB** | UD-Q6_K_XL (30.5 GB), Q8_K_XL (40.5 GB) | BF16 core 72.7 GB | BF16 whole (113.6 GB) |
| **80 GB** | BF16 core 72.7 GB + engram in host RAM | FP8 39.7 GB + 20.5 GB host + long ctx | — |

**Expected context on a 24 GB card.** With IQ3_XXS (14.03 GB on GPU + 0.49 GB MTP ≈ 13.5 GiB) and ~1 GiB of buffers, a 24 GB card leaves ~9 GiB for KV: **~450k tokens at BF16 KV, ~900k at q8_0 KV, ~1M with q4/q5 KV.** With UD-IQ4_XS (20.5 GB ≈ 19.1 GiB) only ~3 GiB remains: **~150k BF16, ~300k q8_0.** Measured anchors agree in order of magnitude: 19.0 GiB at 131K on a 3090 with IQ3_XXS, and 22.8–23.4 GiB (whole card, expert spill) with Q4_K_XL at 64–131K.

**A 1M-token context does not need 20 GiB of KV on a small card** — it needs 10 GiB at q8_0. On a P40 with IQ3_XXS, 1M tokens is *arithmetically* reachable (13.5 + 10 = 23.5 GiB > 22.9 GiB usable, so q8 KV at 1M is borderline and q5/q4 KV closes it), which is a much better position than the "1M context is a datacenter feature" prior. Note one engine already validated 1,039,890 tokens with the **KV in pinned host RAM** (10.3 GiB) on an 11 GB card — the KV does not have to live in VRAM.

**Host/disk reality:** the 20.5B PLE table is 41 GB at BF16, 21.8 GB at Q8_0, 11.5 GB at IQ4_NL. Every engine treats it as sparse: llama.cpp keeps it memory-mapped/on SSD (`--lazy-mode`, `-ot per_layer_token_embd=CPU`), vLLM pins it in host RAM, SGLang has a `--ple-offload-backend file` with an 8 GiB resident-set cap. Measured cost of the lazy path on a 4090: RSS 1.3 GiB vs 14.7 GiB, **no decode difference** (158 tok/s both) — but the file was in page cache, so NVMe latency was never exercised.

---

## 5. Kernel implications

**What dominates a decode step at 3B active / 320 expert slices per token.** These are the ops, in the order I would profile them (researcher inference, informed by the published overhead analysis):

1. **MoE expert gather/scatter + grouped GEMM.** 40 layers × 8 experts = 320 expert FFNs per token, each `[2048×512]` gate+up and `[512×2048]` down, executed at batch 1–4. This is the bandwidth and launch-count centre of the step. At IQ3_XXS (~3.25 bpw) the active weight traffic is ~1.2 GB/token (my estimate: ~1.0B active MoE params + shared expert + attention, ×0.4 B/param); at a P40's measured 253 GB/s that is a **~5 ms/token, ~200 tok/s naive ceiling**. Real engines sit far below it: a 3090 (936 GB/s, same quant) delivered 168 tok/s in agent work — ~22% of its naive ceiling — so **the step is overhead-bound, not bandwidth-bound, on modern cards**. Extrapolating that same efficiency to a P40 gives **~35–45 tok/s** (inference, not measurement).
2. **Router top-8 of 256, 40× per token.** Cheap FLOPs, but it serialises: the router GEMM's output feeds top-k, which feeds the expert dispatch. vLLM explicitly overlaps the router GEMM's weight prefetch with the preceding gated-residual chain via PDL.
3. **Gated residual / hyper-connection mixing.** 4 streams × 2048, combine + RMSNorm + rank-256 down-projection with SiLU + up-projection with gate mix, **twice per layer (before attention and before MoE)** = 160 small GEMM chains per token. vLLM's write-up says three kernels of this chain are resident at once under PDL; that is a statement about how much latency this chain costs when it is *not* overlapped.
4. **GDN recurrence + short conv (30 layers).** Inherently sequential over the 32 V-heads with a 128×128 state; `ssm_conv` (k=4) then `ssm_scan`. Occupancy is bounded (~4,096 independent lanes), and this is the prime suspect for the observed Pascal deficit (below). On SGLang the state dtype is a real knob (`--mamba-ssm-dtype bfloat16`).
5. **QSA indexer + sparse attention (10 layers).** Indexer scores the context in 4-token blocks and selects 512 blocks; then attention reads ≤2,048 tokens + the partial block at 2 KV heads × 256 dim. Per token that is ~2 MiB of gathered K/V per layer, 20 MiB over 10 layers — trivial for bandwidth, but it is 512 scattered 4 KiB gathers per layer per token, and the block index must be maintained per request (vLLM's `index_share_for_mtp_iteration` exists precisely to avoid recomputing it inside MTP steps).
6. **MTP verify step.** 4 positions per step, so batch-4 MoE — better arithmetic intensity than plain decode, and the reason MTP is worth 13–57% here. But the drafting pipeline itself became the bottleneck in vLLM (metadata rebuilt on CPU → GPU idle between steps).
7. **PLE gather.** 16 rows × 128 dims per token from a 41 GB table. Not a GPU op in most engines; it is 16 scattered ~256 B reads per token from SSD or host RAM, and on a bandwidth-starved card it is a latency hazard that shows up as a per-token floor rather than a bandwidth cost.

**What is hard on pre-Volta (P40, sm_61).** Direct evidence plus hardware facts:

- **The observed Pascal deficit is real and unexplained in public.** [llama.cpp#27980](https://github.com/ggml-org/llama.cpp/issues/27980) (2026-08-29, closed stale 2026-10-16): `qwen4exp` (Qwen3.8-Flash-Next, 6B active) on 4× P40 decodes at **18.0–18.1 tok/s** while `qwen3.5moe` (10B active) on the same build/GPUs does **29.5 tok/s** — the wrong way round for a bandwidth-bound card. `GGML_CUDA_FORCE_MMQ=1` changed nothing, removing the CPU offload entirely changed nothing (so it is neither the quantised matmul path nor PLE host access). The reporter's unprofiled hypothesis: the per-token recurrent step (`ssm_scan`/`ssm_conv`) running for every decoded token in 36 of 48 layers. **No fix landed.** This is the single most important open question for the P40 program, and it is the same op class Qwen4 uses in 30 of 40 layers.
- **No async copy / no TMA (cp.async is SM80+).** Every kernel that would overlap weight loads with compute on Hopper/Blackwell must be restructured: on Pascal you get no producer/consumer pipeline, and PDL — vLLM's main lever for this model — does not exist before SM90. The gated-residual chain's three-deep overlap is simply unavailable.
- **No tensor cores, and fp16 ALU at 1/64 of fp32 on GP102.** Anything that wants to run in fp16 (attention accumulators, GDN state, elementwise gating) must be fp32 or converted; `mamba_ssm_dtype: float32` in the config is convenient here, but BF16 has no native path at all on sm_61, so any bf16 tensor (the checkpoint is bf16, SGLang/llama.cpp default `--mamba-ssm-dtype bfloat16`) must be down- or up-converted.
- **DP4A is native** on sm_61, so q8_0/q4 quantised mat-vec via MMQ is the right tool; the model's tiny expert GEMMs (2048×512) are exactly the shape where MMQ's per-tensor dequant and per-expert launch dominate.
- **NVFP4 KV cache, FP8 QSA indexer, Marlin, FlashInfer sparse paged attention, AITER/FlyDSL are all SM80+ (mostly SM90/SM100/SM120).** That removes vLLM and SGLang from the P40 discussion entirely, and reduces the realistic engine set to **llama.cpp (C++ CUDA)** and **Strata** (which has an explicit, if experimental, sm_61 CUDA path: [Strata#5268](https://github.com/Niko1221/Strata/issues/5268) reports qwen35moe on a P40 at 67 tok/s short-prompt, degrading to 10.9 tok/s at 24K).
- **Launch overhead scales with the number of small kernels**, and this model multiplies that: 320 expert GEMMs + 160 residual-chain GEMMs + 30 sequential recurrence kernels + 10 indexer/attention kernels per token. On a 2016-era launch path this is a first-order cost — which is exactly why `--moe-cache-mib` (fewer CPU round-trips) moved a 4090 from 32 to 143 tok/s in the 16 GB configuration.

---

## 6. Published end-to-end numbers (hardware + quant named)

| Hardware | Engine / quant | Context | Decode | Notes |
|---|---|---|---|---|
| 1× B300 | vLLM, FP8 + NVFP4 KV + MTP-3 | — | **514 tok/s** c=1 (1.91 ms TPOT, 46 ms TTFT); 336 tok/s c=4 | 2.25 accepted tokens/step; SPEED-Bench |
| 1× B300 | vLLM, FP8 | — | 204 tok/s E2E, 400.9 tok/s median decode, 3.49 accept length, 46.9 GiB peak | SGLang's own bench table, NVFP4 on PRO 6000 |
| 1× RTX PRO 6000 96 GB | SGLang, NVFP4 + NEXTN | 8K in | 204.17 tok/s E2E, 46.89 GiB peak (PLE on GPU) | with PLE on host: 199.75 tok/s, 27.86 GiB |
| 1× RTX 5090 32 GB | SGLang, NVFP4 + MTP, PLE on host | 8K in | 248.74 tok/s E2E, 27.72 GiB peak, TTFT 1.381 s | 2.25 ms/TPOT |
| 1× RTX 5090 32 GB | vLLM, NVFP4 (ModelOpt), FP8 KV, MTP-3 | ~105K | fits at 31–32 GiB VRAM | community gist, dev vLLM build |
| 1× RTX 4090 24 GB | llama.cpp, Q4_K_M, MTP 1 | 32K | **177.7 tok/s** (157.9 without MTP; 21.9 GB VRAM) | measured, 2026-12 |
| 1× RTX 4090 24 GB | llama.cpp, Q4_K_M, 20 MoE layers on CPU | 32K | 31.9–33.5 tok/s; **142.9–143.6** with `--moe-cache-mib 6144` (18.9 GB) | stands in for a 16 GB card |
| 1× RTX 4090 24 GB | llama.cpp Q4_K_M, q8_0 KV | 256K | 48.4–49.3 tok/s | KV 2,720 MiB |
| 1× RTX 4090 24 GB | Strata, UD-Q4_K_XL + in-file MTP | 400k validated | **224 tok/s** (shots: 127.5/118.1/120.4 at short/4K/16K for a 5070 Ti-class split) | PR #7790 validation |
| 1× RTX 3090 24 GB | llama.cpp, ISTA IQ3_XXS + MTP-2 | 64K | **168.6 tok/s** median agent decode; 143.2 after a 120K prompt; 49.2 s cold 120K prefill; 17.2 GiB | independent, 12 Terminal-Bench tasks, 10/12 passed |
| 1× RTX 3090 24 GB | llama.cpp, UD-Q4_K_XL (spills) | 64K | 106.7 tok/s; 130.7 s cold 120K prefill | `--fit` put 8 layers' experts in RAM |
| 1× RTX 3090 24 GB | colibri, UD-Q4_K_XL (expert paging) | 64K | 129.6 tok/s; 57.3 s cold 120K prefill; 33 GiB host RAM | |
| 1× RTX 5070 Ti 16 GB | Strata, Q4_K_M | 16K | 157–168 tok/s decode, 5,866 tok/s prefill, 41 GiB host RAM | `--spec 4`; `--spec 2` was ~30% faster again on another card |
| 1× RTX 2080 Ti 11 GB | Strata, UD-Q4_K_XL, int8 KV | 1M | 96–104 tok/s (short/4K/16K); 73.9 tok/s at 1M | 1,039,890-token needle found; KV 10.3 GiB pinned; 47 GB RAM |
| 1× H200 141 GB | vLLM BF16 + MTP-2 | — | ~330 tok/s single, ~2,660 tok/s at c=64 | HF blog |
| 1× H200 141 GB | SGLang BF16 + NEXTN | — | ~260 tok/s single, ~2,180 tok/s at c=64 | HF blog |
| 2× RTX 4090 24 GB | vLLM FP8, TP2, MTP-3 | 8K | 166.1 tok/s single; 255 tok/s aggregate at c=4 (393 without MTP) | KV 14,385 vs 83,700 tokens |
| 4× Tesla P40 24 GB | llama.cpp, `qwen4exp` (Qwen3.8-Flash-Next, different model) | 16K | **18.0 tok/s** vs 29.5 for qwen3.5moe | the only Pascal data point; not Qwen4-35B itself |
| 1× A100 80 GB | llama.cpp, UD-Q4_K_XL | — | 216–219 tok/s at draft depth 2 | Unsloth |
| 1× M5 Max 128 GB | llama.cpp / MLX 4-bit | — | 91.2 tok/s (llama.cpp, Q8_K_XL-class); 75 tok/s (MLX 4-bit, 35.0 GB peak) | |

**Quality-at-speed anchors:** ISTA IQ3_XXS is 100.2% of BF16 on its five-task average, so the fastest 24 GB configuration measured (3090, 168.6 tok/s) is also quality-neutral within noise. UD-Q4_K_XL is 95.0% vs 95.3% on Unsloth's four benchmarks. 12-task Terminal-Bench runs separate the four 3090 setups by one task, which the author calls unrankable.

---

## Contradictions and disagreements found

1. **Active parameters: 3B (model card, config-derived) vs ~3.8B (HF launch blog).** Both are first-party. Resolution: use 3B for narrative, ~3.8B if you need a compute estimate; they differ by ~27%, enough to matter for roofline math.
2. **Total parameters: 57B (card: 35+20+2) vs 56.4B (Ollama) vs 56.8B (Jackrong's shard sum) vs 34.5B "weights the bit-width is measured over" (ISTA-DASLab).** Not contradictory once you see the partitions, but every "bits per weight" claim is relative to a different denominator. Unsloth's `bpw` excludes the engram *and* the MTP layer; ISTA's excludes the token embedding, the n-gram table and MTP.
3. **KV per 1M tokens: vLLM headline 8 GiB NVFP4 vs its own "3.6× smaller than BF16".** 20 GiB (BF16, 10 layers) ÷ 3.6 = 5.6 GiB; the stated 8 GiB is 43% higher, presumably because the figure includes the FP8 indexer cache, block metadata and quantization scales. `source_check` on this claim returned "unclear" (passages retrieved, no semantic adjudication), so I am recording the discrepancy rather than resolving it. The measured BF16 figure (20 KiB/token) is solid.
4. **Ollama's default configuration is reported as active sabotage** by one measurement (39%/61% CPU/GPU split, 20.8 tok/s) because `draft_num_predict 4` plus a 32K context pushes 2 layers of experts out; the same model runs 146.4 tok/s with draft 0 and 176.9 with draft 2 at 8K. Not a contradiction of the model, but a trap for anyone benchmarking it.
5. **Strata's issue claims no kernel changes are needed** for Qwen4 (fused tensors split by row ranges), while SGLang/oMLX needed custom Metal kernels for QSA and gated residuals — different engine architectures, not a factual conflict, but do not generalise "Qwen4 needs no new kernels".
6. **ggml-org's GGUF repo was re-converted on release day** (`-old` suffix, Q4_K_M dropped for split Q4_K/Q8_0), so early guides point at file layouts that no longer exist. Any benchmark that names "Q4_K_M from ggml-org" needs its commit pinned.

## Missing evidence

- **No Qwen4-35B-A3B measurements on any pre-Volta card.** The only Pascal data (llama.cpp#27980) is for Qwen3.8-Flash-Next 125B, not this model, and the issue was closed as stale without profiling. The 18 vs 29.5 tok/s inversion is unexplained.
- **No `bartowski` GGUF, no AWQ quant, no published GPTQ quality numbers, no ktransformers/LMDeploy evidence, no confirmed ExLlamaV3 upstream commit.** All four are plausible-but-unverified.
- **No published KLD for the NVFP4 or FP8 checkpoints** — the NVFP4 cards say accuracy "has not been re-benchmarked". The only NVFP4 quality signal is indirect (vLLM's claim that the model is QAT-trained for an NVFP4 KV cache).
- **No per-op profile of a Qwen4 decode step on any hardware.** Every "which op dominates" statement in §5 is my inference from the architecture and from engine authors' descriptions of what they had to optimise; nobody has published Nsight numbers.
- **No published prefill/decode split for the P40-relevant quant sizes on 24 GB** beyond the single 3090 dataset, and no measurement of `--moe-cache-mib` efficacy on a varied (non-repeating) workload — the 143 tok/s figure is explicitly a best case with hot experts.
- **MTP acceptance rates vary widely** (0.77 at depth 1 and 13% speedup on a 4090; 0.89/0.68/0.48–0.51 in Unsloth's table; 3.07 mean accepted length after the 2026-12-07 MTP update). Depth-2 is the consensus default but "the faster count per file" on some cards — needs local measurement, not a copied default.

---

## Sources

**Kept**
- Qwen/Qwen4-35B-A3B `config.json` (https://huggingface.co/Qwen/Qwen4-35B-A3B/raw/main/config.json) — the only machine-readable architecture truth; every value in §1.
- Qwen/Qwen4-35B-A3B model card (https://huggingface.co/Qwen/Qwen4-35B-A3B) — official layout, head counts, indexer budget, MTP, 2026-12-07 MTP update note.
- vLLM day-0 blog (https://vllm.ai/blog/2026-12-04-qwen4-35b-a3b) — KV-per-1M arithmetic, NVFP4 kernel story, PDL/sampling/MTP-graph overhead work, B300 numbers.
- vLLM recipe (https://recipes.vllm.ai/Qwen/Qwen4-35B-A3B) — vLLM ≥0.36 nightly requirement, weight/host memory budgets, ROCm/Ascend paths, `--monokernel`.
- SGLang cookbook (https://docs.sglang.io/cookbook/autoregressive/Qwen/Qwen4-35B-A3B) — PR #55182, checkpoint sizes (106/56/44 GiB), 5090/PRO 6000 throughput, 16 GB paged-experts experiment.
- HF launch blog (https://huggingface.co/blog/qwen4) — day-0 ecosystem list, PLE mechanics (16 rows/token), oMLX custom kernels, H200 SGLang/vLLM numbers.
- llama.cpp PR #33626 (https://github.com/ggml-org/llama.cpp/pull/33626) — exact merge date/commit and file list.
- llama.cpp issue #27980 (https://github.com/ggml-org/llama.cpp/issues/27980) — the only P40 decode data and the ssm_scan hypothesis.
- Unsloth docs (https://unsloth.ai/docs/models/qwen4) — the full 21-quant table with KLD/top-1/accuracy, MTP depth table, MLX KLD comparison, engram precision analysis.
- ISTA-DASLab GSQ-RCO GGUF card (https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF) — on-GPU sizes, 100.2% recovery claim, embedding/engram placement.
- homebrewserver 3090 benchmark (https://homebrewserver.club/qwen4-35b-a3b-rtx-3090.html) — the best independent agent-workload dataset on a 24 GB card, incl. engine comparison and philosophy of the fit problem.
- ComputingForGeeks (https://computingforgeeks.com/run-qwen4-35b-a3b-locally/) — 4090 numbers, the 5,120 MiB@262K KV measurement, `--moe-cache-mib` data, Ollama default trap, vLLM TP2 limits.
- Strata issue #7808 (https://github.com/Niko1221/Strata/issues/7808) — same-day engine port, 4090/5070 Ti/2080 Ti numbers, 1M-context validation, token-forcing vs llama.cpp.
- Jackrong NVFP4 card (https://huggingface.co/Jackrong/Qwen4-35B-A3B-NVFP4) — measured NVFP4 component breakdown 113.6→46.9 GB.
- tekosML EXL3 card (https://huggingface.co/tekosML/Qwen4-35B-A3B-EXL3-16GB) — full-vocab KLD/top-1 for a 16 GB-targeted build.
- TensorRT-LLM supported models (https://nvidia.github.io/TensorRT-LLM/models/supported-models.html) — Qwen4Exp present, Qwen4Moe absent.

**Rejected / deprioritized**
- llm-bench.io qwen4 page — 2 community runs, no quant or context discipline; not usable evidence.
- Various "Qwen4 VRAM requirements" SEO posts (helmcode, inferenceacademy, theservingstack, 88z.ai, alekseialeinikov) — derivative of the model card, no measurements; used only to cross-check that no unique data existed.
- orcarouter "Qwen4 MoE leak" — pre-release speculation, superseded.
- basalt issue #1440 and `strata-qwen4` fork — single-source, no numbers I could verify independently.

---

## Next steps

1. **Reproduce llama.cpp#27980 on a P40 with Qwen4-35B-A3B IQ3_XXS** and profile the per-token recurrent step (`ssm_conv`/`ssm_scan`) vs the MoE `mmid` path. If the 18-vs-29.5 inversion reproduces with this model, the GDN recurrence kernel is the highest-value target in the whole program; if not, the deficit is specific to the 125B model's layer count.
2. **Measure launch-count sensitivity**: P40 with MTP off/1/2/3 and with/without `--moe-cache-mib`, to separate "overhead-bound" from "bandwidth-bound". A 320-GEMMs-per-token model on a 2016 launch path should show a step change, not a slope.
3. **Get an Nsight Compute trace of one decode step** on the chosen engine — nobody has published one, and §5 is otherwise inference.
