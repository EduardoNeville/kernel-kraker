# The queue — the next six combos, ranked, with a runbook each

Written 2026-12-13, after Qwen4-35B-A3B × P40 published at 34.9 % of roofline with three levers dead
(`docs/STRATEGY.md` §2). Ranked by **population × pain × feasibility**, judged by the decision rule in
STRATEGY §4: (1) stock < 60 % of measured roofline, (2) a lever ≥ 2× the instrument that judges it,
(3) population justifies a week. `est` = inferred, never measured. Every other number carries its source
and read date inline. Byte/token figures scale the measured 3.093 GB at Q2_K/3.16 bpw (`matrix.yaml`) by
bpw, which is an `est` on all rows but the P40's. `§` refers to `docs/` and `research/`.

### 1 — Qwen4-35B-A3B × RTX 3090 24 GB · stage 3

| field | value |
|---|---|
| model + card | Qwen4-35B-A3B (`qwen4exp`) × RTX 3090 24 GB, sm_86, 936 GB/s spec / ~796 `est` (05 §1) |
| population | 769 US-eBay sales/30 d, 2,346 Vast listings at 82 % rented, 0.35-0.39 % Steam (09 §4-5; gpusold + Steam, read 2026-12-12); 26.3 M GGUF downloads in 9 d (HF API, 2026-12-12) |
| fit | GSQ-RCO IQ3_XXS 14.03 GB + q8_0 KV 0.32 GB @32k (10 KiB/token) + 1.5 buffers = 15.9 of 24 GB (11 §8, §28). Q4_K_M measures 21.9 GB @32k with 2.6 GB spare (computingforgeeks, 2026-12) — a +900 MB draft ctx spills it, and the spill costs 7× (09 §22) |
| engine | llama.cpp mainline: 02 §(b) rank 1 — `qwen4exp` kernels, `--moe-cache-mib` and `--spec-type draft-mtp` all land there first. ik_llama.cpp is the 2 GPU-h A/B for its ClassLRU cache policy, not a candidate base |
| gap | contested and therefore `est`: 20.8-21.5 t/s at ollama's shipped defaults = ~12 % of an `est` 166 t/s ceiling at Q4_K_M (computingforgeeks, 2026-12); the one fast published config, 168.6 t/s, is flagged unreconcilable in 09 §Contradictions and implies >100 % of ceiling. Passes rule 1 on the defaults reading, unproven on the best-config one |
| lever | stage 3, two: (a) pack IQ3_XXS not Q4_K_M → 3.18 vs 4.79 GB/token `est`, ceiling 250 vs 166 t/s `est`; (b) MTP depth 1, not the vendor's 3 (+13 % at depth 1 vs +6 % at 3, independent 4090, 02 §B; +22-28 % vendor, 02 Contradictions) |
| instrument | end-to-end ABBA (CAL §3), gated on `nvidia-smi -lgc` exiting 0 (07 §3.2). A 13-25 % `est` effect clears the 5 % WIN line; it clears the 12-14 % cross-session spread only because both arms interleave in one session. Per-shape is the wrong instrument: no kernel changes |
| cost | 4.9 GPU-h × $0.22/h RunPod Community (07 §1.1, page dated 2026-12-03) = **$1.08**, $1.50 with the network volume (EXPERIMENT-2026-12 §4) |
| risk | the reference 168.6 t/s may already be this card's ceiling. Cheap check: S0 only — fingerprint, `-lgc`, one `llama-bench -n 128` on IQ3_XXS and on Q4_K_M, 0.5 GPU-h / $0.11. Stock ≥ 85 % of 250 t/s ends the row there |

### 2 — Qwen4-35B-A3B × RTX 4060 Ti 16 GB (or 5060 Ti 16 GB) · stage 3

| field | value |
|---|---|
| model + card | Qwen4-35B-A3B × RTX 4060 Ti 16 GB (288 GB/s spec / ~250 `est`, 05 §1); the 5060 Ti 16 GB is the same 16 GB wall at 2.74 % Steam, and neither card appears on the RunPod sheet (07 §1.1) |
| population | 2.22 % (4060 Ti) + 2.74 % (5060 Ti) = **4.96 % Steam combined**, ~3× the 3090+4090 class (09 §1-2, Steam Nov 2026 read 2026-12-12); same 26.3 M-download model |
| fit | Q2_K_XL 12.96 GB + 0.32 KV + 1.0 buffers = **14.3 of 16 GB, fits whole at 3.00 bpw** (11 §28). IQ3_XXS does not: 17.2 GB Unsloth, or 14.03 ISTA + 1.3 = 15.3-16.3, i.e. at or over the wall. The pack choice *is* the experiment |
| engine | llama.cpp with `--n-cpu-moe` + `--moe-cache-mib`: 02 §(c) rank 1, the only engine exposing that knob with this control. ExLlamaV3 second (sm_75+, EXL3 2-4 bpw) but JIT-at-import and wheel/torch coupling hurt reproducibility |
| gap | default ships 24.7-30.6 GB of weights at Q4; 20 of 40 layers forced to CPU → 31.9-33.5 t/s (measured on a 12-16 GB card, computingforgeeks 2026-12, via 09 §23) against an `est` 85 t/s ceiling at 250 GB/s and 2.94 GB/token = **~39 %**. Passes rule 1 |
| lever | stage 3: whole-resident Q2_K_XL, then `--moe-cache-mib` (6 GiB recovered 4.4× on a 4090, 09 §23 — a repeated-prompt best case), q8_0 KV, 8k not 32k |
| instrument | end-to-end only, ±5 % after lock; a 2.5× effect is far above it. Per-shape has nothing to measure |
| cost | 5 GPU-h × $0.08/h Vast 4060 Ti, cheapest live (07 §1.2, read 2026-12-12) = **$0.40 `est`** + per-host storage/egress (07 §1.4b). No RunPod SKU for this card (07 §1.1) |
| risk | the 4.4× cache win is a hot-cache, one-repeated-prompt number. Cheap check: 20 **distinct** prompts × 3 configs, 1 GPU-h, before any sweep |
| rule note | **fails condition 3-as-feasibility today**: `bench/rent/provider.sh` exits 2 on `PROVIDER=vast` ("not implemented") and RunPod lists no 16 GB Ada card. Listed for population — it is the largest served-by-nobody class |

### 3 — Qwen4-35B-A3B × RTX 3060 12 GB · stage 3

| field | value |
|---|---|
| model + card | Qwen4-35B-A3B × RTX 3060 12 GB, sm_86, 360 GB/s spec / ~320 `est` (05 §1) |
| population | **3.74 % Steam** — the largest single Ampere desktop share (09 §1, Steam Nov 2026); Vast $0.05/h, cheapest live listing in the whole table (07 §1.2) |
| fit | IQ2_S 11.88 GB (2.75 bpw) + 0.08 KV @8k q8_0 + 1.0 buffers = **12.96 of 12 GB — does not fit clean**; 1-2 layers offloaded or a `Q2_0`/ternary pack is the only way under. 12 GB is the ladder's floor row (11 §28) |
| engine | llama.cpp, with ik_llama.cpp as the A/B for ClassLRU cache policy (02 §(d) rank 1) — only if `qwen4exp` loads in ik, which nobody has measured (02 "Missing evidence") |
| gap | `est` only: same offload default as row 2 → ~30 t/s `est` vs 119 t/s ceiling at 320 GB/s and 2.69 GB/token = **~25 %**. Passes rule 1 by inference, not measurement |
| lever | stage 3: cache policy, KV type, `--n-cpu-moe`. No kernel. 3060 shares sm_86 codegen with the 3090, so nothing card-specific exists to patch (05 §4) |
| instrument | end-to-end ±5 % post-lock; `est` 2-3× effect. Nothing here is per-shape |
| cost | 5 GPU-h × $0.05/h Vast (07 §1.2, 2026-12-12) = **$0.25 `est`**; lane missing, same as row 2 |
| risk | 2.75 bpw is the quality cliff, not a speed problem: IQ2_XS KLD 0.1616 vs 0.0760 at IQ3_XXS, and low-bit variants loop without `min_p`/`presence_penalty` (11 §19, §26). Cheap check: KLD + top-1 on IQ2_S first, 1 GPU-h; if it fails the gate the row dies there, as `hc_ffn` did |

### 4 — Qwen4-35B-A3B × Tesla V100 16 GB · stage 4

| field | value |
|---|---|
| model + card | Qwen4-35B-A3B × Tesla V100 16 GB (SXM2/PCIe), sm_70, 900 GB/s spec / ~780 `est` (05 §1) |
| population | **none exists** — absent from gpusold and gpudojo indices and from RunPod's own sheet (07 §1.1); ~$300 used `est`, $0.23/h RunPod Community (05 §1, 07 §1.2). The weakest row on condition 3 |
| fit | IQ3_XXS 14.03 GB + 0.32 KV + 0.8 buffers = **15.15 of 16 GB**, ~0.8 GB spare; Q2_K_XL 12.96 + 1.1 = 14.1 is the safe arm (11 §28) |
| engine | llama.cpp — the only engine that both runs sm_70 and carries `qwen4exp`: vLLM's floor is CC 7.5, TRT-LLM's is Ampere (02 Table 2). ik_llama.cpp's `pascal-volta.md` is the per-shape ground truth if we need to know what runs on the CPU |
| gap | `est`: llama.cpp's V100 **prefill fell ~80 % from v0.8.0 to v1.0.0 while decode held**, and a V100 fork exists because forcing MMQ "completely removed the performance cliff" (05 §4; llama.cpp issue #32245, 2026-11-14). No decode number for this model on sm_70 exists anywhere |
| lever | stage 4, dispatch: MMQ/prefill path (#32245). Ceiling `est` 245 t/s at 780 GB/s and 3.18 GB/token; the regression is a 2-5× mechanism, i.e. the only one left in the programme that large |
| instrument | per-shape ±2 % on the prefill shapes **plus** pp512 end-to-end; a 2-5× regression clears both by an order of magnitude. Two instruments because a dispatch fix can move one and not the other |
| cost | 6 GPU-h × $0.23/h (07 §1.1, 2026-12-03) = **$1.38**; +10-20 GPU-h ($2.30-4.60) if it becomes kernel work (PROGRAM §5) |
| risk | it is an upstream bug, not a per-card lever — a five-line dispatch fix merges and leaves nothing card-specific to publish. Cheap check: read #32245's bisect, then stock pp512 vs the v0.8.0 commit on the rented card, 0.5 GPU-h |
| rule note | **fails condition 3 (population), listed for mechanism.** If a mechanism this large cannot buy a slot on an unmeasured population, no kernel row ever can |

### 5 — Qwen4-35B-A3B × RTX 5090 32 GB · stage 3, then stage 4 only if FP4 stays under 85 %

| field | value |
|---|---|
| model + card | Qwen4-35B-A3B × RTX 5090 32 GB, sm_120, 1,792 GB/s spec / ~1,550 `est` (05 §1) |
| population | 0.43-0.46 % Steam, but **45 of 120 public Qwen4 benchmark runs are on a 5090** (llm-bench.io 2026-12, via 09 §5) — the most-measured-by-enthusiasts card in the data; $0.69/h RunPod (07 §1.1) |
| fit | IQ4_XS 20.5 GB + 0.32 KV + 1.5 buffers = **22.3 of 32 GB**, 9.7 GB spare; Q4_K_XL 24.7 GB also fits. Fit is not this card's constraint (11 §28) |
| engine | llama.cpp for the GGUF NVFP4/MXFP4 pack (dispatch only landed Apr-Jul 2026, 05 Q8); ik_llama.cpp as A/B — the only engine with native W4A4 NVFP4 on sm120/121 (02 §A). Strata is a vendor-side baseline at 4-6 t/s class on a 5070, not a target |
| gap | 224.0 t/s at 1 draft (Unsloth, vendor, via 02 Contradictions) vs `est` 355 t/s ceiling at 1,550 GB/s and 4.37 GB/token = **63 %** — **fails condition 1 narrowly**, `est` throughout |
| lever | stage 3: NVFP4/MXFP4 pack and FP4 KV (Qwen4 is trained for an NVFP4 KV cache, 02 §A.6). Stage 4 only if stock FP4 lands under 85 %, and the win there is the MoE grouped GEMM |
| instrument | end-to-end ±5 % post-lock. FP4 dispatch gaps are 10-100 % and fit-dependent (05 §4), so a TIE here closes the row rather than prompting a kernel hunt |
| cost | 5 GPU-h × $0.69/h = **$3.45**; $10-15 with 10-20 h of kernel work |
| risk | the FP4 kernel surface moves monthly upstream, so a patch rots and the "bundle" becomes a fork — the exact maintenance failure in PROGRAM §7. Cheap check: one session, stock NVFP4 vs Q4_K_XL at 32k, 0.7 GPU-h / $0.48 |

### 6 — Qwen4-35B-A3B × RTX 4090 24 GB · stage 3 only

| field | value |
|---|---|
| model + card | Qwen4-35B-A3B × RTX 4090 24 GB, sm_89, 1,008 GB/s spec / 857 measured (05 §1, gigagpu 85 %) |
| population | 0.71 % Steam, the largest single 24 GB Ada card in the survey (09 §1, Steam Nov 2026); $0.34/h RunPod (07 §1.1) |
| fit | Q4_K_M 21.9 GB **measured** at 32k with 2.6 GB spare on a 24 GB card (computingforgeeks 2026-12) — fits whole, no offload lane |
| engine | llama.cpp (02 §(b) rank 1). Nothing to A/B: Strata's strength is offload this card does not need, and ExLlamaV3 only pays if we want EXL3's bpw, which is a different product |
| gap | 157.9 t/s measured vs `est` 179 t/s ceiling at 857 GB/s and 4.79 GB/token = **88 %** — **fails condition 1**: there is no kernel story. Passes 2 only via MTP (+13 % at depth 1, 02 §B) |
| lever | stage 3 only: MTP depth (1 beats the vendor-recommended 3 on this card), KV type, and the ollama-defaults spill that costs 8.5× (20.8 vs 177 t/s, 09 §22) |
| instrument | end-to-end ±5 %; MTP's +13 % clears it, KV-type differences under 5 % must be published as TIE, not as a win |
| cost | 4 GPU-h × $0.34/h = **$1.36** |
| risk | everything here is already published by others; the honest deliverable is a ledger-backed reproduction, not a win. Cheap check: diff our intended config against the 177.7 t/s recipe **before** renting — if identical, this is a verification run at 3 GPU-h and nothing more |

---

## Why this order

Order is population × pain × feasibility, where feasibility means **the lane that exists**: `bench/rent/`
speaks RunPod REST v2 only and refuses `vast` outright (`provider.sh:23`), so rows 1, 4, 5, 6 are
executable this week and rows 2-3 are not. The 3090 goes first because it is the only row that is
simultaneously the most liquid used card (769 sales/30 d), the cheapest 24 GB on the sheet ($0.22/h — all six
rows at list total $7.92, less than two hours of a B200 at $5.98/h, 07 §1.1), already spec'd to a runbook (`EXPERIMENT-2026-12.md`), and
carries the largest measured pain that is *not* a kernel problem (the 21.9/24 GB fit margin and its 7×
spill). The 16 GB and 12 GB rows follow because their class is ~14× the 24 GB class (09 §2) and their win
is the one lane the pipeline already automates — they wait on a client, not on evidence. The V100 sits
fourth because its mechanism is the only 2-5× left in the programme and its population is the only
unmeasured one: a $1.38 check can kill it honestly, which is exactly where an unproven population
belongs. The 5090 and 4090 come last because the arithmetic says they will return a TIE — 63 % and 88 %
of roofline — and enthusiasm would have put them at 1 and 2. Two things are **not queued here** because
they are already committed: the P40 MTP A/B (STRATEGY §5.1, half a day, zero rental, our own card) and
the depth/KV sweep in WORKLOG step 14.

## Do not bother

1. **24 GB Ada at Q4_K where the model fits whole.** 4090 measured 88 % of roofline (row 6 arithmetic); 4080/L40S share the codegen with more bandwidth. No gap, no lever, no week.
2. **Anything needing CUDA 13.** Offline compilation for Maxwell/Pascal/Volta was removed; the `50/61/70` targets vanish from `ggml-cuda/CMakeLists.txt` under CUDA 13 (02 §A). Pin 12.9 (PROGRAM §7).
3. **P40 kernel work.** Three refutations: geometry 1.0225/1.0115/0.9975, all CIs straddling 1.0 at ±2 %; launch fusion already upstream at 40.6×/token; `hc_ffn` bf16→q8_0 refused on quality (KLD 0.028168, top-1 94.284 % vs the 98 % bar). 34.9 % is a config/offload number until MTP moves it.
4. **Smaller models that fit whole on 24 GB.** Qwen3.8-27B dense: 49.8 t/s measured against a ~55 t/s ceiling = 90 % (09 §22); gemma-4-26B-A4B: fits whole, no offload lane, 5.8 M downloads (09 §11). 9.4 M downloads does not create headroom.
5. **Pascal capacity cards other than our own.** P100 16 GB never takes MMQ — `MIN_CC_DP4A` gates it and `GGML_CUDA_FORCE_MMQ` does not override (02 §A) — so 732 GB/s is unreachable for quantized matmul, and the 41.7 t/s Strata run (09 §21) needs an engine that ships no Pascal build. M40: no dp4a, 288 GB/s, $8.13/GB, toolchain gone (05 §1).
6. **Strix Halo 128 GB.** Not rentable (07 §1.1-1.2), no unit-sales number exists (09 "Missing evidence"), usable allocation is a BIOS carve-out (~96 of 128 GB, 05 Q13). A volunteer is not a swarm-executable combo.
7. **3060/4060 Ti kernel work.** Same sm_86/sm_89 codegen as the 3090/4090 (05 §4). Their population earns a stage-3 row; nothing about them earns a patch.
8. **DeepSeek V4 and every 671B-class tag.** Fails fit on every SKU ≤ A100 80 GB, so feasibility kills it before population is counted (09 §5).

## Prerequisite work for rows 1-2 — no GPU needed

**Row 1 (3090), ~4 h agent time, $0:**

1. **Pack.** Either fetch ISTA's GSQ-RCO IQ3_XXS (14.03 GB on GPU, ships `rco-allocation.txt`) and verify every shard — shard 2 was missing on 2026-12-12 (11 §8) — or build locally: `llama-quantize --target-bpw 3.25` with an imatrix (CPU, 10-20 min, 11 §5). sha256 either way, and record which one is in the bundle: nominal quant names are not comparable across uploaders (11 Contradictions).
2. **MTP sidecar.** `mtp-Qwen4-35B-A3B-Q8_0.gguf`, 2.01 GB (PROGRAM §3). Confirm `plan_spec.mtp` and `common/arg.cpp:274-388` in the fork; a `-ngl 0` CPU load proves the sidecar wires up without a card.
3. **Build.** Generic-arm sm_86 binary. Note the gate: the three geometry constants compile only under `__CUDA_ARCH_LIST__ == 610`, so a modern-arch build silently takes the generic table (`mmvq.cu:719`) — port them to the base arm first (EXPERIMENT §2, G0, 1-2 h) or H1 is not runnable on the 3090 at all.
4. **Config.** `combos/3090-qwen4-35b-a3b/engine-args.txt` from `combos/TEMPLATE/`; derive the roofline with `tools/gguf_info.py --bw=796` → 250 t/s `est`; write the arm list (IQ3_XXS vs Q4_K_M × MTP 0/1). Gate values cannot be copied: `expected.json` ppl band, `ops_min` and `kld_max` are P40 numbers and re-derive on the card (EXPERIMENT §5).

**Row 2 (4060 Ti 16 GB), ~3 h agent time, $0:**

1. **Lane.** Implement `PROVIDER=vast` in `bench/rent/provider.sh` (today: exit 2) with the price table from 07 §1.2 and a host allowlist, or accept that rows 2-3 block until a 16 GB card is in hand. Code only.
2. **Packs.** Q2_K_XL 12.96 GB as the whole-resident arm, IQ3_XXS 14.03 GB as the does-not-fit control; sha256 both.
3. **Prompt suite.** 20 distinct prompts, authored offline. This is the falsifier for the 4.4× cache claim, so it must be written before the card is rented, not after.
4. **Build + grid.** sm_89 binary (`-DCMAKE_CUDA_ARCHITECTURES=89`, compile is CPU work) and the sweep table `--n-cpu-moe 0/2/4/8` × `--moe-cache-mib 0/1/2/4/6` as data, so the rented hour is measurement rather than editing.
