# Research: GPU card matrix for local-LLM kernel optimization (Dec 2026)

*Compiled 2026-12-12. US street/rental prices. **est** = researcher estimate, not a fetched quote.*

## Summary

The 2026 DRAM/GDDR7 shortage decoupled $/GB from architecture age: a used P40 (24 GB, $330) is $13.75/GB while a used 5090 is $206/GB and a used 3090 rose to $1,699. For a 20–24 GB working set the bandwidth-per-dollar leaders are **P100 ($0.33 per GB/s), V100-16 (~$0.33 est), Arc B580 ($0.55), M40 ($0.68)** — not the RTX 40/50 stack. The three targets that maximize population × headroom × existing code are **RTX 3090 24 GB, Tesla P40 24 GB (owned), RTX 4090 24 GB**, with the A5000 24 GB as the cheapest rental proxy ($0.16/hr). Headroom is concentrated where hardware shipped before kernels did: Pascal/Volta, Ada FP8, Blackwell FP4. Ampere/Ada consumer cards in llama.cpp Q4 and Hopper in vLLM are saturated.

## 1. The matrix

Price source codes, all collected **2026-12-12**:
**[A]** cresvament eBay index, median *asking* price — https://cresvament.com/used-gpu-prices (+/used-datacenter-gpu-prices, /used-workstation-gpu-prices)
**[B]** RunPod API snapshot via computeprices — https://computeprices.com/providers/runpod
**[C]** Lambda via computeprices — https://computeprices.com/providers/lambda
**[D]** LLM Configurator hardware DB (street/new) — https://llmconfigurator.com/en/hardware
**[E]** Vast.ai SKU page — https://vast.ai/pricing/gpu/…
**[F]** estimate

| Card | Arch / SM (gfx) | VRAM | BW spec | BW measured | fp16 / bf16 | int8 / DP4A | TC | Used $ [src] | $/GB | New $ | $/GB/s | Rent $/h (SKU) | Power | Quirk | Pop (est) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Tesla M40 | Maxwell GM200, sm_52 | 24 GB GDDR5 | 288 GB/s | ~250 est | no HW fp16 | no | none | $195 [A] | $8.13 | EOL | $0.68 | not listed | 250 W passive | Q1 | low |
| Tesla P100 16GB | Pascal GP100, sm_60 | 16 GB HBM2 | 732 GB/s | ~600 est | fp16 2:1, 19 TF; no bf16 | **no DP4A** | none | $240 [A] | $15.00 | EOL | **$0.33** | $0.07 (`TESLA-P100`) [E] | 250 W passive | Q1,Q3 | medium |
| Tesla P40 | Pascal GP102, sm_61 | 24 GB GDDR5 | 346 GB/s | **253** (own bench) | fp16 1/64, 0.18 TF | DP4A 47 TOPS | none | $330 [A] | $13.75 | EOL | $0.95 ($1.30 meas) | none — 0 offers [E] | 250 W passive | Q1,Q2 | med-high |
| Tesla T4 | Turing TU104, sm_75 | 16 GB GDDR6 | 320 GB/s | ~280 est | fp16 65 TF; no bf16 | DP4A 130 TOPS | g2 | $479 [A] | $29.94 | EOL | $1.50 | ~$0.20 est | 70 W slot | Q4 | medium |
| Tesla V100 16GB | Volta GV100, sm_70 | 16 GB HBM2 | 900 GB/s | ~780 est | fp16 TC 125 TF; no bf16 | DP4A 62 TOPS | g1 | ~$300 [F] | ~$18.75 | EOL | ~$0.33 | $0.23 (`Tesla V100`) [B] | 250 W passive | Q1,Q5 | low-med |
| Tesla V100 32GB | Volta GV100, sm_70 | 32 GB HBM2 | 900 GB/s | ~780 est | as above | as above | g1 | ~$600 [F] | ~$18.75 | EOL | ~$0.67 | $0.23 [B] (16 GB SKU) | 250 W passive | Q1,Q5 | low |
| RTX 3060 12GB | Ampere GA106, sm_86 | 12 GB GDDR6 | 360 GB/s | ~320 est | fp16 TC, bf16 | DP4A 25 TOPS | g3 | $350 [A] | $29.17 | ~$330 [F] | $0.97 | ~$0.10 [F] | 170 W | — | very high |
| RTX 4060 Ti 16GB | Ada AD106, sm_89 | 16 GB GDDR6 | 288 GB/s | ~250 est | fp16 44 TF, fp8 TC | DP4A 44 TOPS | g4 | $700 [A] | $43.75 | ~$600 [F] | $2.43 | ~$0.25 [F] | 165 W, x8 | Q6 | medium |
| RTX 4070 12GB | Ada AD104, sm_89 | 12 GB GDDR6X | 504 GB/s | ~440 est | fp16 58 TF, fp8 | DP4A 58 TOPS | g4 | $701 [A] | $58.42 | ~$550 [F] | $1.39 | $0.19 (4070 Ti) [B] | 200 W | — | high |
| RTX 4070 Ti Super | Ada AD103, sm_89 | 16 GB GDDR6X | 672 GB/s | ~580 est | fp16 88 TF, fp8 | yes | g4 | $1,170 [A] | $73.13 | ~$800 [F] | $1.74 | $0.19 [B] | 285 W | — | medium |
| RTX 4080 16GB | Ada AD103, sm_89 | 16 GB GDDR6X | 717 GB/s | ~620 est | fp16 97 TF, fp8 | yes | g4 | $1,299 [A] | $81.19 | ~$1,000 [F] | $1.81 | $0.27 (`RTX 4080`) [B] | 320 W | — | medium |
| RTX 4090 24GB | Ada AD102, sm_89 | 24 GB GDDR6X | 1,008 GB/s | **~857** (85%) | fp16 165 TF, fp8 330 | yes | g4 | $3,200 [A] | $133.33 | ~$2,574 [D] | $3.17 | $0.34 (`RTX 4090`) [B] | 450 W | Q7 | high |
| RTX 5090 32GB | Blackwell GB202, sm_120 | 32 GB GDDR7 | 1,792 GB/s | ~1,550 est | fp16 ~210 TF, fp4 TC | yes | g5 | $6,600 [A] | $206.25 | ~$4,700 [D] | $3.68 | $0.69 (`RTX 5090`) [B] | 575 W | Q7,Q8 | medium |
| RTX A4000 16GB | Ampere GA104, sm_86 | 16 GB GDDR6 | 448 GB/s | ~390 est | fp16 TC, bf16 | yes | g3 | $1,000 [A] | $62.50 | EOL | $2.23 | $0.17 (`RTX A4000`) [B] | 140 W 1-slot | — | medium |
| RTX A5000 24GB | Ampere GA102, sm_86 | 24 GB GDDR6 | 768 GB/s | ~660 est | fp16 TC, bf16 | yes | g3 | $2,250 [A] | $93.75 | EOL | $2.93 | **$0.16** (`RTX A5000`) [B] | 230 W | — | medium |
| RTX A6000 48GB | Ampere GA102, sm_86 | 48 GB GDDR6 | 768 GB/s | ~660 est | fp16 310 TF, bf16 | yes | g3 | $4,300 [A] | $89.58 | ~$5,899 [D] | $5.60 | $0.33 [B] / $1.09 [C] | 300 W | Q9 | medium |
| L4 24GB | Ada AD104, sm_89 | 24 GB GDDR6 | 300 GB/s | ~250 est | fp16 121 TF, fp8 | yes | g4 | $4,000 [A] | $166.67 | EOL | $13.33 | $0.69 (`L4`) [B] | 72 W 1-slot | Q10 | medium |
| L40S 48GB | Ada AD102, sm_89 | 48 GB GDDR6 | 864 GB/s | ~730 est | fp16 733 TF, fp8 1,466 | yes | g4 | $9,830 [A] | $204.79 | $7,499 [D] | $11.38 | $0.79 (`L40S`) [B] | 350 W | Q10,Q11 | medium |
| A10G 24GB | Ampere GA102, sm_86 | 24 GB GDDR6 | 600 GB/s | ~520 est | fp16 125 TF | yes | g3 | not sold used | — | EOL | — | $0.59 (A40 proxy) [B] / $1.29 (A10) [C] | 150 W | Q11 | medium |
| RTX PRO 6000 Blackwell | Blackwell GB202, sm_120 | 96 GB GDDR7 ECC | 1,792 GB/s | ~1,550 est | fp16 ~252 TF, fp4 | yes | g5 | new-only | — | $8,565 [D] | $4.78 | $1.64 (`RTX PRO 6000`) [B] | 600 W | Q7 | low-med |
| RTX PRO 6000 Max-Q | Blackwell GB202, sm_120 | 96 GB GDDR7 ECC | 1,792 GB/s | ~1,450 est | as above | yes | g5 | new-only | — | ~$8,300 [F] | $4.63 | $1.64 [B] | 300 W | Q7 | low |
| A100 40GB PCIe | Ampere GA100, sm_80 | 40 GB HBM2 | 1,555 GB/s | ~1,300 est | fp16 312 TF, bf16 | yes | g3 | $4,490 [A] | $112.25 | EOL | $2.89 | $1.00 (`A100 SXM 40GB`) [B] | 250 W | — | high (cloud) |
| A100 80GB PCIe | Ampere GA100, sm_80 | 80 GB HBM2e | 1,935 GB/s | ~1,650 est | as above | yes | g3 | $11,304 [A] | $141.30 | $15,000 [D] | $5.54 | $1.19 (`A100 PCIe 80GB`) [B] | 300 W | — | high (cloud) |
| H100 PCIe | Hopper GH100, sm_90 | 80 GB HBM3 | 2,000 GB/s | ~1,750 est | fp16 756 TF, fp8 | yes | g4+ | n/a | — | $25,000 [D] | — | $1.99 (`H100 PCIe`) [B] | 350 W | — | cloud |
| H100 SXM | Hopper GH100, sm_90 | 80 GB HBM3 | 3,350 GB/s | ~2,900 est | fp16 989 TF, fp8 3,958 | yes | g4+ | n/a | — | ~$30,000 [F] | — | $2.69 (`H100 SXM`) [B] / $4.59 [C] | 700 W | — | cloud |
| H200 SXM | Hopper GH100, sm_90 | 141 GB HBM3e | 4,800 GB/s | ~4,100 est | as H100 | yes | g4+ | n/a | — | n/a | — | $3.59 (`H200 SXM`) [B] | 700 W | — | cloud |
| B200 | Blackwell GB100, sm_100 | 180 GB HBM3e | 8,000 GB/s | ~6,800 est | fp4 ~9 PF dense | yes | g5 | n/a | — | n/a | — | $5.98 (`B200`) [B] / $7.69 [C] | ~1,000 W | Q12 | cloud |
| GB200 (NVL72, /GPU) | Blackwell + Grace | 186 GB/GPU | 8,000 GB/s | ~6,800 est | as B200 | yes | g5 | n/a | — | n/a | — | $8.00–$27.04, median $13.25 [12-12] | rack | Q12 | cloud |
| Strix Halo / Radeon 8060S | Zen5+RDNA3.5, gfx1151 | 128 GB unified | 256 GB/s | **~215** (84%) | fp16/bf16 ROCm; no fp8 TC | int8 126 TOPS (incl. NPU) | none | n/a (box) | — | ~$2,500–3,500 [F] | ~$11.7 | not rentable | 120–140 W | Q13 | growing |
| DGX Spark / GB10 | Blackwell GB10, sm_121 | 128 GB unified | 273 GB/s | ~240 est | fp4 yes | yes | g5 small | n/a | — | $4,699 [D] | $17.21 | not rentable | 140 W | Q13 | low-med |
| RX 7900 XTX | RDNA3 Navi31, gfx1100 | 24 GB GDDR6 | 960 GB/s | ~830 est | fp16 61 TF | int8 123 TOPS | none | $1,300 [A] | $54.17 | $999 [D] | $1.35 | ~$0.25 [F] | 355 W | Q14 | medium |
| RX 9070 XT | RDNA4 Navi48, gfx1201 | 16 GB GDDR6 | 640 GB/s | ~560 est | fp16 97 TF | int8 155 TOPS | none | $850 [A] | $53.13 | $599 [D] | $1.33 | ~$0.25 [F] | 304 W | Q14 | medium |
| Intel Arc B580 | Xe2 BMG-G21 | 12 GB GDDR6 | 456 GB/s | ~380 est | fp16 XMX, bf16 | int8 XMX 228 TOPS | XMX | n/a | — | $249 [D] | $0.55 | ~$0.15 [F] | 190 W | Q15 | low-med |
| Intel Arc Pro B60 | Xe2 BMG-G21 | 24 GB GDDR6 | 456 GB/s | ~380 est | fp16 XMX | int8 ~197 TOPS | XMX | n/a | — | ~$550 [F] | $1.21 | ~$0.25 [F] | ~200 W, SR-IOV | Q15 | low |
| Intel Arc Pro B70 | Xe2 BMG-G31 | 32 GB GDDR6 | 608 GB/s | ~500 est | as above | as above | XMX | n/a | — | $949 [D] | $1.56 | ~$0.35 [F] | ~250 W [F] | Q15 | very low |
| Apple M3 Max | ARM, Metal | 96–128 GB unif. | 400 GB/s | ~330 est | fp16/bf16 simdgroup | int8 MLX only | none | n/a | — | system | $1.00 | not rentable | 40–60 W GPU | Q16 | high |
| Apple M4 Max | ARM, Metal | up to 128 GB | 546 GB/s | ~450 est | as above | as above | none | n/a | — | $3,999 (48 GB) [D] | $0.73 | not rentable | 60 W GPU | Q16 | high |
| Apple M5 Max | ARM, Metal | up to 128 GB | 614 GB/s | ~500 est | as above | as above | none | n/a | — | $2,499 (36 GB) [D] | $0.41 | not rentable | 60 W GPU | Q16 | growing |
| Apple M3 Ultra | ARM, Metal | up to 512 GB | 819 GB/s | ~680 est | as above | as above | none | n/a | — | system | ~$4.88 [F] | not rentable | ~120 W | Q16 | low |
| Apple M5 Ultra | ARM, Metal | up to 512 GB | **1,229 GB/s** | ~1,000 est | as above | as above | none | n/a | — | from $5,499 [D] | $4.47 | not rentable | ~140 W | Q16 | low (new) |

**Quirks.** Q1 passive server card — needs blower shroud or front-to-back chassis, no fan control, throttles silently in a desktop. Q2 P40: no bf16, fp16 at 1/64 of fp32 (a trap), int8/DP4A or fp32 only, needs above-4G decoding. Q3 P100: sm_60 has **no DP4A**; only fp16 (2:1) is fast, which llama.cpp doesn't use for quantized matmul. Q4 T4 slot-powered, throttles under sustained prefill, no bf16. Q5 V100: HBM2 CoWoS failures under thermal cycling; SXM2 needs a carrier board. Q6 4060 Ti: x8 lanes only. Q7 12VHPWR/12V-2x6; power-limit to ~80% for 24/7 with near-zero loss (bandwidth-bound). Q8 5090 FP4: llama.cpp only got real NVFP4/MXFP4 GEMM dispatch Apr–Jul 2026. Q9 A6000 300 W blower, non-standard EPS pinout. Q10 L4/L40S: no NVLink, passive, need ≥1.5 m/s airflow. Q11 no realistic local ownership (1–2 used listings at absurd prices). Q12 SXM/baseboard only. Q13 unified memory is a BIOS carve-out; a single allocation typically gets 96 of 128 GB untuned, and the CPU shares the bus. Q14 ROCm/HIP for fast paths; Vulkan and ROCm trade wins by phase. Q15 SYCL; historically far below hardware capability. Q16 no CUDA, no fp8/int8 tensor path — quantized math dequantises to fp16.

## 2. Bandwidth per dollar

Spec bandwidth per dollar (**$ per GB/s**, lower better): **P100 $0.33** → V100-16 ~$0.33 → M5 Max (36 GB cfg) $0.41 → **B580 $0.55** → **M40 $0.68** → M4 Max $0.73 → **P40 $0.95 ($1.30 on measured 253 GB/s)** → **3060 $0.97** → Arc B60 ~$1.21 → 9070 XT $1.33 → 7900 XTX $1.35 → 4070 $1.39 → T4 $1.50 → B70 $1.56 → 4070 Ti Super $1.74 → 4080 $1.81 → A4000 $2.23 → 4060 Ti $2.43 → A100-40 $2.89 → A5000 $2.93 → **4090 $3.17** → **5090 $3.68** → M5 Ultra $4.47 → RTX PRO 6000 $4.78 → A6000 $5.60 → A100-80 $5.54 → L40S $11.38 → Strix Halo ~$11.7 → L4 $13.33 → DGX Spark $17.21.

Capacity per dollar (**$/GB**): M40 **$8.13** → P40 $13.75 → P100 $15.00 → V100 ~$18.75 → B580 $20.75 → Strix Halo box ~$23 → Arc B60 ~$23 → 3060 $29.17 → T4 $29.94 → 4060 Ti $43.75 → 4070 $58.42 → 4070 Ti Super $73.13 → 4080 $81 → A6000 $89.58 → RTX PRO 6000 $89.23 → A5000 $93.75 → A100-40 $112 → 4090 $133 → A100-80 $141 → L4 $167 → L40S $205 → **5090 $206 (worst)**.

**Inference:** the shortage made the newest cards the worst capacity deals. A P40 is 20× cheaper per GB than a 5090 at 13% of its bandwidth. Any program targeting 20–24 GB working sets and the population that *owns* hardware should treat the Pascal/Ampere used market as primary, not Blackwell.

## 3. Three most likely targets for a 20–24 GB working set

Framing correction first: Qwen4-35B-A3B at **Q4_K_M is 30.64 GB on disk, ~32.8 GB resident** (weights 30.64 + KV 1.4 + overhead 0.8; localmodel.run, 2026-12-12). A 20–24 GB working set therefore means **Q3_K_M (17.1 GB) plus a 16–32 k KV cache**, or Q4 on a 32 GB card. The 24 GB tier is decisive: cheapest hardware that holds Q3 weights with long context.

1. **RTX 3090 24 GB** — 936 GB/s, $1,699 used [A], $0.22/hr [B]. Largest installed base of any 24 GB card; dual-3090 48 GB is the canonical homelab build; cheapest *fast* 24 GB rental. Community expectations are calibrated here, so a measured win is credible. Weakness: sm_86 in llama.cpp already runs ~85% of bandwidth, so wins must come from prefill/attention, not the GEMV.
2. **Tesla P40 24 GB** — 346 GB/s spec / 253 measured, $330 [A], not rentable. We own the fork, harness (`tools/p40-matvec`, ~7 s/iteration), gate, and a documented **+36% decode / +45–61% at 16 k**. Smaller population, but exactly the people who need help (cheap 24 GB, passive, no bf16, crippled fp16). Highest headroom of any 24 GB card: 73% of spec bandwidth, 36% already proven recoverable.
3. **RTX 4090 24 GB** — 1,008 GB/s, $3,200 [A], $0.34/hr [B]. De-facto consumer inference standard and largest Western 24 GB population; every engine benchmarks on it. Thinner llama.cpp headroom, real FP8/prefill headroom (vLLM reaches ~85% at FP8, ~78% at 32B AWQ).

**Why the others lost:** A5000 24 GB is the best *experiment* card ($0.16/hr, 768 GB/s, 230 W) but barely owned. L4 is capacity-priced ($167/GB) at 300 GB/s. Arc Pro B60 is the cheapest new 24 GB (~$550) with real headroom but a tiny population. 7900 XTX ($1,300, 960 GB/s) is the AMD answer, but ROCm's llama.cpp path is both the opportunity and the support burden.

**Inference:** do 3090 (population), P40 (owned + biggest win), 4090 (credibility). If a fourth: A5000, because it shares sm_86 codegen with the 3090 and $0.16/hr makes combined iteration cheaper than either alone.

## 4. Technically interesting vs saturated

| Family | Evidence | Magnitude |
|---|---|---|
| Pascal P40/P100/M40 (sm_6x) | Our fork: +36% decode, +45–61% at 16 k; P40 at 73% of spec BW | **30–60%** |
| Volta V100 (sm_70) | llama.cpp issue #32245 (2026-11-14): prefill fell **~80%** from v0.8.0→v1.0.0 while decode held. GV100/CMP-100 report: default dispatch so slow that forcing MMQ "completely removed the performance cliff". A V100-specific fork exists because upstream is weak. | **2–5× prefill** |
| Ada FP8 (L4, L40S, 4090, 4080, 4060 Ti) | Block-FP8 on Ada doesn't use FP8 tensor cores in vLLM — falls back to Marlin (16-bit). A hand-written sm_89 blockwise kernel went from "4× too slow" to **1.42× faster**; cutlass still excludes SM89 (vLLM #58241). | **1.4–4× prefill** |
| Blackwell FP4 (5090, RTX PRO 6000, B200, GB200) | NVFP4/MXFP4 GEMM dispatch only landed Apr–Jul 2026; early measured gain ~13% vs a 115% headline. v0.7.0 MoE cache: 5090 30.8→67.8 tok/s on a 93.7 GiB model, but "models that already fit in VRAM gain exactly nothing." | **10–100%, fit-dependent** |
| Strix Halo (gfx1151) | 256 spec vs **~215 GB/s** measured. No single fastest backend: ROCm wins prefill, Vulkan sometimes wins decode, same commit. | **15–20%** |
| Intel Arc | Oct 2026 PR doubled decode, but only for MXFP4 MoE; dense Q4_K leaves XMX mostly idle. | **up to 2× MoE** |
| RDNA3/4 | ROCm vs Vulkan phase split; v0.7.0 notes "AMD cards can get slower." | **10–30%, high variance** |

**Saturated:** 3090/4090 in llama.cpp Q4_K (85–90%+ of the ceiling); 4090 in vLLM FP8 dense (85%, 78% at 32B AWQ — a serving-stack win, not a GEMV one); A100/H100 in vLLM/TensorRT-LLM (the most optimized combinations in existence — use as reference ceilings, not targets); 3060 (same sm_86 codegen as the 3090, nothing card-specific; its value is population); Apple Silicon (MLX already near the bandwidth roof, no fp8/int8 tensor path to unlock — interesting only above 128 GB, where capacity, not kernels, binds).

**Inference:** highest expected value is where the architecture is new to the compiler, not where the card is new to the market. sm_70 prefill, sm_89 block-FP8 and sm_120 FP4 are all "hardware shipped, kernels didn't". Pascal is the same story one generation older, and we already banked 36% there.

## 5. Rental economics

A real iteration is not one hour: image pull + CUDA build (10–25 min) + gate (~5 min) + interleaved A/B bench (20–40 min) + teardown. Budget **3 h billed per iteration**. RunPod bills per second with 20–30 s cold starts; Vast is per-hour.

| Rental SKU | $/h [src] | 1 h | 3 h iteration | $/GB-VRAM-h | Note |
|---|---|---|---|---|---|
| `TESLA-P100` (Vast) | $0.07 [E] | $0.07 | $0.21 | $0.0044 | 8 offers, marketplace host |
| `RTX A5000` | **$0.16** [B] | $0.16 | $0.48 | $0.0067 | cheapest 24 GB; sm_86 |
| `RTX A4000` | $0.17 [B] | $0.17 | $0.51 | $0.0106 | 16 GB |
| `RTX 3090` | $0.22 [B] | $0.22 | $0.66 | $0.0092 | the 24 GB workhorse |
| `Tesla V100` | $0.23 [B] | $0.23 | $0.69 | $0.0144 | sm_70; no 32 GB SKU |
| `RTX 4090` | $0.34 [B] | $0.34 | $1.02 | $0.0142 | |
| `RTX A6000` | $0.33 [B] | $0.33 | $0.99 | $0.0069 | cheapest 48 GB per GB-h; Lambda $1.09 [C] |
| `RTX 5090` | $0.69 [B] | $0.69 | $2.07 | $0.0216 | FP4 territory |
| `L4` | $0.69 [B] | $0.69 | $2.07 | $0.0288 | |
| `L40S` | $0.79 [B] | $0.79 | $2.37 | $0.0165 | 48 GB Ada, FP8 headroom |
| `RTX PRO 6000` | $1.64 [B] | $1.64 | $4.92 | $0.0171 | 96 GB |
| `A100 SXM 40GB` | $1.00 [B] | $1.00 | $3.00 | $0.0250 | |
| `A100 PCIe 80GB` | $1.19 [B] | $1.19 | $3.57 | $0.0149 | Secure Cloud $2.09 |
| `H100 PCIe` | $1.99 [B] | $1.99 | $5.97 | $0.0249 | |
| `H100 SXM` | $2.69 [B] | $2.69 | $8.07 | $0.0336 | |
| `H200 SXM` | $3.59 [B] | $3.59 | $10.77 | $0.0255 | 141 GB |
| `B200` | $5.98 [B] | $5.98 | $17.94 | $0.0332 | Community out of stock at snapshot |
| GB200 NVL72 /GPU | $13.25 median [12-12] | $13.25 | $39.75 | $0.0712 | 3 providers; $8.00–$27.04 spread |

**Rental-testable only:** H100 SXM/PCIe, H200, B200, GB200/GB300, A100 SXM, and L40S/L4 in practice (used supply is 1–2 listings at 2–3× rental-equivalent). No asset left behind, so touch them only if the model needs >48 GB. **Buy-only:** P40 (Vast shows **zero** offers), M40, Strix Halo boxes, Apple Silicon — the mirror image: the cheapest 24 GB hardware is exactly what you can't rent. Our P40's per-iteration cost is electricity.

**Inference:** one 3 h iteration across the three targets costs **$0 (P40) + $0.66 (3090) + $1.02 (4090) ≈ $1.68**, versus $17.94 for a single B200 iteration. The cost argument for old cards is that you can afford ~10× more interleaved A/B runs — which is exactly what this program's quality bar (same-session A/B, cold cards, clock/temp reported) purchases.

## Contradictions

1. **New-vs-used inversion.** 5090: eBay $6,600 [A] vs $4,700 [D] vs $2,499 (Hardware Corner, Dec 2025). Three regimes: current asking, stale street, pre-shortage MSRP. Same for 4090 ($3,200 [A] vs $2,574 [D]) and 3090 ($1,699 [A] vs $1,499 [D]).
2. **Qwen4-35B-A3B parameter count.** localmodel.run says 35B total / 3B active; the HuggingFace snippet describes a **57B** image-text model at the same path. The 30.64 GB Q4_K_M file fits neither estimate (35B@4.5 bpw ≈ 20 GB). **Plan from 30.64/32.8 GB, not from "35B".**
3. **Is the 4090 saturated?** 85% of bandwidth at FP8 and 78% at 32B AWQ (gigagpu) vs ~90%+ implied by llama.cpp Q4 community numbers. Both true: engine- and quant-dependent.
4. **A100 80 GB bandwidth** quoted as 1,935 (PCIe, [D]) and 2,039 (SXM, NVIDIA). Matrix uses PCIe, the rentable/used SKU.
5. **L4 used price** $4,000 (2 listings [A]) is implausible for a 300 GB/s 72 W card — thin-supply artifact, not used in ranking.

## Missing evidence

- **Measured bandwidth is mostly estimated.** Only P40 (253, own harness), 4090 (~857, gigagpu percentage) and Strix Halo (~215, datahardware.ai) are grounded; the rest are spec × typical efficiency. Biggest gap; a per-card `bwprobe` closes it for <$5 on rentals.
- **Used prices are asking medians, not sold** (the index says so). HardwareSwap/Reddit sold data was not retrievable; expect sold 5–15% under asking.
- **Population is inferred, not counted** — no 2026 hardware census found. Proxy: used-listing counts visible in [A] (3060 79, 3090 60, 4090 35, P40 7, A6000 4) plus rental supply. Treat the column as ordinal.
- **V100 16/32 GB used prices** could not be fetched (absent from the indices; eBay search returned noise). ~$300/~$600 are estimates, and the top-3 $/GB/s ranking depends on them.
- **M5 Ultra 512 GB config price** unknown (only "from $5,499"), so large-memory $/GB is uncomputed.
- **B60/B65 street prices** estimated; only B70's $949 [D] is sourced. T4/A10G/3060/4060 Ti rental rates are proxies.
- **GB200 NVL72** per-GPU-hour varies 3.3× ($8.00–$27.04); no single planning number is defensible.

## Sources

- **Kept:** cresvament used-GPU index (gaming/workstation/datacenter) — https://cresvament.com/used-gpu-prices — only dated, methodologically documented eBay series fetchable; explicitly asking prices.
- **Kept:** computeprices RunPod/Lambda — https://computeprices.com/providers/runpod — API-sourced, stamped 2026-12-12, exact SKU names, Secure/Community split.
- **Kept:** Vast.ai SKU pages — https://vast.ai/pricing/gpu/TESLA-P40 — proves buy-only vs rent-only; supplies legacy specs.
- **Kept:** LLM Configurator hardware DB — https://llmconfigurator.com/en/hardware — broadest single-page spec + street price table; cross-check for 2026 SKUs (B65/B70, PRO 4500/5000, M5 family).
- **Kept:** Hardware Corner GPU ranking — https://www.hardware-corner.net/gpu-ranking-local-llm/ — measured llama.cpp tok/s at 16/32/65/131 k; prices stale, throughput best-available.
- **Kept:** gigagpu 4090 prefill/decode — https://gigagpu.com/rtx-4090-24gb-prefill-decode-benchmark/ — only source with explicit "% of theoretical bandwidth" per quant.
- **Kept:** datahardware.ai Strix Halo — https://datahardware.ai/blog/strix-halo-memory-bandwidth-2026 — 256 vs ~215 GB/s.
- **Kept:** llama.cpp #32245 — https://github.com/ggml-org/llama.cpp/issues/32245 — V100 prefill regression; primary sm_70 headroom evidence.
- **Kept:** amankarki blockwise-FP8-Ada — https://amankarki.hashnode.dev/blockwise-fp8-ada-kernel-4x-too-slow — primary unused-Ada-FP8 evidence. vLLM #58241 — https://github.com/vllm-project/vllm/issues/58241 — SM89 exclusion.
- **Kept:** localmodel.run Qwen4-35B-A3B — https://localmodel.run/model/qwen4-35b-a3b — quant sizes, KV math.
- **Kept:** Intel Arc Pro B60 datasheet — https://www.intel.com/content/dam/www/central-libraries/us/en/documents/2026-03/datasheet-b60-gpu.pdf — 24 GB, 456 GB/s, 160 XMX.
- **Kept:** NVIDIA H200 page — https://www.nvidia.com/en-us/data-center/h200/ (141 GB, 4.8 TB/s); RunPod B200 article — https://www.runpod.io/articles/guides/nvidia-b200 (180 GB, 8 TB/s); Apple newsroom M5 Mac Studio — https://www.apple.com/newsroom/2026/08/apple-introduces-new-mac-studio-with-m5-max-and-m5-ultra/ (512 GB, 1.2 TB/s).
- **Deprioritized:** TechPowerUp GPU database — returned empty bodies to the fetcher (151 chars); specs cross-checked via Vast + [D] instead.
- **Deprioritized:** gpuperhour.com Vast page — renders "$0.00", broken rounding.
- **Deprioritized:** hardware-corner/compute-market/spheron posts quoting 5090 at $2,499 — stale; kept only for throughput.
- **Rejected:** allegro/alza/kaufland listings — CZK retail, mostly not these SKUs.

## Next steps

1. **Replace estimates with measurements:** 60 s `nvbandwidth`/`bwprobe` on 3090 ($0.22), A5000 ($0.16), 4090 ($0.34), L4 ($0.69), L40S ($0.79), RTX PRO 6000 ($1.64) — under $5 total, and it fixes the weakest column.
2. **Settle 3090 vs 4090 priority** with measured effective GB/s in llama.cpp Q4_K_M at 16 k on Qwen4 Q3_K_M. If the 3090 is already ≥85% of 936 GB/s, promote the A5000 (same sm_86 codegen, $0.16/h) into slot 3.
3. **Verify Qwen4-35B-A3B's real parameter count and GGUF layout** (35B vs 57B) before fixing a quant ladder — the 30.64 GB Q4 file changes what "20–24 GB" means.
4. **Confirm V100 16/32 GB sold prices** via HardwareSwap/Discord; the top of the $/GB/s ranking rests on two estimates.
