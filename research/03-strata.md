# Strata — engine survey for the kernel-kraker program

Read at `~/pkgs/src/Strata` (v0.2.9 app / engine 0.1.55, `AGENTS.md:1`). All line numbers are from this tree.
Verdict up front: Strata is a **GGUF engine with its own kernels and its own model-family backends**, MIT
licensed, with genuinely measured Pascal/Volta/AMD kernel work — including **four sm_61 (P40) changes already
merged and on by default**. It is the stronger base for a 35B-A3B MoE on a P40; for a 3090/4090 it is roughly
at parity with llama.cpp and much less proven on Ada.

---

## 1. What Strata is, precisely

**A GGUF loader plus its own kernels. Not an HF/safetensors runtime.** The reader is
`include/strata/artifact/gguf_reader.hpp`; the tokenizer, chat template, quant blocks and tensor directory all
come from the GGUF. Safetensors appear only in Python prep tools (`tools/mtp_fetch.py`,
`tools/nvfp4_local_pack.py`, `setup.py`), never in the C++ path. The Qwen3.6 driver says it plainly: "weights
straight from the GGUF: dense Q8_0 / K-quant matrices in their blocks (native MMVQ) … the routed experts
repacked at load into native expert blobs" (`src/qwen35/q36_engine.cu:6-9`).

Three pieces are borrowed rather than written: llama.cpp's ggml for the CPU-side i-quant dots and the MTMD
vision encoder (`third_party/ggml/LICENSE:1`, `docs/DETAILS.md:1312-1318`), Project Maya's DeepSeek engine
(`third_party/project-maya/NOTICE.md`), and ggml's CUDA i-quant dot products *transcribed* into
`src/kernels/cuda/iq_kernels.cu` (7,064 lines, `docs/DETAILS.md:1315`).

### Families with hand-written kernels

| Family | GGUF arch | Engine path | Size |
|---|---|---|---|
| Qwen3.8-Flash-Next (+Coder, Swift, Unsloth, NVFP4) | `qwen4exp` | the main engine: `src/kernels` (76,081 lines, 37,930 in `cuda/`) + `src/core` (31,780) + `src/prefill` (25,715) + `src/program` (19,684) | ~155k lines |
| Qwen3.6-35B-A3B | `qwen35moe` | its own driver, `src/qwen35/q36_engine.cu` (3,969) + `q36_kernels.cuh` (399) + a reference path `q36ref.cu` (832) | 5,317 |
| DeepSeek-V4.1-Flash | `deepseek4` | `src/dsv41` (30,039), vendored from Project Maya (MIT) | 30k |

Two more backends run the same sources with different codegen: HIP (`src/hip_compat` + the same `cuda/` files
compiled as HIP) and SYCL (`sycl/`, 256 files, Intel's port); Metal is a separate tree (`metal/`, 131 files,
~30k lines).

### What a "family backend" consists of

Six concrete artefacts, all small except the driver:

1. **Arch string → enum**: `include/strata/artifact/model_family.hpp:20-24`.
2. **Geometry**: `include/strata/core/geometry.hpp:22-77`. Every dimension a kernel depends on, compiled in as
   `kCompiledGeometry`, `static_assert`ed per kernel. A file of another shape is *refused at load*, not
   mis-run (`geometry.hpp:1-12`).
3. **Tensor layout table**: `include/strata/core/family_layout.hpp` (285 lines) — every tensor of a layer by
   GGUF name and shape, plus the required metadata keys per family.
4. **A driver**: either a branch in the main program (`src/program/generate.cpp:2981`, "THE FAMILY SWITCH")
   or a separate engine — the Qwen3.6 choice, deliberately separate "so the Flash-Next identity gate cannot
   move" (`src/qwen35/q36_engine.cu:1-3`).
5. **Catalog + docs + prep tools**: `setup.py` (10,502 lines) family tables, `docs/MODELS.md`, `docs/QWEN36.md`,
   `tools/iq_pack.py` (the native expert pack), `tools/mtp_fetch.py`/`mtp_pack.py`.
6. **Gates**: a reference implementation checked against llama.cpp per-layer hidden states, greedy tokens and
   teacher-forced KL (`src/qwen35/q36ref.cu:1-8`), plus ~24 gate scripts in `tools/qwen35/`
   (`q36_cmp_gate.py`, `q36_solo_gate.py`, `kl.py`, `parity.py`, …).

The Qwen3.6 backend is the template for exactly what we want to do: **a new MoE family added as
~4k lines of driver + 285 lines of layout + a reference path and a gate suite.**

---

## 2. Kernel stack

**GPU generations actually coded for** (`docs/OLDER_GPUS.md:18-46`): Maxwell sm_52 (source-only, no fp16
arithmetic), Pascal sm_60 (P100) and sm_61 (P40/P4/GTX 10), Volta sm_70 (V100/Titan V), Turing sm_75, Ampere
sm_86, Ada sm_89, Hopper/Blackwell sm_90/sm_120/sm_121, plus AMD gfx906/1010/1011/1012/1030/1100/1103/1150/1151/
1200/1201 and Intel Arc (SYCL). The shipped CUDA 13 engine carries only sm_75+; Pascal and Volta get a
**second engine built with CUDA 12.9 and `-DSTRATA_EXPERIMENTAL_SM60=ON`** (`docs/OLDER_GPUS.md:52-78`), because
CUDA 13 dropped those targets.

**Dispatch is three-layered, not one table:**

- *Compile time*: `CMAKE_CUDA_ARCHITECTURES` gates what exists; below 75 the configure step **refuses** unless
  `STRATA_EXPERIMENTAL_SM60` is set (`CMakeLists.txt:236`, `:257-264`). 42 `__CUDA_ARCH__` sites select kernel
  bodies.
- *Runtime tables, indexed by compute capability*: the small-batch matvec table
  `kIlArch` in `src/kernels/cuda/native_mmvq.cu:3783-3795` has entries for cc 61 (measured on a P40), 70 (V100),
  80, 86, 89, 120 with `kIlRowsShared` as fallback; the expert kernels probe `major/minor` at launch
  (`src/kernels/cuda/iq_kernels.cu:6168-6173`, `src/kernels/cuda/dequant_bf16.cu:300`). Each card gets an
  *opaque integer row count*, bitwise identical to the plain kernel — a table only changes how many rows a warp
  takes (`docs/MMVQ_IL_TABLE.md:1-4`).
- *Environment sets per arch*: `src/core/nv_defaults.cpp:95-116` applies 7–9 exact switches on sm_86, sm_60 and
  sm_121; `src/core/arch_defaults.cpp:1-80` does the AMD equivalent for gfx12 / gfx1151 / gfx1103, each entry
  commented with the measurement that earned it. **sm_61 (P40) has no entry here** — its four wins are baked
  into the kernels as defaults instead (`docs/OLDER_GPUS.md:249-266`).

**Microbenchmark harness**: there is no single harness; there is a per-kernel culture. 256 `add_test` entries in
`CMakeLists.txt`, most of them `*_parity` executables that compare a kernel against a CPU/FP64 reference on
random data and time it (`src/kernels/`: `iq_parity`, `mmvq_il_parity`, `dequant_wide_parity`,
`qsa_prompt_attn_parity`, `expdec_bench`, `native_expert_bench`, `b6_mmvq_bench`, `qsa_select_bench`,
`gemm_f32_parity`, …). `mmvq_il_parity --bench --emit-table` prints a ready-to-paste table block for a new card
(`docs/MMVQ_IL_TABLE.md:24-32`). End-to-end: `tools/ab_engine.py` (interleaved restart-per-arm A/B,
`tools/ab_engine.py:1-8`), `bench/bench_vs_llama.py` (head-to-head vs llama.cpp, same GGUF, same sampler),
`tools/strata_bench.py` (1,129 lines, medians of 3), `tools/needle_bench.py`, `tools/quant_quality.py`.

**What adding a (model, card) target requires.** For a *card*, the 780M write-up is the honest checklist:
a native dot4 guard (`hip_compat/intrinsics.hpp`), putting the arch in the gfx11 WMMA lists, a calibrated
hipBLASLt table (`tools/hip/gfx1103-hipblaslt-100401.txt`, 143 rows), 17 exact switches, and running eight
parity tests on the chip (`docs/RADEON_780M.md:10-22`, `:66-90`). For a *CUDA* card it is: arch in the build,
`EXPERIMENTAL_SM60` if pre-75, a new `kIlRows_<cc>` table from `--emit-table`, a `STRATA_*_TABLE` switch,
and a report in `bench/results/`. For a *model*, section 1's six artefacts.

---

## 3. Documented performance on old and odd GPUs

Separating the three evidence classes the repo itself separates (`docs/AI_REFERENCE.md:118-124`).

**(a) Measured by maintainers/contributors, report folder in-repo:**

| Card | Config | Result | Source |
|---|---|---|---|
| Tesla P40, 1 card | IQ3_S, sm_61 changes, engine 0.1.43.1 | 565-tok prompt **203→256 tok/s**, decode **34-35→37-38**, 7K prompt **430→474** with `STRATA_DENSE_F32=1` | `docs/OLDER_GPUS.md:333`, `bench/results/2026-10-12-p40-sm61-kernels/README.md:11-19` |
| Tesla P40, kernel level | same | Q6_K 10240×2560 dequant **7.2→0.33 ms** (10→227 GB/s); expert mode 8 IQ3_S 390→255 µs; interleaved matvec 112→65 µs | `docs/OLDER_GPUS.md:355-360` |
| Tesla P100 | IQ3_XXS, 8 interleaved pairs | decode **36.56→41.76 tok/s** (+14.2%, 8/8 pairs) | `docs/OLDER_GPUS.md:349-353` |
| V100-PCIE-32GB | UD-IQ4_XS, prompt attention kernel | prompt **1,010→1,164** (7.2K), **973→1,123** (114K); FP64 error 2-3e-6, 15/15 needles | `docs/NVIDIA_V100.md:93-101` |
| Quadro RTX 8000 (sm_75) | IQ3_S | prompt 1,135→1,501 at 32K with `BF16_TC`+`SELECT_SIMT` | `docs/OLDER_GPUS.md:374-383` |
| Radeon 780M (gfx1103) | Q2_0 + MTP, 32K | prompt **90→277 tok/s** (4K), decode **13.1→17.2**, then 12.1/9.8 at 64K/128K | `docs/RADEON_780M.md:115-133` |

**(b) Community reports (one machine each, labelled as such):** 2×P40 IQ3_S decode 35.0 tok/s, prompt
350/558 (`docs/COMMUNITY_BENCHMARKS.md:61-62`); 2×P100 28-32 tok/s at 128K (`:330`); RX 5500 XT 8 GB
15.3 tok/s (`:338`); 2×Quadro RTX 4000 8 GB 18-23 tok/s; Maxwell 2×M6000 **~22 tok/s** with "nobody has checked
the answer text on these cards yet" (`docs/OLDER_GPUS.md:71-73`) — the repo says this itself, which is worth
noting as a credibility signal.

**(c) Estimates — clearly marked:** the paper's §8 table for RTX 5060 Ti and RTX 3090 is titled *estimates*,
scaled by bandwidth and hit-rate curve, "treat these as ±20% until someone measures them"
(`docs/paper/Strata-Paper.pdf`, §8). The README's DeepSeek table is measured on the named boxes only
(`README.md:88-96`).

Intel Arc is the weakest documented path: `docs/A770_SPEED_SPEC.md:51-54` records a **13.5 tok/s** ceiling on
an A770 for Flash-Next IQ3_S, and much of that file is a work plan with acceptance criteria rather than results.
Mac: an M1 Max 34 GB does **7.9 tok/s** decode (`docs/MAC.md:199`).

Note what the P40 numbers are: **Qwen3.8-Flash-Next IQ3_S**, a ~76 GB MoE where 3/4 of the experts live in RAM
and are computed by the CPU. 37 tok/s on that, on one P40, is a strong result — and it is *not* comparable to
our fork's 27B IQ2_XS numbers.

---

## 4. Benchmark protocol and community format — can our P40 results be added?

**Yes, and there is already precedent: two P40 reports are merged** (`docs/COMMUNITY_BENCHMARKS.md:61-63`),
plus the merged sm_61 kernel work itself. The repo explicitly asks for older-card reports
(`docs/OLDER_GPUS.md:386-390`), documents the P40's own measurement hazards — no fan, thermal throttle from
1,531 to ~1,300 MHz at 89 °C, greedy answers not reproducible without AVX-512 (`docs/OLDER_GPUS.md:292-300`) —
and states its rules: same-day run of the build under test, interleaved arms, medians, say what you did not test
(`AGENTS.md:92-99`).

Two tiers exist:

1. **Standard protocol** — `docs/BENCHMARK_PROTOCOL.md:1-3`: protocol ID `strata-qwen38-thinking-v1-draft.1`,
   frozen fixtures in `bench/prompts/standard-v1` (corpus SHA-256 pinned), `strata bench run` writes
   `results.json` with per-request records, and a strict validator. **Still draft**: pilot validation pending,
   the approved manifest does not exist (`:1-10`, `:496-505`). Existing community reports are explicitly
   `legacy/nonstandard` for it (`:500`).
2. **Community report format** — `docs/COMMUNITY_BENCHMARKS.md:5-12`: a folder under `bench/results/<date>-community-<gpu>-<model>/`
   with `README.md` from a fixed template (hardware, driver, commit, engine version, model revision + SHA,
   settings, method, medians *and ranges*, prompt and decode separated, TTFT, memory), `results.json`, engine
   log excerpt, sanitised paths. 145 folders exist. `BENCH.bat`/`bench.sh` produce it in 3-10 minutes.

Gaps against our bar: the standard suite scores **correctness as twelve sanity checks**, not perplexity/KLD
across a pinned corpus; KLD tooling exists separately (`tools/quant_quality.py`, `tools/qwen35/kl.py`) but is
not part of the protocol. Our gate (`tools/gate.sh`: op suite + perplexity + KLD + token agreement) is stricter
than theirs. Contribution cost is low: a results-only PR, no engine change in the same PR (`AGENTS.md:88-90`).

---

## 5. Engineering comparison vs `llama.cpp-p40`

| | Strata | `llama.cpp-p40` |
|---|---|---|
| Kernel source | 76,081 lines `src/kernels` (37,930 CUDA), 54 `.cu` in `cuda/` | ggml, shared upstream + our ~100 commits |
| The P40 win, in lines | ~4 changes, well under 1k lines across 4 files, merged as defaults: wide dequant, expert mode 8, `kIlRows_61`, `STRATA_DENSE_F32` | one branch, OPTLOG 9,460 lines, +36% decode on 27B IQ2_XS |
| Test coverage | 256 ctest entries, most of them bitwise parity against CPU/FP64 references; 171 Python test files, 68 C++/CU test files | upstream `tests/` (140 `test-*`), plus our harnesses; P40 op suite 16,324/16,324 |
| CI | **no CUDA/HIP/SYCL kernel CI** — workflows cover Metal build, docker images, Python/terminal only (`.github/workflows/`) | none |
| Reproducibility | every number names commit, engine version, driver, clocks, temperature, pairing and median-vs-single (`bench/results/2026-10-12-p40-sm61-kernels/README.md:21-38`); 145 report folders | OPTLOG + `p40-docs/RESULTS.md`; comparable discipline, less structure |
| Release automation | `packaging/` builds CUDA/HIP/SYCL/Mac engines per target, signs a feed (`packaging/UPDATES.md`, `feed_tool.py`), installers, AppImage, docker images published from CI | `p100-handoff/release-sync/`, local scripts |
| License | **MIT** (`LICENSE:1`); third_party MIT (ggml, project-maya, libstrix); OFL font, KaTeX MIT. One non-MIT asset: the optional control vector in `data/experimental-speed-projection` (Qwen Community License 1.0) — omittable from any bundle | MIT (llama.cpp), same |
| Multi-backend cost | 5 backends (CUDA, HIP, SYCL, Metal, CPU) to keep in step; docs require building every backend a file touches (`AGENTS.md:90`) | 1 CUDA path + upstream |

Read honestly: **Strata gets more speed per line of kernel code than our fork does, because it starts from a much
better baseline** (persistent expert cache, pinned expert arena, DMA copy engine, fused int8 prompt kernels) and
because it measures at the kernel level rather than end-to-end. Our fork's advantage is incumbency: it runs the
exact GGUF llama.cpp produces, no pack step, and 140 upstream tests come free.

The two licence/footprint risks to name: the project is effectively single-maintainer with an enormous surface
(desktop app, Tauri, Node host, MCP server, 5 backends, 8.5k lines of docs) — bus factor 1; and version
identifiers already diverge between components (app 0.2.9, engine 0.1.55, `AGENTS.md:1`), so pinning is done by
release notes, not by a monorepo tag.

---

## 6. Verdict

### (a) A new MoE (Qwen4-35B-A3B) on a P40 — Strata wins

Why:

1. **A 35B-A3B backend already exists** (`src/qwen35/`, `qwen35moe`, 256 experts top-8, GDN + dense attention
   3:1, native MTP block). If Qwen4-35B-A3B is the same shape family — the overwhelmingly likely case — it is a
   geometry + layout + catalog job, not a new engine.
2. **The P40 kernel work is already merged and measured**, including the parts that matter most on a P40:
   a bitwise wide dequantizer that took Q6_K from 10 to 227 GB/s, expert mode 8, and a P40-specific interleaved
   matvec table (`docs/OLDER_GPUS.md:249-266`, `kIlArch` at `src/kernels/cuda/native_mmvq.cu:3785`). Nothing
   comparable exists in llama.cpp for sm_61 — its Pascal path is generic MMV. Our fork's +36% came from
   rediscovering a fraction of this.
3. **The reference point is measured**: the same 22.9 GB `UD-Q4_K_XL` 35B-A3B runs at **59.7 tok/s decode on an
   RTX 3060 12 GB with most experts on the CPU** (`docs/MODELS.md:283-287`) and **117.8 tok/s on a 32 GB R9700**.
   A 24 GB P40 holds nearly the whole model, so the 3060 number is a floor, not a target. Bandwidth says
   ~250-350 tok/s is the arithmetic ceiling at 0.6 GB/token read against 253 GB/s measured; realistically
   60-110 tok/s.

Cost, engineering days (my estimate, not from the docs):

| Step | Days |
|---|---|
| Build `strata-q36` for sm_61 (`-DCMAKE_CUDA_ARCHITECTURES=61 -DSTRATA_EXPERIMENTAL_SM60=ON`), fix what breaks: the q36 driver has **no `__CUDA_ARCH__` guards at all**, uses cuBLAS SGEMM and `__half` scratch — the fp16 scratch is at 1/64 rate on sm_61 and needs a look | 2-4 |
| Qwen4-35B-A3B as a new arch: `model_family.hpp` + `geometry.hpp` + `family_layout.hpp` + catalog + `q36ref` reference run against llama.cpp (per-layer hidden states, greedy, teacher-forced KL) | 5-10 if a qwen35moe cousin; 20-40 if the mixer changed |
| P40 tuning on the new path: expert mode 8 / `kIlRows` table / wide dequant coverage for the new shapes, each interleaved A/B | 4-8 |
| Protocol-compliant report + PR (bench/results folder, medians, needles, engine log) | 1-2 |
| **Total to a published, gated P40 result** | **~2-4 weeks** in the likely case |

Residual risks: the q36 driver is markedly less optimised than the Flash-Next driver (fp32 activations, fixed
VRAM slots + CPU pool via `k_group_hy`, `src/qwen35/q36_engine.cu:390-420`, rather than the adaptive expert
tier); no one has run it on Pascal; and 24 GB vs a 22.9 GB model leaves very little room for KV, so you may be
forced to the 2-bit packs, which the repo lists for Flash-Next, not for Qwen3.6.

### (b) The same model on a 3090 / 4090 — parity, no reason to switch

- 24 GB holds the 35B-A3B at Q4 fully, so **all of Strata's value (expert streaming, adaptive cache, CPU
  overlap) evaporates**. What remains is a plain dense-ish decoder, where llama.cpp is the mature, ubiquitous
  choice.
- Strata's Ada story is explicitly thin: the sm_89 matvec table is on by default but **"not measured on an Ada
  card by us … the issue saw no end-to-end decode change on a 4090 or a 4080, so the gain may be a
  microbenchmark one"** (`docs/MMVQ_IL_TABLE.md:18`). No sm_89 entry in `nv_defaults`. No 4090 row anywhere in
  `DETAILS.md`'s history.
- The best measured 35B-A3B number in the tree is 117.8 tok/s on an R9700 (`docs/MODELS.md:283`), i.e. roughly
  what llama.cpp does on a 4090 already. There is no headroom to buy.

Cost: 1-3 days to A/B `bench_vs_llama.py` Strata vs llama.cpp on a 4090 and settle it with numbers; ~5 days to
add sm_89 kernel work with the same rigour as the P40 round. If the A/B shows nothing (likely), the answer for
24 GB Ada cards stays llama.cpp and the engineering days go to the P40 and to the largest-VRAM population, as
the brief already orders it.

One line for the plan: **Strata is the base for the tight-VRAM cards (P40, 12-16 GB), llama.cpp is the base for
cards that hold the model whole.** Nothing in the license, the benchmark format or the release machinery blocks
publishing either result.

*(Skipped: I did not build Strata, did not run any kernel, and did not audit the SYCL/Metal trees beyond file
counts. The engineering-day numbers in §6 are my estimates, not measurements. The main unverified assumption is
that Qwen4-35B-A3B resembles `qwen35moe`; if it changes the mixer, the middle row of that table reads 20-40 days.)*
