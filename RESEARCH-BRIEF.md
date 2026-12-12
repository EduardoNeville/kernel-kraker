# Kernel Kraker — research brief (input to wave 1 agents)

Date: 2026-12-12. Repo: /home/eduardoneville/research/aird/kernel-kraker

## What exists already

- `~/pkgs/src/llama.cpp-p40` — a P40 (sm_61) fork of llama.cpp, on top of a P100 (sm_60) fork.
  Branch `p40-optimizations`. Results: +36% decode on a 27B IQ2_XS, +45..61% at 16k ctx.
  Method is documented and gated: `p40-docs/` (README/FINDINGS/CHANGES/RESULTS/QUICKSTART),
  `HANDOFF.md`, `OPTLOG.md` (9460 lines), `tools/gate.sh`, `tools/p40-bench.sh`,
  `tools/p40-matvec` (single-kernel harness, ~7 s per iteration), `p100-handoff/release-sync/`.
- `~/pkgs/src/Strata` — a separate, closed-loop local inference product (own C++/CUDA/HIP/SYCL/
  Metal engine + Python server + Tauri app), model-family-specific kernels (qwen35, dsv41),
  docs on V100, older GPUs, expert caching, benchmark protocol, community benchmarks.
- Card we own: 1x Tesla P40 24 GB (GP102, sm_61, 346 GB/s spec / 253 GB/s measured, DP4A native,
  fp16 at 1/65 of fp32).

## The program this research serves

For each newly published relevant model (first target: Qwen4-35B-A3B, released 2026-12-04) and
each GPU card that can hold it:

1. Pick the best inference engine for that model+card.
2. Optimize that engine as far as it goes (kernel-level, measured, gated).
3. Publish the result as a per-(model, card) repository/bundle.

Step 1 for our own P40. Then the card with the largest user population. Automation should make
per-combination cost small (rent the card, run the harness, publish).

## Non-negotiable quality bar (inherited from the P40 fork)

- Same-session interleaved A/B only; cold cards for metric runs; report clock/temp.
- Correctness gates: op suite, perplexity against a pinned corpus, KLD vs fp32, token agreement.
- Quantify against the card's measured ceiling (GB/s, TOPS), not against vibes.
- Every claim traceable to a measurement or a source.
