# Worklog

One entry per step, newest last. Each entry states what was done, what it measured, what it changed
in the docs, and what is now unblocked. Measurements carry the card fingerprint; anything without one
is labelled as an external reference, not ours.

Each step is run by a small swarm with disjoint file ownership and exactly one GPU owner, then
committed and pushed before the next step starts. A step with no commit did not happen.

## Queue (in order, each ends in a commit)

| step | what | GPU owner | others |
|---|---|---|---|
| 8 | gate verdict -> `bench/expected.json` band, KLD base + determinism self-check, `docs/GATES.md` | `KLD base` agent | `verdict.py` + `GATES.md` agent || 9 | **rig calibration**: `shape.sh --base X --new X` in two independent sessions; if that reads WIN, nothing downstream is measurable | `calibration` agent | `PROTOCOL` rule agent |
| 10 | **differential instrument**: runtime geometry selector (`KRAKER_MMVQ_GEOM` + `kraker_mmvq_geom_reload`) and a `--ab` mode in `p40-matvec` that alternates both variants inside one process - the only way to resolve <15% on this card | `geometry knob` agent (owns the build) | `matvec --ab` agent (syntax-check only) |
| 11 | the combined geometry patch judged with the step-10 instrument, then confirmed end-to-end only if the instrument says >= 15% | `geometry judge` agent | attribution agent |
| 12 | bf16 `hc_*` -> q8_0 pack variant (27-pattern pin list) + KLD vs the step-8 reference | `pack` agent (CPU) | `kld` agent (GPU, after) |
| 13 | publish the combo bundle from `combos/TEMPLATE` + tag | - | 2 agents (README/RESULTS, VERIFY) |
| 14 | second combo on rented hardware (12-16 GB class) | `rental` agent | cost/queue agent |

---

## 2026-12-12 - step 0: programme setup, research, matrix

- 11 research reports (`research/`), 2307 lines, each with its own source list. Findings that changed
  the plan are in `research/INDEX.md`.
- `docs/PROGRAM.md`, `docs/PROTOCOL.md`, `docs/UPSTREAM.md`, `matrix.yaml`, `combos/TEMPLATE/`.
- `tools/gguf_info.py` (GGUF header -> geometry + bytes/token), `tools/probe.sh` (card fingerprint),
  `tools/matrix.py` (render the README table from `matrix.yaml`).

**Card fingerprint, measured on this box today** (`tools/probe.sh`):

    Tesla P40 24GB, driver 550.163.01, CUDA 12.4
    stream 251.1 GB/s (spec sheet says 346) | dp4a 27.5 TOPS | fp16 0.18 TFLOP/s | fp32 10.87 TFLOP/s
    idle 21-23 C, 544 MHz at idle, 250 W cap

## 2026-12-12 - step 1: model feasibility and roofline (P40 + Qwen4-35B-A3B)

- Downloaded ggml-org `Qwen4-35B-A3B-Q2_K` (3 shards, 27.85 GB) to `~/models/qwen4-35b-a3b/`.
- `tools/gguf_info.py` over all three shards: **arch `qwen4exp`** (already in our fork - no upstream
  merge needed to load this model), 40 layers, 256 experts top-8, ctx 1,048,576, 882 tensors.
- Byte accounting, which corrected two earlier assumptions:
  - PLE table 12.08 GB and `token_embd` 0.54 GB are **gathers**, not per-token matvecs;
  - expert stacks 13.09 GB, of which 0.41 GB is read per token (top-8 of 256);
  - dense 2.68 GB/token (attention/SSM 1.45, output head 0.63, shared experts 0.56) - **the dense
    weights set the roofline, not the experts**;
  - active 3.093 GB/token -> **roofline 81.1 t/s at 251 GB/s**.
- External reference: 38.4 t/s (llama.cpp, Q4_K_M with 4 MoE layers on CPU, someone else's P40) = 47%
  of roofline. Strata: 67 t/s on a cousin model (qwen35moe), not comparable directly.
- Docs updated: `docs/PROGRAM.md` §3 (roofline, target now 60-70 t/s = 75-85%), `matrix.yaml`.
- Unblocked: the baseline run. Blocked until then: any kernel work, because the pack/offload
  configuration may account for most of the gap.

## 2026-12-12 - step 2: first light on the P40

**It loads and runs, after one patch.** The fork's tokenizer did not know the `qwen4` pre-tokenizer
("error loading model vocabulary: unknown pre-tokenizer type: 'qwen4'"), so the arch string matching
`qwen4exp` was not enough. Upstream master maps `qwen4` to `PRE_TYPE_QWEN35` plus `ignore_merges`;
that is 6 lines in `src/llama-vocab.cpp` and it is now
`combos/p40-qwen4-35b-a3b/patches/01-qwen4-pretokenizer.patch`.

Numbers, fork at `810c9b821` + patch 01, card cold (21 C at start):

    llama-bench -m Qwen4-35B-A3B-Q2_K-00001-of-00003.gguf -ngl 999 -fa on \
                -ot per_layer_token_embd=CPU -p 64 -n 16 -r 1
    pp64   313.5 t/s
    tg16    31.9 t/s     (one rep)
    tg16    33.97 +/- 1.53 t/s   (2 reps, -p 0)

    model 25.94 GiB, 55.52 B params (includes the PLE table), PLE on CPU, every layer on GPU
    roofline 81.1 t/s -> 42% at the 2-rep number

So the model fits with the PLE on the host and no expert offload at all - the configuration the
programme wanted. The 42% is the whole problem: a dense model on this card reaches 90-95% of
streaming, this one is at 42%, and the per-token active set is 3.09 GB.

Documents updated: `docs/PROGRAM.md` (first-light figure beside the external reference),
`WORKLOG.md`. Unblocked: the protocol-compliant baseline (needs `bench/run.sh`), then the sweep.

## 2026-12-12 - step 3: the harness (done) and the baseline it produced

Three agents wrote, in parallel, with disjoint file ownership: `bench/run.sh`+`bench/lib.sh`,
`bench/gate.sh`+`bench/golden.sh`, `bench/report.py`+`docs/HARNESS.md`. A fourth fixed a trap the
first three had between them: the gate was gating `-ngl 99 -fa on` while the bench ran
`-ot per_layer_token_embd=CPU`, i.e. two different configurations. Engine args are now one file per
combo (`combos/<combo>/engine-args.txt`) and both scripts read it.

Baseline, harness-recorded, two sessions, card cold at start, `results/raw/`:

| | |
|---|---|
| tg128 depth 0 | **26.50 and 30.14 t/s** (median 28.32) - the 14% spread is the reason §3 exists |
| pp512 cold | **695.9 t/s** |
| efficiency | **34.9%** of the 81.1 t/s roofline |
| generation-length dependence | tg16 33.97, tg32 30.60, tg128 26.5-30.1 - throughput decays with length |
| CUDA graphs | +12% (30.60 vs 27.34 t/s, `GGML_CUDA_DISABLE_GRAPHS=1`) |
| model | 27.86 GB, sha256 recorded per shard in every ledger line |

Also fixed in this step: `bench/report.py` counted JSON lines as samples, so `-r 3` looked like one
sample; the ledger now records `reps` and n sums them.

## 2026-12-12 - step 4: profile, and what it says the kernel work is

`combos/p40-qwen4-35b-a3b/docs/PROFILE-2026-12-12.md`. 2,372 kernel launches per token, 23% of wall
idle, and 59% of GPU time in `mul_mat_vec` at 84-156 GB/s:

- the attention/SSM projections (q8_0, K=2048) alone are 40% of GPU time at ~143 GB/s;
- the shared expert is **bf16** and costs 12% of GPU time - corrected in step 5, the bf16 tensors are
  the hyper-connection matrices and the shape, not the dtype, is the limiter;
- 327 `quantize_q8_1` launches per token, one per matvec input;
- the HC chain is only 3%, which kills the "160 HC GEMM chains are the bottleneck" hypothesis;
- GDN is fine (2.3%), so llama.cpp#27980's `ssm_conv`/`ssm_scan` suspect does not reproduce here.

The first budget read 62 t/s if the three fixes landed. Step 5 revised it to ~42 t/s.

## 2026-12-12 - step 5: three proposals, one experiment, and the measurement bug it found

Three proposal agents worked in parallel on the profile's three biggest items. All three produced
file:line analyses and killed at least one of the assumptions they were given:

| proposal | the finding that matters |
|---|---|
| `docs/proposals/01-mmvq-geometry.md` | q2_K runs **two of its four warps empty** on sm_61 (bpi=16, bpr=8: `mmvq.cu:695`); `small_m` is a **dead knob** for the 32-value types (`p100_leg_rows1` ignores it), which is why the profile shows two distinct `mul_mat_vec_q<q8_0>` rows |
| `docs/proposals/02-shared-expert-bf16.md` | the bf16 tensors are **`hc_ffn_*`, not the shared expert** (which is q8_0); the bf16 kernel is already 2-wide and a conversion-free f32 matvec is *slower*, so the dtype is not the limiter - the shape is. Fix is a 27-pattern re-quantise, +2-4%, not the 12% the label implied |
| `docs/proposals/03-launch-count.md` | the MoE is **already fused** (3 launches/layer, 120/token); 2,372 is ~59 serial nodes/layer. Realistic launch recovery is **1.2-1.6 ms, not 7.4**. Biggest item: 7 MoE aggregation adds/layer (280 launches), and the fork already has a matcher for it |

Applied all three geometry constants in one build (P1 q2_K nwarps 4->2, P2 q8_0 rows 2->4 when
small_m, P3 q4_K rows 4->8), then measured:

- per-shape harness: q8_0 2048x2048 72.1 -> 80.1 GB/s, q4_K 512x2048 12.9 -> 15.0, q2_K 2048x512
  8.4 -> 8.9, control q8_0 5120x17408 flat at 205 (so the comparison is sound);
- end-to-end ABBA: **-19%**, which contradicted it.

The ABBA passes explain it: geom ran first at 23 C (28.51 t/s) and last at **39 C (15.99 t/s)**. The
card heats ~4 C per pass (model load dominates) and derates before the 30 C cold-check line. So the
regression was thermal, and the real answer is still unknown.

That makes measurement the current bottleneck, not kernels: a 5-10% change cannot be resolved when
the same binary reads 86.5 and 72.1 GB/s at two moments and one ABBA pass drifts 44%. After reverting
the patch and rebuilding, the *unpatched* binary read **93.0 GB/s** on the shape it had read 72.1 an
hour earlier - a 29% spread on identical code. Three candidate constants are parked unproven in
`patches/candidates/02-mmvq-smallk-geometry-UNPROVEN.patch`; the tree is back to the baseline + patch
01. Two agents are
now building the fix: a per-pass cooling gate in `bench/lib.sh`/`run.sh` (cool to <=26 C between
passes, label every pass `pass_cold`, abandon the session instead of reporting a hot pass) and
`bench/shape.sh`, an alternating base/new per-shape comparator with WIN/LOSS/TIE and controls.

Docs corrected in this step: `docs/PROFILE-2026-12-12.md` (bf16 label, launch budget, and the
42 t/s rather than 62 t/s ceiling). Nothing was added to `matrix.yaml` - there is no valid
treatment yet.

## 2026-12-12 - step 6: the repository is public

`https://github.com/EduardoNeville/kernel-kraker`, public, branch `main`, MIT for our code with a
third-party note (llama.cpp/ggml MIT, no weights, no vendor runtime redistributed).

- 50 files, 1.1 MB. `results/raw/*.jsonl` (the ledger) is committed; `results/gate-*.log` is
  git-ignored because it is multi-megabyte and regenerable from the binaries.
- Verified by cloning to a fresh directory and running every self-test from the clone:
  `bench/run.sh --self-test`, `bench/report.py --self-test`, `bench/shape.sh --list`,
  `tools/matrix.py`, `tools/gguf_info.py` - all pass with nothing but python3 and bash.
- The fork's `src/llama-vocab.cpp` patch 01 is deliberately NOT committed in
  `~/pkgs/src/llama.cpp-p40`; it is captured here as `patches/01-qwen4-pretokenizer.patch` so this
  repository is self-contained and that fork's release flow is untouched.
- Local absolute paths (`/home/eduardoneville/...`) appear in a few generated and prose files.
  They are the author's own machine and the account is public; they were not rewritten, because
  editing generated `RESULTS.md` by hand is exactly what its header forbids.

Also running: the first correctness gate (`bench/gate.sh`, full op suite then perplexity) detached,
so a harness timeout cannot kill it. Its verdict and the perplexity band go into `bench/expected.json`
when it lands.

## 2026-12-12 - step 7: the launch lane is closed (verified, not argued)

A fourth proposal agent checked whether the 7 MoE aggregation adds per layer are still real launches.
They are not: the matcher `ggml_cuda_match_moe_weighted_reduction` (`ggml-cuda.cu:4453-4531`) has no
arch gate and no `n_tokens==1` gate, and the qwen4exp graph emits exactly its pattern
(`llama-graph.cpp:2624` MUL, `:2639-2643` VIEWs, `:2646-2651` ADDs).

The existing nsys trace settles it without a rebuild:

    0.8%  2,600 instances  moe_weighted_reduction_f32  = 40.6 per token  (one per layer)

So the 280 "recoverable" launches from the third proposal do not exist. That removes the entire
launch-reduction lane from the plan and revises the ceiling:

| item | before this step | now |
|---|---|---|
| geometry | 6.3 ms | 6.3 ms |
| launches | 1.2-1.6 ms | **0, already fused** |
| bf16 hc re-quant | 0.6-1.25 ms | 0.6-1.25 ms |
| ceiling | 42 t/s (52% of roofline) | **39-41 t/s (48-50%)**, i.e. +38% over baseline |

What is left of the 2,372 launches is a ~60-node serial chain per layer: Pascal dependency latency,
not missing fusion. The next lever is the pack (bf16 -> q8_0 on 80 `hc_*` tensors), and it needs the KLD
base first, which needs the gate to finish.

`combos/p40-qwen4-35b-a3b/docs/PROFILE-2026-12-12.md`. 2,372 kernel launches per token, 23% of wall
idle, and 59% of GPU time in `mul_mat_vec` at 84-156 GB/s:

- the attention/SSM projections (q8_0, K=2048) alone are 40% of GPU time at ~143 GB/s;
- the shared expert is **bf16** and costs 12% of GPU time for 0.47 GB/token (no native bf16 on sm_61);
- 327 `quantize_q8_1` launches per token, one per matvec input;
- the HC chain is only 3%, which kills the "160 HC GEMM chains are the bottleneck" hypothesis;
- GDN is fine (2.3%), so llama.cpp#27980's `ssm_conv`/`ssm_scan` suspect does not reproduce here.

Budget if the three fixes land: matvec geometry ~6.3 ms, launches up to 7.4 ms, bf16 out of the path
~2.5 ms -> ~62 t/s, 77% of roofline. Three proposal agents are working on those in order.

## 2026-12-12 - step 8: the gates became a file, and two defects fell out

Swarm: one KLD/GPU owner, one no-GPU agent writing `bench/verdict.py`, `bench/expected.json` and
`docs/GATES.md`.

**Results on this build** (`810c9b821` + patch 01):

| gate | number | meaning |
|---|---|---|
| ops, full suite | **20062/20062 passed, 0 failed, exit 0** (~59 min, 20k tests, more than the fork's 16.3k) | every op agrees with its reference on one op at a time, with host syncs |
| perplexity, 30 chunks, pinned corpus | **2.8194** (expected 2.8194 +/- 0.0705) | band = 2.5%, which is `max(2.5% of ppl, 2x stderr=0.0242)`; a 0.5% band would fail bit-identical builds |
| KLD, same build vs its own reference | **0.007202** | **the CUDA path is not bit-deterministic**: identical command, identical corpus, and the logits still drift enough to read 0.007 |

That last number is the important one. `kld_max` is set to 0.0272 (self + 0.02), so the KLD gate can
only see damage larger than ~2x the self-noise. The fork's fp16 matvec win was validated at KLD
0.00354 -> 0.00274, i.e. **below our noise floor** - so for kernel A/B the KLD gate is a coarse
sanity check, the per-shape instrument is the measurement, and any claim about numerics needs a fixed
reference run, not a self-comparison.

Two defects found and fixed while doing this:

1. **A second gate run overwrote the first's evidence.** A re-run truncated a passing 20,062-case ops
   log to 376 KB mid-session; the verdict had to be recovered from the transcript. `runlog()` now
   copies any existing log to `results/archive/<utc>-<name>.log` before overwriting, and the 30-chunk
   perplexity log was recovered that way.
2. **`--chunks` leaked into the wrong gate.** `--chunks 3` (meant for the KLD reference) also ran the
   perplexity gate on 3 chunks, reading 4.1364 against a 30-chunk band and failing. The KLD base
   itself was written with all 30 chunks (2.9 GB), which is what the default gate compares against.
   Rule recorded: do not pass `--chunks` unless deliberately re-baselining, and state the chunk count
   with any ppl number.

New files: `bench/verdict.py` (parse/write/check + self-test, only writer of `expected.json`),
`bench/expected.json`, `docs/GATES.md`. `bench/gate.sh` gained `--skip-ops` (reuse the suite log).

## 2026-12-12 - step 9: the rig's resolution, measured (and it is 15%, not 5%)

Swarm: one GPU agent for Part A, one no-GPU agent for the rule (`docs/CALIBRATION.md`). Part A came
back so bad that I stopped the agent before it spent 40 minutes proving the same thing end-to-end.

Same library on both arms, so every ratio must be 1.000:

| instrument | samples | result |
|---|---|---|
| `p40-matvec`, one shape | 13.2, 18.3, 19.0, 19.3 GB/s | **46% spread**, identical code |
| 0.6 s samples, median of 10, three blocks | 18.30 / 20.30 / 18.00 | 12.8% between blocks |
| 6 s samples | 17.2, 19.0, 19.6, 21.4 | 24% spread |
| paired interleaving, median of paired ratios | median **1.058** | 44% spread, i.e. 5.8% pure bias |
| 150 s burn-in to steady state (88 C), then paired | median **1.038** | 39% spread |
| end-to-end tg128, same build, two sessions | 26.50 vs 30.14 t/s | **13.7%** |

Three fixes failed and are recorded so nobody repeats them: `nvidia-smi -lgc` is **not supported on
Pascal**, long samples do not average the variance out, and burn-in leaves the card at 88 C / 1303 MHz
where it is just as noisy. The card also drives this machine's display, which the fork's FINDINGS had
already flagged as a token-rate contaminant.

Two operational consequences, both now in `docs/CALIBRATION.md`:

1. **Only changes predicted at >= 15% end-to-end are worth measuring individually.** The geometry
   proposal's +6..16% predictions straddle that line, so step 10 is a **single combined patch judged
   end-to-end**, not three separate bisect steps. That is a change to the queue above.
2. **The cooling gate's target is wrong for this card.** <= 26 C is unreachable after a load (the 600 s
   timeout expired); the realistic rule is <= 40 C with a ~20 min timeout, and a session that cannot
   reach it is UNMEASURABLE, not failed.

`results/calibration-2026-12-12.md` holds the raw numbers. Nothing was added to `matrix.yaml`: no
treatment has been measured yet.

## 2026-12-12 - step 10: a differential instrument, and the finding that redirects the lane

Swarm: one agent built the runtime geometry selector, one wrote the in-process A/B mode.

**Built and verified.** `KRAKER_MMVQ_GEOM` (0 default) plus `kraker_mmvq_geom_reload()`, declared in
`ggml/src/ggml-cuda/kraker-geom.h`. The geometry is baked into each kernel's `__launch_bounds__`,
shared arrays and accumulator count, so it cannot vary inside a kernel - the value only chooses which
instantiation the host launches. `0` (and unset, and out-of-range) is the shipping path.

Correctness, which is the only thing that had to be true:

| setting | MUL_MAT op suite | logs |
|---|---|---|
| `KRAKER_MMVQ_GEOM=0` | 2856/2856 passed | |
| `KRAKER_MMVQ_GEOM=2` | 2856/2856 passed | **diff of the two sorted logs: 0 lines** |

`p40-matvec --ab <geomA> <geomB> <type> <K> <M> <ncols> <rounds> [iters]` measures both variants in one
process: warm-up per arm, alternating order (`A,B` / `B,A`), score = median of per-round ratios, and it
refuses to run (exit 2) if the symbol is not linkable rather than timing one kernel twice.

**Then the instrument measured itself. Same geometry on both arms, true ratio 1.000:**

| condition | median B/A | IQR | verdict |
|---|---|---|---|
| 12 rounds, 250 W | 1.064 | 0.122 | UNMEASURABLE, resolves >= 12.2% |
| 12 rounds, **150 W** | 0.933 | 0.075 | UNMEASURABLE, resolves >= 7.5% |
| 40 rounds, 150 W, q8_0 2048x2048 | 1.029 | 0.159 | UNMEASURABLE, >= 15.9% |
| 40 rounds, 150 W, q2_K 2048x512 | 1.022 | 0.240 | UNMEASURABLE, >= 24.0% |

Per-run spread is 28-55% regardless. Median converges toward 1.00 with more rounds, but the IQR does
not, because the distribution is heavy-tailed - 40 rounds is no better than 12. **Lowering the power
cap to 150 W is the single biggest lever** (12.2% -> 7.5% at 12 rounds), which is consistent with the
88 C burn-in: less heat, less thermal-clock oscillation. The cap was restored to 250 W afterwards.

**Decision, and it is the program's own rule being applied to itself.** Pascal has no clock lock, this
card's per-invocation variance is 35-55%, and no amount of sampling or pairing fixes it. So:

- the **P40 lane** keeps stages 0-3: feasibility, roofline, config sweep, gates, bundle, publish. All
  of those it does well and none of them need 5% resolution;
- the **kernel micro-optimisation lane moves to rented hardware with lockable clocks** (step 14),
  where `nvidia-smi -lgc` works and the same instrument can resolve a few percent;
- any change that is *predicted* at >= 15% end-to-end can still be judged here, which is exactly the
  band the P40 fork's own wins (10-60%) lived in.

The instrument is kept in the combo repo rather than only in the fork:
`combos/p40-qwen4-35b-a3b/patches/tools/measurement-instrument.patch` and `kraker-geom.h`.

## 2026-12-12 - step 11: the combo is published, and it verifies itself

Swarm: one agent for the combo README, one for `VERIFY.sh` + the combo's `bench/golden.sh` wrapper.

`combos/p40-qwen4-35b-a3b/` now contains: the README with every number traced to `results/raw` or
`bench/expected.json`, `RESULTS.md` (generated), `VERIFY.sh`, `engine-args.txt`, `patches/` (01, the
unproven candidate, and the measurement instrument), `docs/` (profile + four proposals), and the raw
ledger.

`VERIFY.sh` on this machine, with `BIN` pointing at the build:

    ok   3 shards, 27864673920 bytes (matches the published total)   # real 2m39s sha256 pass
    WARN libggml-cuda.so bec79565... != published 9b8bf671...        # a later build; its numbers are its own
    ok   golden logits sha256 matches (1 chunk, -c 64; prompts skipped by design)
    == no mismatch with the publication                              # exit 0

It exits 1 only for no GPU or a missing/wrong model; everything else is a warning. Stub-tested paths
(no GPU, missing shards, wrong lib) were run by the agent, and the full path by me on the card.

**Process lesson, now a rule: commit only after a step's agents report done.** Twice a concurrent write
landed in a commit - `bench/run.sh` (my own invocation raced an agent's edit) and `VERIFY.sh` (committed
half-written because `git add -A` ran while the agent was still editing, so the first real run died with a
syntax error at line 67). Both were caught by running the artifact, not by reading the commit.

## 2026-12-12 - step 12: rental lane, pack variant, and the pack's quality gate

Swarm of three: rental lane (`bench/rent/`, dry-run by default), pack variant (CPU only), experiment
spec (`docs/EXPERIMENT-2026-12.md`).

**Rental lane** (committed): `provider.sh` is the only file that calls `curl`; `up.sh` is a dry run
unless both `--yes-i-mean-it` and `RUNPOD_API_KEY` are present, is idempotent by `kk-<combo>`, and
`cost.sh` refuses an estimate over the $5 budget (40 h on a 3090 = $8.80 -> exit 2). `run.sh` attempts
`nvidia-smi -lgc` and **refuses to run the A/B if the card cannot lock** - the P40's whole problem in
one line of enforcement. Verified with a blocking `curl` stub: zero network calls on a dry run.

**Pack variant** (committed): dry run showed **exactly 80 bf16 -> q8_0 changes**, which matters because
the naive invocation would have re-quantised 338 tensors. Real pass took **84 s**, not the 20 min the
queue budgeted - the next combo budgets ~2 min. Verified independently: dense 2.684 -> 2.526 GB,
active 3.0933 -> 2.9348 GB/token, roofline 81.1 -> **85.5 t/s (+5.4%)**, bf16 0.381 -> 0.043 GB,
everything else byte-identical.

**Then the gate refused it.** Compared against the original pack's reference logits:

| metric | value | bar |
|---|---|---|
| Mean KLD | **0.028168 +/- 0.001222** | <= 0.0272 |
| same top token | **94.284 +/- 0.296 %** | >= 98 % |

Both fail. KLD fails by a hair and is only ~4x the card's own 0.0072 reproducibility, so it is not a
decisive signal - but top-1 at 94.3% is not subtle: 5.7% of tokens change. For at most +5.4% of
roofline that this card cannot measure anyway, the trade is refused. The pack stays a candidate for
the rented lane; the published combo keeps the original pack.

This is the protocol doing its job: the change that looked like the safe one from the byte count is
the one the quality gate stops.

## 2026-12-12 - step 13: the instrument was wrong, not the card - and H1 dies

Three agents delivered the rental lane, the hc-q8 pack and the experiment spec. Then a cheap check
overturned the conclusion of steps 9 and 10.

**A three-agent swarm, and what each caught:**

| agent | delivered | caught |
|---|---|---|
| rental lane | `bench/rent/` (dry-run default, key required, `$5` budget guard, `-lgc` refusal) | - |
| pack | hc-q8 pack, 80-tensor dry-run gate, 84 s quantize (not the 20 min budgeted) | - |
| experiment spec | `docs/EXPERIMENT-2026-12.md` | **H1 cannot run on a 3090**: `KRAKER_MMVQ_GEOM` is compiled only under `__CUDA_ARCH_LIST__ == 610`, and a modern arch build uses the generic table |

**The pack was refused by its own gate.** Against the original pack's reference logits, 30 chunks:
Mean KLD **0.028168 +/- 0.001222** (`kld_max` 0.0272), same top token **94.284 +/- 0.296 %** against a
98% bar. Both fail. For at most +5.4% of roofline that this card cannot otherwise demonstrate, the
trade is refused: the published combo keeps the original pack.

**Then the correction.** `--ab`'s verdict rejects runs whose IQR is wide. The IQR measures how much
individual rounds vary - it says nothing about the error on the *median*, which falls as 1/sqrt(n).
Re-scored with a bootstrap CI (`tools/ab_ci.py`), on identical geometry and 100 rounds:

    median 0.9995   95% CI [0.9685, 1.0080]   ->  +/-1.98%

So the card resolves **2%**, not 15%. Steps 9 and 10 were measuring my statistic, not the hardware. The
failed fixes recorded there (no `-lgc`, burn-in, longer samples) remain true and explain the per-round
spread; they were never the limit.

**H1, measured properly** (100 rounds per shape, order swapped, bootstrap CI):

| shape | change | median | 95% CI | verdict |
|---|---|---|---|---|
| q2_K 2048x512 | nwarps 4 -> 2 | 1.0225 | [0.9975, 1.0395] | TIE |
| q4_K 512x2048 | rows 4 -> 8 | 1.0115 | [0.9840, 1.0365] | TIE |
| q8_0 2048x2048 | rows 2 -> 4 | 0.9975 | [0.9745, 1.0230] | TIE |

All CIs straddle 1.0; the largest estimate is +2.2% inside a +/-2.1% resolution. **The geometry lever
does not exist on these shapes** - and the earlier "72.1 -> 80.1 GB/s" that justified it was noise.
`combos/p40-qwen4-35b-a3b/docs/H1-VERDICT.md` holds the numbers.

Where that leaves this combo: launch lane closed (already fused), geometry refuted, pack refused on
quality. What remains is the ~59-node serial chain per layer - a dependency-latency problem, which is
the one class the profile pointed at and nobody has attacked yet.

Corrected documents: `docs/CALIBRATION.md` (resolution table + a section naming the statistic error),
`combos/.../docs/H1-VERDICT.md`, `packs/hc-q8/MANIFEST.md` (cross-reference).

## 2026-12-12 - step 14 (in progress): the published number becomes true at depth

Chosen over MTP, and the reasoning is in `docs/STRATEGY.md`: MTP is the bigger upside (20-40%) but it is
a bet on a small draft head accepting tokens on a 3.25 bpw target - this fork already lost that bet once
(0/1191 accepted). The depth sweep fixes a claim we already published, costs card time we own, and
decides which lever comes next. Our own `docs/PROTOCOL.md` section 4 mandates tg128 at 0/4k/16k/32k; the
bundle shipped depth 0 only and listed it as a limitation.

Three agents: depth x KV sweep (GPU owner), `tools/roofline_depth.py`, README/RESULTS.

**Correction issued mid-flight, before the agents could bake in a wrong model.** Qwen4's full-attention
layers use Qwen Sparse Attention: each token gathers at most 2048 KV entries (512 blocks, compress
ratio 4) regardless of depth, and the only depth-dependent term is the indexer scanning depth/4
compressed blocks (~2 MiB/layer at 32k). So the depth-correct roofline is ~3.13 GB/token at 32k against
3.09 at 0 - it barely moves. That makes the sweep discriminating instead of bookkeeping: a KV-type
difference above 15% can only be a kernel-path change, and a throughput cliff at depth is indexer/gather
plus launch overhead, not bytes.

**A real defect caught by the docs agent:** `bench/report.py` globs `results/raw/*.jsonl`, so
regenerating `RESULTS.md` would have imported the abandoned thermal session (the one where a 39 C pass
read 15.99 t/s and looked like a -19% regression) and rewritten the published numbers. That file now
lives in `results/raw/abandoned/` with a README saying why it is kept and why it must not be aggregated;
`report.py` went back to the three valid sessions (baseline 28.32, 34.9%).

**The depth roofline barely moves, and that is the point.** `tools/roofline_depth.py` derives the KV
geometry from the GGUF metadata itself (`attention.recurrent_layers` marks 10 of 40; the 10 are exactly
`blk.3,7,...,39`, confirmed by the reviewer independently from which tensors exist), models the sparse
attention properly (gather saturates at 2048 entries; only the indexer scan grows), and puts the
depth-correct roofline at **3.0933 GB/token at depth 0 and 3.1562 at 32k f16 -> 81.1 vs 79.5 t/s**. So a
measured drop with depth is indexer/gather kernel cost or launch overhead, never bandwidth.

An independent review found two real defects in the tool, both fixed: the gather counted K only while
attention reads K and V (32k roofline 80.1 -> 79.5), and the indexer's resident share was 8x low
(`depth/ratio` instead of `depth x 2`). It also produced the most useful sentence of the session:

> if the FA path really honours the sparsity, 32k should read ~27.9 t/s; if it degenerates to a dense
> 3.7644 GB read, it should read ~23.3 t/s at 32k.

That is a falsifiable test of whether llama.cpp actually exploits QSA on sm_61, and the sweep running
now is the experiment that decides it.

## 2026-12-13 - step 15: two falsifiable predictions resolved, one positive lever found

**Depth is not a lever, and the engine is sparse.** The decisive row (32k, f16 KV) read **28.74 t/s**
against 28.01 at depth 0 - a TIE inside the 15% end-to-end resolution, and squarely on the *sparse*
prediction (~27.9) rather than the dense one (~23.3). So llama.cpp does exploit Qwen Sparse Attention on
sm_61: the 32k case does not read the whole cache. The depth-correct roofline moves 81.1 -> 79.5 t/s
across that range, so the published 34.9% holds at depth - and "28 t/s at 0 and at 32k on a 24 GB card"
is itself a claim worth publishing.

The KV-type columns are within noise of each other (0k: f16 28.01, q8_0 26.72, q4_0 25.90; 4k: 29.38 /
26.83 / 28.00). f16 is the *fastest*, not the smallest cache, which is the kernel-path effect predicted
before the sweep started. The sweep's remaining cells (16k q4_0, 32k q8_0, 32k q4_0) were abandoned
rather than paid for: each row cost 6-9 minutes, most of it cooling between passes, and the trend was
already decided.

**MTP: gate 0 passed and the lever is real.** Acceptance 0.42943 (143/333), mean accepted length 2.29,
identical in every pass - against the fork's earlier 0/1191 on another model. Steady-state (first
request discarded, 6 passes interleaved, `bench/mtp-ab.sh`): base median **28.58 t/s**, MTP **33.77 t/s**,
**+18.2%**. One MTP pass read baseline speed with byte-identical draft statistics and a 13% slower eval
time across the board - thermal, the same effect that produced the phantom -19% in step 5. So the range
is 0 to +33%, median +18%; `docs/MTP-RESULT-2026-12-13.md` states it that way rather than quoting the
median alone.

Also this step: `bench/report.py` grew depth x KV matrix and drift views with a baseline-identical
regression diff; `docs/QUEUE.md` ranks the next six combos and marks the two that fail the strategy rule;
`bench/rent/` (dry-run default) and the MTP runbook were committed.

## 2026-12-13 - step 16: the fork's deficit is two of its own fusions, and it is not the kernels

The goal is a fork that is faster than stock, not one that explains why it is slower. Chain of evidence:

1. **Phase 0** (`docs/PROFILE-STOCK-2026-12-13.md`): both builds profiled back to back, same command. The
   fork's kernels are **faster** (1621 vs 1694 ms per run) with **fewer launches** (2372 vs 2414/token)
   and it is still 12% slower end to end: 70.5% GPU busy vs 83.8%.
2. **CUDA graphs are not the answer.** `GGML_CUDA_GRAPHS_PRE_VOLTA` unset means graphs are disabled on
   Pascal (`ggml-cuda.cu:6514-6529`), and the log confirms `disabling CUDA graphs due to GPU
   architecture` - so the fork runs the plain launch path, like stock. A proper interleaved A/B with
   graphs forced on (`=3`) changed nothing (ratio 0.992), and the traces show zero `cudaGraph*` calls.
   The fork's own docs claim `=3` is the default; it is not.
3. **Gap analysis** (`docs/GAP-ANALYSIS.md`, 75,569 and 71,560 gaps intersected with the CUDA API trace):
   93.4% of the fork's extra idle is in 50 us-1 ms gaps and **78% of it has no CUDA call in flight** - it
   is plain C++ in the dispatch loop, not the launch path and not sync points.
4. **Two sites account for all of it** (+731.7 ms of the +768 ms):

| site | fork host cost to enqueue | stock | over the run |
|---|---|---|---|
| `quantize_q8_1` after `dsv4_hc_pre_f32`, bimodal (958 at ~424 us, 932 at ~21 us) | **266.9 us** | 10.3 us | **+484.9 ms** (63%) |
| `ssm_conv_decode_fused_f32` | **139.6 us** | 13.0 us | **+246.8 ms** (32%), buys 1.15 ms of GPU |

5.7 ms/token of host time, against a total deficit of 5.5-6 ms/token. The fork loses the wall clock by
spending the CPU's time setting up two fusions that save microseconds on the GPU.

Two fix agents are rewriting the host side of each: cache/hoist the per-call work, keep the numerics
bit-identical, and if a fusion cannot be made cheap, gate it off - 1.9 ms/token is worth more than the
1.15 ms of GPU it buys. Then the fork has to beat stock end to end, on an idle box, or it does not count.
