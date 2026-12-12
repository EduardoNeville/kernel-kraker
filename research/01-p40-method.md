# 01 — The reproducible method behind the P40/P100 llama.cpp forks

Read for this: `p40-docs/{README,FINDINGS,CHANGES,RESULTS,QUICKSTART,BONSAI25}.md`, `HANDOFF.md`,
`AGENTS.md`, `CLAUDE.md`, `OPTLOG.md` (9,460 lines, 329 attempts), `tools/{gate,p40-bench,quick,ab-pp}.sh`,
`tools/p40-matvec/*`, `tools/depth-bench.py`, `p100-handoff/{README,CORPUS,VERIFICATION}.md`,
`p100-handoff/tools/{MEASURE.md,mmvq-harness,fa-fast.sh,server-sweep.py,sass-gemm}`,
`p100-handoff/release-sync/*.sh`, `p100-docs/{README,FINDINGS}.md`, `git log` on `p40-optimizations`,
OPTLOG 238–329.

Paths are relative to `~/pkgs/src/llama.cpp-p40` (branch `p40-optimizations`, HEAD `810c9b821`).
Wall-clock figures come from `git cat-file -p` committer timestamps and from the scripts' own stated
runtimes, not from prose.

---

## 1. The loop as practiced

### 1.0 Stage zero: price the card before reading code

`tools/p40-matvec/probe.cu` (121 lines, standalone `nvcc`, no model) prints streaming bandwidth,
dependent-load latency, DP4A, FFMA and HFMA2 (`p40-docs/RESULTS.md:110-123`). One compile, seconds to
run (`p40-docs/QUICKSTART.md:64`). On the P40: 253 GB/s against 346 on the datasheet, 95–110 ns
dependent load, 23.8 TOPS DP4A, 11.11 TFLOPS FFMA, **0.17 TFLOPS HFMA2 = 1/65 of FFMA**
(`p40-docs/FINDINGS.md:8-16`).

That last ratio is the fork's entire strategy (`p40-docs/README.md:42-50`,
`p40-docs/FINDINGS.md:20-21`). The method is "price the pipes and the bytes, then decide which *class*
of change exists", and every later hypothesis is a fraction of one of those numbers: a matvec at
135 GB/s on a 253 GB/s card has 1.9x of bandwidth headroom and zero instruction headroom
(`p40-docs/FINDINGS.md:115-121`).

### 1.1 The stages, in order, with real cost

**(a) Hypothesis from a profile.** One `GGML_CUDA_OP_PROFILE` run at production shape gives the share
table — 27B at depth: MUL_MAT weights 86%, RMS_NORM 10%, attention 1%, GDN 1%, rest 2%
(`p40-docs/FINDINGS.md:133-145`); Bonsai Q1_0: `MUL_MAT q1_0` 74%, fused RMS_NORM 12.5%, fused ADD
5.1% (`p40-docs/BONSAI25.md:22-30`). Read with its bias: the profiler brackets nodes with CUDA events,
so without CUDA graphs the norm/add share includes launch gaps, not kernel math
(`p40-docs/BONSAI25.md:31-33`).

**(b) Kernel harness on the shape that matters.**

```
./build/bin/p40-matvec q4_K 5120 17408 1     # one ggml_mul_mat: us and GB/s vs the ceiling
./build-opt/bin/test-backend-ops perf -o FLASH_ATTN_EXT -p "kv=262144,nb=1,.*type_K=q4_0"
```

`matvec.cpp` is 78 lines, links the tree's own libs, 5 warmup + 50 timed iterations
(`tools/p40-matvec/matvec.cpp:34,61-67`). The `-p`-filtered form costs ~7 s per shape against ~7 min
for the suite (`p100-handoff/tools/MEASURE.md:5-11`). For a new kernel body there is a third:
`p100-handoff/tools/mmvq-harness` slices real per-GPU weight blocks out of the GGUF (~73 MB), compiles
a candidate in ~4 s, runs it in ~3 s, and prints NMSE against a double-precision reference next to a
CPU model of the shipped path (`mmvq-harness/README.md:1-13`). That is what makes a kernel idea a
7-second loop.

The rule learned the hard way: **tune on the shape the model actually runs**
(`p40-docs/CHANGES.md:46-47`). The op-test shape `k=14336` flatters i-quants by ~20%; at the real FFN
shape `K=5120, M=17408`, iq2_xs reads 155 GB/s, not 191, and the winning geometry changes
(`p40-docs/CHANGES.md:46-57`). Conversely an isolated shape can lie: attempt 59's "delete the
activation" probe promised 3.7x and staging delivered 1%, because the probe removed fan-out *and*
traffic (`OPTLOG.md:997-1001`). Probe results are hypotheses; in-model A/B is the measurement.

**(c) In-model A/B, ABBA, one session, one binary.**

| tool | runs | cost | source |
|---|---|---|---|
| `tools/quick.sh` | rebuild `ggml-cuda`+`llama-bench`, one 5-token verify pass at 2k, 16 reps, median/min | ~10 s/run, ~35 s/pass | `tools/quick.sh:2-16`, `HANDOFF.md:45` |
| `tools/ab-pp.sh` | one `pp2048 -ub 2048` per arm, GPU temp beside each | ~1 min | `tools/ab-pp.sh:2-12` |
| `tools/p40-bench.sh` | the A/B matrix (2 models x 2 KV types x depth), `-r 3`, markdown | ~10 min | `tools/p40-bench.sh:18-29` |

Two properties matter more than the scripts. **ABBA in one session**: `quick.sh` runs `A B B A` and
prints each arm's env beside its number (`tools/quick.sh:18-19`); every P40 table is "interleaved
A/B/B/A, median of two runs each" (`p40-docs/RESULTS.md:56-57`). **Knobs are runtime env vars read in
the .cu**, so two arms share one build (`HANDOFF.md:124-126`): `mmvq.cu` costs ~90 s to rebuild and
touching `vecdotq.cuh` rebuilds ~200 template instances, ~25 min (`HANDOFF.md:124`). A compile per arm
is how a 30-experiment session becomes a 3-experiment session with 27 compiles.

**(d) Gate.** `tools/gate.sh` (63 lines), in this order for these reasons: resolve the pinned corpus
(`:4-7,13-14`); force `LD_LIBRARY_PATH` because RUNPATH points at the build tree (`:19-21`); verify
SASS headers (`:25-29`); warn on stray `llama-*` processes (`:31-35`); **run the metric first, on cold
cards, printing temperature** (`:37-44`); perplexity against the pinned corpus (`:46-49`); the op suite
— FA-only by default, full ~16k cases behind `--full`, with a note that FA-only is ~1% of the suite
(`:51-62`). Cost: minutes; `--full` **~25 min** (`:56`). The P40's own accuracy check is narrower:
`llama-perplexity -c 2048 --chunks 3`, f16 and q4_0 KV, 3.7519 → 3.7567 inside a ±0.14 band
(`p40-docs/RESULTS.md:96-107`, `p40-docs/QUICKSTART.md:76`), plus the op suite
(`p40-docs/RESULTS.md:125-133`).

**(e) Commit, one change per commit, message carries the measurement.** `CHANGES.md` says `git log`
holds the same information per commit (`p40-docs/CHANGES.md:1-6`). Messages are AI-written and the docs
say so, with the implication for upstreaming (`p40-docs/README.md:81`).

**(f) Release.** `refresh-build.sh`: refuse a dirty tree, archive the outgoing bundle with a file-count
check, copy `build-opt/bin`, drop unreferenced versioned `.so`s, write `diffs/` against
`merge-base upstream/master` (`release-sync/refresh-build.sh:12-74`). `sync.sh`: install docs, install
`gate.sh` **with the corpus beside it**, capture GPU/CUDA/CPU/OS, install the commit log, regenerate
wrappers, and **refuse to ship while any `@@PLACEHOLDER@@` is unfilled** (`sync.sh:33-112`).
`make-wrappers.sh`: one wrapper per binary that sets `LD_LIBRARY_PATH`, because RUNPATH would load the
wrong `libggml-cuda.so` (`release-sync/make-wrappers.sh:1-31`).

### 1.2 Wall clock

Five commits: `9ffa4b201` (fork) → `d22f66882` → `493e43aa2` span 2026-11-17 22:00 → 11-18 13:51; then
`ece061a6d`/`810c9b821` on 11-30 (Bonsai baselines + loader fix). **~16 h of wall clock for the code
work**, on a tree whose method already existed and whose OPTLOG already had 329 entries. That is the
honest marginal cost of "a new card on an existing fork".

| stage | keeper | dead end |
|---|---|---|
| rebuild, runtime knobs (`mmvq.cu`) | 90 s | 90 s |
| rebuild, header touched (`vecdotq.cuh`) | ~25 min | ~25 min |
| harness point (matvec, `-p` op) | 7 s | 7 s |
| in-model ABBA (35 s–1 min/arm) | 2–4 min | 2–4 min |
| gate (metric + FA eval) / `--full` | 5–10 / 25 min | — |
| commit + OPTLOG entry | 5–10 min | 3 min |

A keeper is 40 min–1 h; a dead end is 5–30 min; the CUDA rebuild dominates, not the measurement. The
P100 fork states it twice: harnesses "replaced ~27-minute measurement cycles with seconds"
(`MEASURE.md:3`), and attempt 92 is titled "a fast harness: stop paying 30 minutes per data point"
(`OPTLOG.md:2375-2390`).

---

## 2. Measurement traps and their countermeasures

The most transferable artifact in either fork. The P100 fork says it plainly: "These cost more time
than any kernel bug" (`p100-docs/FINDINGS.md:109-112`).

| trap | evidence | countermeasure |
|---|---|---|
| **Hot card.** ~10% clock lost after minutes of load; a hot reading looks exactly like a 20% regression | `p40-docs/RESULTS.md:7-9`, `p40-docs/README.md:31-32`; 30.8 cold vs 24.9 after a perplexity run (`tools/gate.sh:37-39`) | metric first, cold cards, temperature printed (`gate.sh:37-44`); ABBA in one session; ratio only |
| **Wrong corpus.** The band belongs to one file; another reads 2.7566 on every build, stock included | `tools/gate.sh:4-7`, `p100-docs/FINDINGS.md:113-115`, `p100-handoff/CORPUS.md:1-36` (generated by `cat docs/*.md \| head -c 800000`, drifted 420,098 → 422,246 bytes when the docs changed) | corpus in the repo, number in the same script (`p100-handoff/README.md:8`); band re-derived from stock |
| **A passing op suite is not correctness.** It runs one op with host syncs — exactly the condition under which a cross-stream race cannot fire | `p40-docs/QUICKSTART.md:80-81`, `p100-docs/FINDINGS.md:88-100` (two races passed ~14,600 cases for weeks; one dropped MTP acceptance 79% → 43%), `OPTLOG.md:9117-9139` | perplexity *first, not last*; for races, repeated unsynchronised runs or delay injection; `--full` before claiming clean (`gate.sh:51-57`) |
| **Arch gating that silently disables everything.** `61;80` or a native mixed box switches off every P40 decision and compiles the fp16 paths back in | `p40-docs/QUICKSTART.md:15-23`; gates use `__CUDA_ARCH_LIST__`, not `__CUDA_ARCH__`, because host launch code reads them (`p40-docs/CHANGES.md:103-105,148`) | single-arch build; test the predicate from host code too; make "which paths are live" a gate check |
| **fp16 live because the wrong predicate gates it.** `FAST_FP16_AVAILABLE` excluded 610; the fork's own fp16 code tested `cc >= VOLTA` or nothing | `p40-docs/FINDINGS.md:102-108`, `p40-docs/CHANGES.md:90-105` | one project predicate at every call site **and** in `get_alloc_size` |
| **Stale `.so` via RUNPATH.** A copied build loads the build tree's library; two different kernels once "agreed to seven digits", which was the tell | `p100-docs/FINDINGS.md:125-126`, `tools/gate.sh:19-21`, `make-wrappers.sh:4-6` | force `LD_LIBRARY_PATH` in every script; wrappers in the bundle; print the library sha (`refresh-build.sh:62`) |
| **Stale objects.** Editing a CUDA header does not always rebuild the template instances that include it | `p100-docs/FINDINGS.md:127-128` | touch the includers or rebuild the target explicitly (`tools/quick.sh:10`) |
| **Skipped cases that still say "passed".** `perf` silently drops large-KV cases when VRAM is taken | `p100-handoff/tools/MEASURE.md:14-18` | check for a live server; count the cases you expect |
| **Too-short generation at depth.** `-n 128` at 229k amortised a 2–3 s first-token cost over 30 passes: 12.2 t/s reported, 21.5 true | `MEASURE.md:43-48` | `-n 512` minimum at depth; report ms/token and the amortisation |
| **Compile/desktop contention.** Two regressions were first "measured" during a compile; GPU0 also serves the desktop and under `-sm tensor` the token rate follows it | `p40-docs/FINDINGS.md:109-114`, `OPTLOG.md:927-931` | stray-process check (`gate.sh:31-35`, `p40-bench.sh:15-16`); idle machine; under ~0.5 t/s is "unmeasured, not zero" (`OPTLOG.md:934-938`) |
| **Wrong shape, or a probe that moves two variables.** Op-test shape flatters i-quants 20%; a constant-activation probe drove speculative acceptance to 0% and invalidated the workload | `p40-docs/CHANGES.md:46-47`, `OPTLOG.md:988-1001` | production shapes; move one variable at a time |
| **A global guard that is too blunt.** "Decline any config whose Q tile is over 32 KB" fixed the 48-column case and broke `hsk=576` (57/57 → `invalid argument`) | `p40-docs/CHANGES.md:136-146` | the op suite caught it; guard by width/name |
| **A negative result is valid only for its workload.** CUDA graphs were rejected twice on plain decode, then measured +6.7% on the speculative path | `p100-docs/FINDINGS.md:131-132`, `p40-docs/FINDINGS.md:170-171` | record the workload beside the verdict |
| **A clean merge is not a correct merge.** Upstream's new `launch_fattn` parameter shifted an argument into a `bool`, no warning | `p100-docs/FINDINGS.md:133-135`, `OPTLOG.md:9420-9459` | numeric gates on the merge; keep pre-merge logits and diff KLD |
| **A dead component that looks like a tuning opportunity.** This 27B quant has no MTP head; a draft with the wrong vocab loads and silently declines, byte-identical to none | `p40-docs/FINDINGS.md:155-161`; Bonsai 2.5 MTP: 0/1191 accepted, −34% (`BONSAI25.md:55-77`) | prove the path is taken before tuning it (`p100-docs/FINDINGS.md:86`) |

Two of these are process, not instrumentation: **report temperature with the number** and refuse
cross-session comparisons (`gate.sh:41`, `ab-pp.sh:8-9`, `p40-docs/RESULTS.md:56-71`); and **quantify
against the measured ceiling**, 253 GB/s not 346 (`p40-docs/FINDINGS.md:10-11`) — a stale "~196 GB/s"
note once "proved" a target impossible (`p100-docs/FINDINGS.md:120-121`).

---

## 3. Which experiment classes win, which are dead

Of 200 `##` sections in OPTLOG, header verdicts are **86 KEPT, 36 REVERTED, 11 REJECTED, 8 explicit
"no gain"**. Four in ten survive — the right hit rate for a loop that costs 5–40 minutes per attempt
and can therefore afford to be wrong often.

### Winners (each produced a shipped commit)

1. **Instruction count in the dot product.** Attempt 1: 17.45 → 17.71 t/s by removing `__vsubss4`
   (`OPTLOG.md:44-58`). The P100's hot loop profiled at **412 instructions, 110 of them address math**
   (`OPTLOG.md:20-42`) — that table explains the whole fork. On the P40 the same class is PRMT sign
   forms: iq2_xxs 125 → 196 GB/s, iq2_s 142 → 205, iq3_s 146 → 203 (`p40-docs/CHANGES.md:79-88`),
   "the largest single win in the fork, and it needed no new kernel body" (`:79-80`).
2. **Geometry re-derived for the actual SM count and issue rate.** P100: `vdr` 2 → 4, more rows per
   block, then rows and warps scaled together (`OPTLOG.md:288,329,1017,1067`). P40: P100 geometry runs
   the FFN gate at 72 GB/s, 4 warps x 2 rows at 211 (`p40-docs/CHANGES.md:24-36`); i-quants go the
   other way, one warp per block (`:46-57`, commit `493e43aa2`). Highest yield, lowest risk, first
   sweep on a new card.
3. **Staging through shared memory** — P100's "Breakthrough: cooperative staging of x"
   (`OPTLOG.md:110`), q8_1 staging (`:774`), block-wide staging for multi-column (`:1222`). Only a small
   win on sm_61, where DP4A already cut instructions per byte (`p40-docs/FINDINGS.md:53-76`).
4. **Removing bytes and work that grow with context** — inherited and untouched: q4_0 KV dequantized
   into the attention tile, GQA-group fold (+26.6% decode at depth, `OPTLOG.md:2987`), compact causal
   mask (`:8787`). On the P40: +45%/+62% at 16k (`p40-docs/RESULTS.md:76-92`).
5. **Turning off a path that is wrong for the arch** — fp16 on sm_61 (`p40-docs/CHANGES.md:90-105`),
   and declining a fusion that de-stages half the FFN (`:106-121`, `p40-docs/FINDINGS.md:85-92`). Both
   deletions are 10%+ of decode.
6. **Host plumbing** — `fastdiv` because sm_60 has no integer divider (`OPTLOG.md:833-855`), concurrent
   peer copies (`:1339`), checkpoint buffers without zero fill, 100 → 49 ms (`:8972`).
7. **SASS surgery with a machine-checked invariant** — register-bank-fixed SASS for the fold GEMM
   (`OPTLOG.md:8856`) and attention (`:8924`), guarded by `u2cubin.py --check` in the gate
   (`gate.sh:25-29`). Bit-identical or not shipped.
8. **Batch-width-specific kernels for the verify path** (`OPTLOG.md:9093,9140,9226,9272,9379`),
   because a 5-column verify costs only 1.42x one token (`p40-docs/FINDINGS.md:162-164`).

### Dead classes (consistent across both forks)

| class | evidence | why |
|---|---|---|
| register caps, `__launch_bounds__`, unroll, prefetch, software pipelines | attempts 2–4, 8, 19–24, 47–51 (`OPTLOG.md:82-108,238,624,660,816`); "all worse; not latency-bound" (`HANDOFF.md:112`) | the kernel is issue/bandwidth-bound; extra registers cost occupancy |
| fp16 on sm_61 | 18 of 200 headers mention fp16; `p40-docs/FINDINGS.md:20-21` | 1/65 rate: wrong instruction set, not slow |
| attention occupancy/config sweeps | "neutral or worse, three ways" (`HANDOFF.md:107`), attempt 102 REVERTED (`OPTLOG.md:3095`), 2 blocks/SM rejected (`HANDOFF.md:57`) | the fp32 Q tile is the constraint |
| CUDA graphs on plain decode | attempt 81 no gain (`OPTLOG.md:1636`), P40 neutral 20.2/20.4 vs 20.4 (`p40-docs/FINDINGS.md:170-171`) | a 1600-op graph leaves no host time to recover |
| spec-decoding flag sweeps (`n_max`, `p_min`, draft vocab caps, draft top-p) | "nothing left in flag space" (`OPTLOG.md:1870`), "nothing to tune" (`:573`) | single digits, and acceptance falls |
| MMQ for multi-column | attempt 64 "REVERTED (decisive)" (`OPTLOG.md:1153`) | loses the staging |
| double-buffered staging, two-stream pipelines | attempt 96 REJECTED (`OPTLOG.md:2602`), `HANDOFF.md:113` | shared memory then limits occupancy |
| wide loads on quant blocks | +7% on the q4_0 dequant: an 18-byte block is never 8-byte aligned (`p100-docs/FINDINGS.md:82-84`), attempts 19–24 | alignment, not instruction count |
| per-shape cuBLAS algorithm | attempt 77 REJECTED (`OPTLOG.md:1487`) | one algorithm for one regime, not a table |
| internal AllReduce / TP on PCIe; `-sm layer` | −17% (`p100-docs/FINDINGS.md:79-81`), `OPTLOG.md:1663` | assumes NVLink |
| fold attention at short context | REJECTED on accuracy: 8–49x worse NMSE vs fp64 (`OPTLOG.md:8816-8836`) | accuracy, and the rule is exact-or-better math |
| ngram speculation; wrong-vocab drafts; absent MTP heads | 3x slower (`p40-docs/FINDINGS.md:165-169`), silent decline (`:157-161`), 0/1191 accepted (`BONSAI25.md:55-77`) | the mechanism is not there; no tuning reaches zero acceptance |
| bespoke i-quant kernel bodies | not attempted: the gap is LUT gathers, 8 types, "new code in the hardest part of the tree for a few percent" (`p40-docs/FINDINGS.md:201-207`) | cost/benefit, stated |

The dead list is what lets a new session reach for geometry and instruction count, and refuse to sweep
registers, graphs and flags again.

---

## 4. Tool inventory

| tool | what | runtime | change needed for a rented card |
|---|---|---|---|
| `tools/p40-matvec/probe.cu` (121 lines) | ceilings: streaming BW over occupancy geometries, dependent-load latency, DP4A, FFMA, HFMA2 | seconds, no model | `-arch=sm_XX`. The most portable artifact in the tree (`QUICKSTART.md:64`) |
| `tools/p40-matvec/matvec.cpp` (78 lines) | one `ggml_mul_mat` at exact `(type,K,M,ncols)`: µs and GB/s vs ceiling | 7 s | build against the same tree as the compared binary (`QUICKSTART.md:67-69`); re-derive the ceiling |
| `test-backend-ops` (shape-injected) | op timing and correctness; `make_test_cases_perf()` carries the production shape (`OPTLOG.md:2375-2390`) | 7 s/shape filtered; ~25 min full suite | re-inject shapes per model and GPU count; `perf` skips large-KV cases when VRAM is taken (`MEASURE.md:14-18`) |
| `p100-handoff/tools/mmvq-harness` | standalone kernel iteration on real GGUF slices, NMSE vs fp64, median of 200 | extract once, 4 s compile, 3 s run | re-run `extract.py` per model; `-arch` per card |
| `tools/gate.sh` (63 lines) | corpus-resolved PPL + tg256 + FA eval (+`--full`), cold-card/RUNPATH/stray-proc guards | 5–10 / 25 min | model path (`:11`), `-sm tensor` → single GPU (`:44,48`), `build-opt` vs `build` (`:16-18`), new band from the new card's stock build |
| `tools/p40-bench.sh` (29 lines) | the RESULTS matrix, markdown out | ~10 min | hardcoded model paths (`:11-12`) |
| `tools/quick.sh` (19 lines) | rebuild + one in-model pass, ABBA over two env settings | ~35 s | `build-opt` targets (`:10`), model path (`:12`) |
| `tools/depth-bench.py` | decode as context fills via `llama-server`, slot snapshots (fill/restore), free-VRAM watchdog | one prefill (~25 min) then seconds/snapshot | `MODEL`/`CORPUS`/`FLOOR_MIB` constants (`:26-28`), server args, `--mmproj`; the watchdog exists because GPU0 also runs the desktop |
| `p100-handoff/tools/fa-fast.sh` | 3 FA shapes, one number per `nb` | ~7 s each | **do not port**: hardcodes `/home/kaden/llama-opt` and `CUDA_VISIBLE_DEVICES=1` (`:3-5`) |
| `p100-handoff/tools/server-sweep.py` | sweep per-request speculative JSON fields against one cached 229k prefix | ~20 s/config after one ~25 min prefill (`MEASURE.md:20-28`) | `-np 1` mandatory; each slot allocates a full KV cache (`MEASURE.md:26-41`) |
| `p100-handoff/tools/sass-gemm/*` | extract/patch/verify SASS | ~40 s/experiment (`HANDOFF.md:139`) | dies on a different ptxas/arch |
| `release-sync/{refresh-build,sync,make-wrappers}.sh` | bundle: binaries, diffs vs merge-base, wrappers, environment capture, docs, placeholder guard | minutes | drop `/mnt/fast` NTFS assumptions (`sync.sh:9-15`) and the 2xP100 `qwen-server` wrapper (`make-wrappers.sh:37-103`) |
| `OPTLOG.md` + `HANDOFF.md` + `p40-docs/` | the record format: hypothesis, harness numbers, in-model numbers, gate line, verdict, and a "closed: don't re-sweep" table | free | nothing — this is what makes 40-second iterations worth anything |

---

## 5. What does NOT generalize from the P40

1. **The fp16 conclusion is GP102-specific and inverts elsewhere.** 1/65 (`FINDINGS.md:16,20`) is why
   "any fp16 kernel on this card is a bug"; on Volta+ the P100 fork's fp16 wins become correct again
   (`p40-docs/FINDINGS.md:23-30,53-76`).
2. **The P40's and P100's biggest wins are instruction-set artefacts.** `__vcmpne4`/`__vsub4` cost 11 SASS
   instructions on GP102 vs 6 for PRMT (`p40-docs/CHANGES.md:66-74`), so on sm_70+ the whole +22..35%
   i-quant table (`p40-docs/RESULTS.md:20-44`) evaporates. Symmetrically, staging bought 236 → 491 GB/s
   on sm_60 only because it lacks DP4A, and little here (`p40-docs/FINDINGS.md:53-76`). Read the
   instruction set before copying a fork.
3. **Everything is gated on a single-arch build** (`__CUDA_ARCH_LIST__ == 610`,
   `p40-docs/QUICKSTART.md:15-23`, `p40-docs/CHANGES.md:90-105`). A heterogeneous or multi-arch build
   silently gets stock llama.cpp — a hard blocker for one binary across cards.
4. **Shapes are model-family-specific.** The long-context work assumes head size 256 with GQA 6
   (`p40-docs/README.md:75-76`, `p40-docs/CHANGES.md:123-139`); a 14B with head size 128 gains +5.6% at
   depth against the 27B's +45.5% for the same code (`p40-docs/RESULTS.md:76-92`). Measured families:
   Qwen3 dense and Qwen3.5/3.8 GDN only (`p40-docs/README.md:73`).
5. **Speculative decoding's payoff is a model-file property.** No MTP head, or a draft vocab beyond 128
   tokens, and the path is silently dead (`p40-docs/FINDINGS.md:155-169`). Bonsai 2.5: 0/1191 accepted
   (`BONSAI25.md:55-77`).
6. **Single GPU only, and the gate itself is dual-GPU shaped.** "Nothing was tuned for two P40s"
   (`p40-docs/README.md:79-80`); the multi-column path uses P100 constants
   (`p40-docs/FINDINGS.md:205-208`); `gate.sh` runs `-sm tensor` (`:44,48`). Every P2P/thermal result in
   the P100 half is a PCIe two-card result (`p100-docs/FINDINGS.md:79-81,145-146`).
7. **Absolute numbers do not travel; ratios do.** 250 W cap, ECC on, 253 GB/s measured vs 346 spec
   (`p40-docs/RESULTS.md:3`, `p40-docs/FINDINGS.md:10-11`), ~10% clock lost to heat on a desktop case
   with a shared GPU0 (`OPTLOG.md:927-947`). Only GB/s-of-ceiling and interleaved ratios transfer.
8. **Manual steps that block automation.** Machine-specific model paths (`gate.sh:11`,
   `p40-bench.sh:11-12`, `quick.sh:12`, `depth-bench.py:26-28`); `fa-fast.sh` hardcodes another user's
   home; a per-model `extract.py`; the release refuses to ship until a human fills `@@PLACEHOLDER@@`s
   (`sync.sh:106-112`); SASS checks need the exact ptxas; the bundle lives on a possibly read-only
   NTFS mount (`sync.sh:9-15`).
9. **The perplexity band is a per-(tree, corpus) calibration.** 2.6209 ± 0.0199 belongs to one
   420,098-byte file (`p100-handoff/CORPUS.md:5-27`); the P40 pass uses another corpus and band
   (`p40-docs/RESULTS.md:96-107`). A new model needs a new corpus, a stock baseline, and a KLD
   reference against fp32.
10. **The numerical bar is stricter than "perplexity unchanged"**: exact-or-better math argued
    structurally — exhaustive CPU proofs, reduction-order analysis, whole-graph tensor hashing —
    because five significant figures over 30 chunks cannot see a low-bit change
    (`p100-handoff/VERIFICATION.md:1-64`). Skipping that is how a fork ships a race
    (`p100-docs/FINDINGS.md:88-100`).

---

## 6. Minimum viable harness: new model, new card, one day

Six files, ~400 lines, all of them already exist here to copy.

| hour | deliverable | copy from | done when |
|---|---|---|---|
| 0–1 | card probe | `probe.cu`, change `-arch` | you can state the four ceilings and the pipe the strategy must avoid |
| 1–2 | shape table | `matvec.cpp` (78 lines) | 3 real shapes at n=1 and verify width, as GB/s of ceiling |
| 2–4 | op harness on those shapes | `OPTLOG.md:2375-2390` pattern | a filtered `perf` case runs <10 s and matches the profile |
| 4–6 | gate, forked and pinned | `tools/gate.sh` | one command prints temp, tg256, PPL vs an in-repo corpus with a recorded sha256, the op filter, the library sha; band from stock on this card |
| 6–8 | ABBA in-model script | `quick.sh` + `p40-bench.sh` | one binary, two env settings, four interleaved arms, ratio beside both temps |
| 8–16 | run the loop | — | 3–5 candidates, each with harness line, in-model line, gate line, verdict |
| 16–18 | publish the record | `p40-docs/*`, `refresh-build.sh` | a reader reconstructs every number unaided |

Candidate order, justified by the hit rates in §3: (1) geometry/occupancy on real shapes, (2)
instruction count in the dominant loop (read the SASS mix first, `OPTLOG.md:20-42`), (3) bytes and work
that scale with context, (4) disable paths wrong for the arch, (5) host/launch plumbing. Day-one cut
list, stated so nobody adds it back: no bespoke dot-product bodies, no SASS patching, no multi-GPU, no
speculative-decoding tuning, no fp16 anything until the probe says fp16 is fast.

Two invariants to copy verbatim: **the denominator is the card's own ceiling, measured today**
(`p40-docs/FINDINGS.md:10-16`) — a 40% gain on a shape already at 95% of ceiling is impossible, and
saying so is most of the method's value; and **ship only what is exact (or proven better), shows in
interleaved in-model A/B, and passes the gate in the same session** (`VERIFICATION.md:1-64`,
`tools/gate.sh`, `tools/quick.sh:1-7`). Everything else is an OPTLOG note, not a commit.
