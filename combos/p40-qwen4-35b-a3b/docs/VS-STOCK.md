# vs stock: what this combo owns, what it inherited, and what is just configuration

The published numbers (**28.32 t/s** decode, **33.77 t/s** with MTP; `README.md` "Result",
`docs/MTP-RESULT-2026-12-13.md`) have never been put beside **stock upstream llama.cpp, same card,
same pack, same session**, and without that denominator a reader cannot tell whether the bundle is worth
anything. This file fixes the accounting - which tier owns which delta - so the parent's measurement can
be attached to the right claim. No new numbers here; keeping the tiers apart is what stops a fork taking
credit for work it did not do.

## T0 - stock upstream, plus one prerequisite

`ca89968a2` (`hexagon: fuse post-norm residual add into RMS_NORM_MUL (#31822)`, branch
`base-ca89968a2`) **+ `patches/01-qwen4-pretokenizer.patch`**.

- The arch is already upstream at that commit (`git grep qwen4exp ca89968a2 -- src/llama-arch.cpp`),
  so stock parses the GGUF. It cannot tokenize it: `git show ca89968a2:src/llama-vocab.cpp` maps
  `qwen35` at 2583-2585 and has no `qwen4` arm - the `unknown pre-tokenizer type: 'qwen4'` failure in
  `WORKLOG.md` step 2. The pack's `tokenizer.ggml.pre` is literally `qwen4` (67 metadata keys).
- `patches/01` is six lines in `src/llama-vocab.cpp` mapping `qwen4` -> `PRE_TYPE_QWEN35` with
  `ignore_merges = true`, no compute (`README.md` "Why patch 01 exists"). **A prerequisite, not an
  optimisation**: excluded from every speed claim, included in every comparison. T0 is therefore always
  written **"stock + patch 01"**, never "stock".

## T1 - the inherited P40 fork, at `810c9b821`

`p40-optimizations` HEAD. All five P40 commits predate this programme's first commit (`32ab59b`,
2026-12-12): `9ffa4b201` (Nov 17), `d22f66882`, `493e43aa2` (Nov 18), `ece061a6d`, `810c9b821`
(Nov 30), on the P100 fork merged onto `ca89968a2` (`2d9297fcd`, `bbad6fcfb` = OPTLOG 329). Published
by that fork before this programme existed - `p40-docs/README.md` "Results", A/B against `ca89968a2`:

| model | upstream | fork | |
| Qwen3.8-27B IQ2_XS, f16 KV | 15.15 t/s | **20.68 t/s** | **+36.5%** (i-quant) |
| Qwen3-14B Q4_K_M, f16 KV | 21.7 t/s | **23.6 t/s** | +8.7% (K-quant) |

The work behind it is `p40-docs/CHANGES.md` §1-§7 (geometry and activation staging, i-quant PRMT
signs, three fp16 paths off, the FFN gate+up fusion declined on sm_61, fp32 tile widths, two
correct-outs, `p40-matvec`). **None of that is ours**; `README.md` "What's in it" restates the split.

## T2 - what this programme added, enumerated

| artefact | file | effect on compute |
| the loader/pretokenizer arm | `patches/01-qwen4-pretokenizer.patch` | **none** - maps a tokenizer enum; without it no run exists at all |
| the measurement instrument | `patches/tools/measurement-instrument.patch`, `patches/tools/kraker-geom.h` | **none by construction**: `KRAKER_MMVQ_GEOM=0` is the shipping geometry and the header states 0 is bit-identical to the code without the file (`kraker-geom.h:7-11`); only caller is `p40-matvec --ab` |
| the unproven candidate, the harness, the ledger | `patches/candidates/02-mmvq-smallk-geometry-UNPROVEN.patch`, `bench/*`, `tools/*.py` | none - the candidate is not in the measured build (TIE, `docs/H1-VERDICT.md`); the rest measures the engine, it is not the engine |

**Nothing in T2 changes compute.** `README.md` "Not done": "No kernel patch shipped." T2's expected
delta is **0%**, and the honest presentation is "the ability to measure T1 and T3 at all": any number
against stock belongs to T1 and T3, not to this programme's code.

## T3 - runtime configuration, not code

From `engine-args.txt` (`baseline: -ngl 999 -fa on -ot per_layer_token_embd=CPU`) and `MTP-RUNBOOK.md`:

| knob | value | what it is |
| layer offload | `-ot per_layer_token_embd=CPU` | moves the 12.08 GB PLE gather to the host - **required to fit at all**: 27.86 GB pack, 24 GB card (`WORKLOG.md` step 2) |
| attention, KV, MTP | `-fa on`, KV `f16` (fastest here, `README.md` "At depth"); `--spec-type draft-mtp` + `-md mtp-Qwen4-35B-A3B-Q8_0.gguf`, `-c 4096` | upstream flags plus one sidecar GGUF |

Every one of these exists at `ca89968a2`: `-ot` `common/arg.cpp:2725`, `-fa` `:1725`, `--spec-type`
`:4289`, `draft-mtp` `common/speculative.cpp:78`. **The MTP capability is upstream's**, not the fork's
and not ours (`p40-docs/CHANGES.md` "What this fork does not change" lists it as inherited).
Configuration is where a large part of the gain lives, and it is available to anyone running stock.

## The claim matrix

The unmeasured gap is **T0 vs T1** and **T0 vs T0+T3**; everything else is already in the ledger.

| comparison | expected | basis |
| **T0 -> T0** (control) | 1.00 | same binary twice; rig reads +/-2.0% per shape at 100 rounds (`docs/CALIBRATION.md`) |
| **T0 -> T1** | **large, but below the 36.5% headline**: this pack is `q2_K`, and the fork's biggest win is the i-quant PRMT path (`p40-docs/CHANGES.md` §2), which a K-quant never executes. The analogue is the K-quant row (+8.7%, 14B Q4_K_M) plus §1 geometry, which does reach `p100_kq23`/q4_K/q5_K | `p40-docs/README.md` "Results"; `CHANGES.md` §1-§2 |
| **T1 -> T2** | **0%**. Loader only | `patches/01` is six lines; `kraker-geom.h:7-11` |
| **T1 -> T1+MTP** | **+18.2% median, range 0 to +33%** | `MTP-RESULT-2026-12-13.md`: 28.58 -> 33.77 t/s, one thermal pass at baseline speed |
| **T0 -> T3** (config only, no MTP) | **unknown, possibly large** - `-ot` is not a speed trick, it is the difference between fitting and OOM | `WORKLOG.md` step 2: 27.86 GB pack, 24 GB card |

## Framing rules

**May** say: "X t/s against stock Y t/s, same card, same pack, same flags, same session, ratio from an
interleaved A/B" (`docs/PROTOCOL.md` §3); and "the fork this bundle builds on publishes +36.5% over
stock on a Qwen3.8-27B (2026-11), and that work is inside our baseline."

**May not** say "we improved llama.cpp by N%" where N is a T0 -> T1 delta; may not present `patches/01`
as an optimisation, or hide it - it must be disclosed as the prerequisite that makes the model
loadable; may not compare fork against stock across two sessions (spread **13.7%**, `CALIBRATION.md`);
may not attribute the MTP gain to our code or to the fork - it is an upstream flag plus a sidecar; may
not quote +18.2% without its **0 to +33%** range.

## The measurement plan, and what each row would mean

All rows **in one session, interleaved** (A,B,B,A; `PROTOCOL.md` §3), each pass `pass_cold` with
`temp_start`/`temp_end`, n >= 3, decode metric first on an idle card; ratios only, never an absolute.

| row | build | flags | instrument | what the row means |
| 1 | stock + `patches/01` | `-ngl 999 -fa on -ot per_layer_token_embd=CPU` | `llama-bench -p 512 -n 128 -r 3` | the missing denominator |
| 2 | fork `810c9b821` + `patches/01` | identical, same session | same | row2/row1 = the **T1** delta, what the fork is worth on a Qwen4. Above 1.15 is a claim; inside +/-13.7% is an anecdote |
| 3 | fork + MTP | row 2 + `--spec-type draft-mtp -md mtp-...Q8_0.gguf`, 4096 ctx, greedy, 256 tokens | `llama-server` + `bench/mtp-ab.sh`, **first request of each process discarded** | row3/row2 = the **T3-MTP** gain. `llama-bench` cannot express this arm: no `--spec-*` flags (`MTP-RUNBOOK.md` §1) |
| 1b (optional) | stock + `patches/01`, **no `-ot`** | `-ngl 999 -fa on` | `llama-bench` | expected to fail to fit; that failure *is* the T3 result - the offload buys fit, and any speed it happens to buy is a separate question |

Row-2 near 1.0 is the expected answer for a loader-only T2, not a failure; near 1.3 it reproduces the fork's published 27B delta and belongs to **T1**; row 3 at 1.0-1.1 is the MTP floor.

## Unattributed

- **Whether `patches/01` is a backport or our line.** `README.md` calls the mapping "as upstream master
  does", yet it is absent at `ca89968a2` and on every local branch (`p100-optimizations`,
  `remotes/qwen35`, `remotes/inkling`), and upstream master cannot be checked offline. Out of the speed
  claim either way.
- **Which build produced the published 28.32 / 33.77.** `VERIFY.sh` already warns the local
  `libggml-cuda.so` hash differs from the published one, and the instrument patch sits uncommitted in
  the tree (`git status`: `M ggml/src/ggml-cuda/mmvq.cu`, `?? ggml/src/ggml-cuda/kraker-geom.h`). The
  default path is documented bit-identical, so the number should stand - a caveat, not a fact.
- **Whether `810c9b821` (MTP draft-head Hadamard registration) is needed here.** The pack carries no
  `prism.hadamard.*` key, so probably not; no run has tested stock MTP acceptance on this model.

## UPDATE 2026-12-13: the fork is now FASTER - +6.3%

One three-line guard (`../../docs/KERNEL-FIXES.md`) declined a host-side optimisation that cost
7.7 ms/token to save 1.15 ms of GPU work. Re-measured interleaved in one session:

| | median |
|---|---|
| stock | 30.54 (30.86, 29.99, 30.54) |
| **fork, fixed** | **32.47** (32.29, 32.47, 33.73) |
| ratio | **1.063, +6.3%** |

Perplexity is identical with the guard on and off (4.6435 both), so the speed came from the host path,
not from cutting work. The section below is the *pre-fix* measurement, kept because it is the evidence
that the fix was needed.

## Measured, before the fix: the fork was SLOWER than stock on this model

2026-12-13, same card, same pack, same session, same flags (`-ngl 999 -fa on -ot per_layer_token_embd=CPU`),
two instruments because the result was surprising and needed confirming:

| arm | `llama-bench` tg128 | `llama-server` steady | what it is |
|---|---|---|---|
| **stock** | **31.67** (31.01, 32.33) | **28.39** | upstream `ca89968a2` + the loader patch |
| **fork** | **27.83** (27.19, 28.46) | **25.68** | P40 fork `810c9b821` + the loader patch |
| fork + MTP | - | 32.52 | the configuration published yesterday |
| stock + MTP | - | **32.95** | same speed, entirely upstream |

| comparison | ratio | |
|---|---|---|
| fork / stock | **0.879** (bench), 0.904 (server) | the fork is **-12% on this model** |
| (fork+MTP) / fork | 1.267 | MTP's contribution |
| (stock+MTP) / stock | 1.160 | MTP on stock |
| published / stock | 1.146 | what a reader actually gets |
| (stock+MTP) / (fork+MTP) | **1.013** | statistically the same |

The `llama-bench` numbers carry tight stddevs (0.21-1.71) and were reproduced in both orders
(stock, fork, fork, stock), so the sign is not in doubt. The fork is slower, consistently, at both
instruments.

**Why this is plausible rather than a bug**: the fork's sm_61 work was tuned on FFN shapes (K=5120,
M=17408) and on i-quants; this model's decode is dominated by K=2048 matvecs at small M and by a q2_K
expert stack. The geometry A/B in `docs/H1-VERDICT.md` already showed those tuned constants do nothing
on these shapes - it is consistent that they do worse than upstream's generic table.

## What the bundle should therefore recommend

**Stock llama.cpp + the MTP sidecar.** Not the fork.

- It is faster or equal on every measurement here (32.95 vs 32.52 with MTP; 28.39 vs 25.68 without).
- It is the upstream everyone already has; the loader patch is the only prerequisite.
- The fork's value on this combo is negative, and shipping it would be a downgrade dressed as an
  optimisation.

`patches/01` (the 6-line pre-tokenizer) remains required for both arms and is not a speed change.
The fork keeps its published value for **other** models - its own docs measure +36% on a 27B i-quant
and +8.7% on a 14B K-quant - and this combo is the counter-example that shows the tuning does not
generalise to every architecture. That is worth publishing precisely because it is inconvenient.
