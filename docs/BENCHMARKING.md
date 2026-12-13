# Benchmarking — what runs, when, and what may never be published

The rule this file exists for: **a number that is not a line in `results/raw/*.jsonl` does not exist.**
Prose carries provenance (which session, which fingerprint), never a figure of its own.

One command runs the canonical suite for a combo and appends to the ledger:

    bench/run-suite.sh --combo p40-qwen4-35b-a3b --profile standard --dry-run   # the plan, 25 min
    bench/run-suite.sh --combo p40-qwen4-35b-a3b --profile standard             # run it
    bench/run-suite.sh --combo p40-qwen4-35b-a3b --profile standard --write     # run, then publish

| profile | what it measures | wall clock |
|---|---|---|
| `minimal` | the combo's baseline arm at depth 0, `llama-bench`, 3 reps | ~4 min |
| `standard` | minimal + pp512 + depth 32768 + the `vs-stock` server arms (stock, fork, both +MTP) | ~25 min |
| `full` | standard + the depth x KV sweep (4 depths x 3 KV, 2 drift re-runs) | ~90 min |

Engine flags are never restated in the suite: it passes `--arm-name` and `bench/run.sh` reads them
from `combos/<id>/engine-args.txt`, which `bench/gate.sh` reads too, so a gate cannot pass on a
configuration nobody benchmarks. 3 reps is a sweep point; a claim needs 5 (`docs/PROTOCOL.md` §3) and
is run by hand with `bench/run.sh --reps 5` plus `--interleave` for the A/B.

## 1. What is published

Three artefacts and nothing else:

| artefact | produced by | content |
| `BENCHMARKS.md` | `bench/publish.py --write` | every combo's published numbers, generated from `results/raw` |
| `combos/<id>/RESULTS.md` | `bench/report.py --write <id>` | that combo's tables, medians, A/B ratio, depth x KV grid |
| `results/raw/<combo>-<utc>.jsonl` | `bench/run.sh`, one line per llama-bench test | the ledger, committed, one file per session |

No screenshots. No numbers pasted into prose, issues or commit messages. No vendor bandwidth or
TFLOPS as if measured. No figure from a `/tmp` server log or a terminal scrollback: `bench/vs-stock.sh`
and `bench/mtp-ab.sh` write `results/vs-stock.log` / `results/mtp-ab.log` because `llama-server`
prints its own timing lines and this tree's `llama-bench` has no `--spec-*` flags
(`combos/<id>/docs/MTP-RUNBOOK.md` §1) — those logs are the record for the server arms, and the jsonl
ledger is the record for everything `llama-bench` measures.

## 2. Cadence and triggers

| trigger | profile | why |
| any change to the engine (fork patch, kernel, build flag, patch under `combos/<id>/patches/`) | `standard` | a speed claim needs the gates *and* the arms in one session |
| a new pack, quant or MTP sidecar | `standard` | the file changes, so `model_sha` changes: everything must be re-measured, not rescaled |
| engine upgrade (upstream rebase, driver or CUDA bump) | `full` | `engine_commit` and `lib_sha` move; depth x KV is where a rebase shows up |
| weekly, no code change at all | `minimal` | drift check: proves the published number still reproduces |
| before a release tag (`matrix.yaml` `release:`) | `full` | the release is a promise that the table is reproducible |

**A re-run with no code change is a thermal/drift record, not a new result.** Same `engine_commit`,
same `lib_sha`, same `model_sha`: the second reading is a drift measurement on the same instrument
(`results/depth-sweep.log` does exactly this with its two `drift-` arms). It may confirm a number or
show the card has drifted; it may never be quoted as an improvement, and two drift readings are never
averaged into a bigger n.

## 3. What must never be published

- **A pass with `pass_cold=false`, quoted as a comparison.** `bench/run.sh` exits 2 and leaves those
  lines in the ledger labelled; the session is UNMEASURABLE (`docs/PROTOCOL.md` §2), reported as a
  thermal artifact, never as a percentage. `results/raw/abandoned/` holds the run that taught us this.
- **A difference under the resolution.** The rig resolves ±2% per shape (100 rounds, same geometry)
  and ~15% end-to-end between sessions (`docs/CALIBRATION.md`). A ratio inside that band is a TIE, not
  a small win, and two absolute numbers from two sessions are not a comparison at all.
- **A number from a session with a foreign process on the card.** The voicebox tenant rule: something
  else was using the GPU (the voicebox service, a compile, a download, another agent's bench) while
  the numbers were taken, so nothing in that session describes this build. `bench/run-suite.sh`
  refuses to start, and `bench/run.sh` refuses again per invocation; a session that got one anyway is
  void and is moved, not published.
- **Anything from `results/raw/abandoned/`.** Abandoned means unmeasurable. It is kept for the
  post-mortem, never quoted, and `bench/report.py` does not glob the subdirectory.
- **"Speedup vs stock" without the stock build's own fingerprint from the same session**
  (`docs/PROTOCOL.md` §7). Two builds, one session, or no claim.

## 4. How a reader verifies a number

Every line in `results/raw` is one JSON object. The fields that make it checkable:

| field | what it proves |
| `model_sha` | sha256 of **every** shard, in order; `model_bytes` is their sum. Same weights or it is a different result |
| `lib_sha` | sha256 of `libggml-cuda.so` through its symlink — the actual kernel binary, not a version string |
| `engine_commit` | short HEAD of the engine tree (or `-` for a non-git build), next to `bin_path` |
| `argv` | the exact llama-bench command line; `ot` and `n_cpu_moe` are the two flags that decide it runs at all |
| `ts`, `pass`, `order`, `arm` | which session, which pass, and the A,B,B,A position: the ratio is recomputable from the log alone |
| `temp_start`, `temp_end`, `clocks_sm_start`, `clocks_sm_end`, `pass_cold`, `hot` | the thermal state; a `pass_cold=false` line is readable but not comparable |
| `kind=fingerprint` (first and last line of a file) | the whole machine: GPU, driver, VRAM, power cap, kernel, CPU, host, UTC |

    python3 bench/publish.py --check          # exit 1 if BENCHMARKS.md is not what the ledger renders
    python3 bench/report.py --self-test       # the parser and the tables against fixtures
    python3 bench/report.py --write <combo>   # RESULTS.md, regenerated from results/raw only
    sha256sum <each shard>                    # compare with model_sha, do not trust the filename

## 5. One card, one box

This is a **longitudinal record, not a leaderboard**. Nothing here ranks a P40 against another card,
and nothing here is a general "llama.cpp runs X at Y t/s" claim. Why:

- **The clock cannot be locked.** A P40 on this box has no usable clock lock (`nvidia-smi -lgc`
  fails), so SM clock falls as the card heats and every number is a reading of the card's state as
  much as of the engine.
- **Per-invocation variance is 28-55%.** Only the median over repetitions is stable, which is why the
  protocol asks for interleaved ABBA and reports ratios (`docs/CALIBRATION.md`).
- **The desktop shares the card.** The same box runs the user's own services; a session is only a
  session when the card is proven idle, at start and before every pass.

So a published number is a range plus a fingerprint plus a date, and the interesting signal is the
trend across sessions with the same `engine_commit` and `lib_sha` — never a single reading, and never
a cross-card comparison.
