# Calibration — what this rig can resolve

A measurement is a result only if it is larger than the instrument's own noise. That resolution is
**measured, not assumed**: on a fresh card/build pair the first run is the rig against itself. If the
same build does not beat itself by a clear margin, no downstream claim is measurable (`WORKLOG.md:14`).

## Measured 2026-12-12

Source: `results/calibration-2026-12-12.md` plus the correction below.

| quantity | value |
|---|---|
| **resolution, per shape, 100 rounds** | **+/-2.0%** (median ratio 0.9995, 95% CI [0.9685, 1.0080] on identical geometry) |
| resolution, per shape, 12 rounds | +/-12% - the same instrument, too few rounds |
| end-to-end tg128, same build, two sessions | 13.7% (26.50 vs 30.14 t/s) |
| end-to-end, in-session ABBA with cooling | not achieved: a burn-in leaves the card at 88 C and the 600 s cooling timeout expires first |
| KLD self-noise | 0.0072 at 30 chunks, 0.021 at 1 chunk (section 5) |

### The correction that matters: I used the wrong statistic

The first calibration reported "UNMEASURABLE at 12-16%" from the IQR of per-round ratios. The IQR
describes how much *individual* rounds vary (28-55% here, because the clock cannot be locked) - it says
nothing about how precisely the *median* is known, and that shrinks as 1/sqrt(samples).

Measured properly (`tools/ab_ci.py`, bootstrap CI of the median, 100 rounds, order swapped each round):

    identical geometry    median 0.9995   95% CI [0.9685, 1.0080]   -> +/-1.98%

So this card **can** resolve a 4% kernel effect, and the 15% figure in WORKLOG steps 9-10 was an
artifact of my statistic, not a property of the hardware. The failed fixes recorded earlier (no `-lgc`,
burn-in, longer samples) are still true and still worth knowing - they explain the per-round spread, not
the limit of the measurement.

## 1. The rule

**A result is claimed only if it exceeds the rig's measured resolution.** Three consequences:

- A speed claim is a statement about the **ratio**, never about two absolute numbers from two sessions.
- A ratio inside the resolution is not a result: it is a TIE (§3), not a small win.
- If the resolution has not been measured for this card/build/session type, the outcome is
  **UNMEASURABLE**, not "promising".

## 2. The ladder

Two instruments, two questions, two resolutions. Use the cheapest one that can answer the question.

### 2.1 Per shape — `bench/shape.sh`

For hypotheses about **one kernel**: geometry, warps, rows, trips. Each shape runs `--reps` rounds
alternating base/new (`bench/shape.sh:41`; `:27-28`), so the default `--reps 3` is 6 invocations per
shape — about 5 s at the harness's ~1 s per invocation (`bench/shape.sh:5`). It reports the ratio of
medians (`:145`), each arm's spread as `(max-min)/median` (`:144`), and a WIN only when **both** arms
are flat (`:147`, `:149`).

- Report: the ratio, both spreads, and the control shapes. Controls must read TIE
  (`bench/shape.sh:43-44`, `:49`, `:52`, `:55`, `:169`); a moving control means the comparison is
  broken, not the kernel.
- **Expected minimum detectable effect at 5 s/shape: ~5%.** That is also the harness's own WIN line
  (`bench/shape.sh:149`), so anything below 5% cannot be a WIN by construction, and a median of 3 per
  arm will not reliably resolve it either. Treat **5-8%** as the working floor until the table above
  says otherwise; `--reps 2` (4 invocations) is faster and worse.
- Do not quote absolute GB/s from this harness: one sync per invocation and card state move it 15-20%
  (`bench/shape.sh:9-11`, `docs/SHAPES.md:42-43`). It also refuses a card above 30 C or in use
  (`bench/shape.sh:94-98`).

### 2.2 End to end — `bench/run.sh`

For anything that must ship. Arms run A,B,B,A inside one session (`bench/run.sh:96`), n >= 3 per arm,
and **every pass `pass_cold`**:

- Each pass waits for <= 26 C (`bench/run.sh:52`, `:134`) and is labelled `pass_cold`
  (`:136`, `:162`). Any `pass_cold=false` exits 2 with a warning; the numbers stay in the ledger
  (`bench/run.sh:188-191`).
- `bench/report.py` warns below 3 samples before any claim under 5% (`bench/report.py:143-145`), and
  warns on runs labelled hot (`:148`).
- Report the ratio **with the observed cross-session spread beside it** (12-14% today, §4). If the
  ratio is smaller than that spread, it is an anecdote.

## 3. Verdict vocabulary

Exactly four words. No substitutes. Per-shape rules are computed at `bench/shape.sh:147-149`; for
end-to-end the same thresholds are applied by rule, with n >= 3 and every pass cold.

| verdict | rule | what it means |
|---|---|---|
| **WIN** | ratio >= 1.05, both spreads < 5%, every control TIE | bigger than the rig; safe to act on |
| **TIE** | `abs(ratio - 1) < 0.05` | below resolution; **not** evidence of no effect |
| **LOSS** | ratio <= 0.95 | slower. No spread guard on LOSS (`bench/shape.sh:148-149`), so a noisy one is re-run before it is quoted |
| **UNMEASURABLE** | spreads too wide, or a pass ran hot | nothing was measured; do not rank it |

Forbidden, because each one hides the difference between "measured" and "hoped": "within noise",
"roughly flat", "trending up", "not significant but promising", "looks like ~X%", and any percentage
quoted with no spread beside it.

**UNMEASURABLE is a legitimate outcome.** It gets written down with its reason — it is not rounded
into a TIE and not deleted. A hot pass makes the session UNMEASURABLE, not slow: the numbers stay
labelled `pass_cold=false` (`bench/run.sh:188-191`) and the finding is "this session could not
measure", never "the change regressed".

## 4. Known unresolvable — do not ask these instruments

- **KLD self-noise 0.0072.** Same build, same corpus, mean KLD `0.007202 +/- 0.000663`
  (`results/gate-kld.log:22`); the gate is `self + 0.02 = 0.0272` (`bench/expected.json:7`,
  `bench/verdict.py:287`). The CUDA path is not bit-deterministic, so KLD cannot see a change smaller
  than ~0.02. It is a sanity check, never the measurement of a kernel A/B.
- **Perplexity band 2.5%.** `max(2.5% of ppl, 2 x stderr)` (`bench/verdict.py:56-61`), 0.0705 on the
  recorded baseline (`bench/expected.json:4`). ppl can see >3% damage; it cannot see 1%.
- **Cross-session decode spread 12-14%.** The same build read 26.50 t/s and 30.14 t/s in two sessions
  (`WORKLOG.md:91`; `results/raw/p40-qwen4-35b-a3b-20261212T150526Z.jsonl`,
  `...150919Z.jsonl`). Absolute t/s from two sessions is an anecdote, never a comparison.

These are floors, not excuses: they decide which instrument to reach for, not that nothing is
measurable.

## 5. The CUDA path is not bit-deterministic (measured 2026-12-12)

Two identical `llama-perplexity --save-all-logits` runs at `-c 4096 --chunks 1`, same build, same
corpus, same flags, produced **different logits files**:

    sha256 c4ec290e752b04f24466...   vs   d220c465542184ded794...

and therefore different perplexity on the same chunk (5.9935 vs 5.9513, 0.7% apart). Comparing either
run against a saved reference gives a **non-zero KLD on identical code**:

| comparison (1 chunk) | Mean KLD |
|---|---|
| reference vs identical run 1 | 0.020981 +/- 0.001198 |
| reference vs identical run 2 | 0.020359 +/- 0.001188 |

So the kernel path's own reproducibility floor is ~0.02 at one chunk and ~0.007 at thirty (the gate's
`kld_max` of 0.0272 comes from the thirty-chunk number). Two consequences:

- **`kld_max` is a coarse gate.** Anything below ~0.03 at thirty chunks is indistinguishable from the
  card's own reproducibility, so KLD cannot referee a 5% kernel change - which is the same conclusion
  the per-shape instrument reached from the other direction (section 2).
- **No claim of bit-identity at 4k context is admissible.** At `-c 64` (the golden-check workload) two
  runs did hash identically, which is why `results/golden.json` is stable; that stability does not
  generalise to the 4096-context path, and the golden check must not be quoted as a bit-identity proof
  for the model at large.

Where the non-determinism comes from is not established. The candidates are reduction order in the
split-k GEMMs/MMVQ and atomics in the quantised dot products; separating them needs a run with
`GGML_CUDA_DISABLE_GRAPH`/fixed split-k, which has not been done.
