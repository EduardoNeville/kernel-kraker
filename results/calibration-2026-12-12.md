# Calibration, 2026-12-12, Tesla P40

Same library on both arms everywhere in this file. Any ratio away from 1.00 is rig noise.

## Part A - per-shape (`p40-matvec`, 50 iters = 1.5 ms per sample)

| shape | samples (GB/s) | spread |
|---|---|---|
| q4_K 512x2048 | 13.2, 18.3, 19.0, 19.3 | 46% |
| q2_K 2048x5120 | 69.1, 81.6, 87.9, 89.9 | 30% |
| q4_K 2048x1536 | 58.9, 64.8, 66.6, 68.9 | 17% |

## Three attempted fixes, all failed

| attempt | result |
|---|---|
| `nvidia-smi -lgc 1531` | **not supported on this GPU** ("Setting locked GPU clocks is not supported for GPU 00000000:83:00.0") - Pascal has no clock lock |
| 0.6 s samples (20000 iters), median of 10, three blocks | block medians 18.30 / 20.30 / 18.00 -> **12.8% between blocks**, per-run spread 26-47% |
| 6 s samples (200000 iters) | 17.2, 19.0, 19.6, 21.4 -> **24% spread** |
| paired interleaving (A,B in one loop, median of paired ratios) | ratios 0.868..1.253, **median 1.058, spread 44%** - pairing does not cancel it |
| 150 s burn-in to steady state (88 C, 1303 MHz), then paired | ratios 0.801..1.113, **median 1.038, spread 39%** |

The noise is not a slow drift that pairing can cancel, and not short-term jitter that averaging
absorbs: it is per-invocation variance of a passively cooled, power-capped 2016 card that also
serves this machine's desktop (the P40 drives the display, documented in the fork's FINDINGS).

## Part B - end-to-end tg128, same build, two sessions

| session | tg128 | temp start |
|---|---|---|
| 20261212T150526Z | 26.50 t/s | 24 C |
| 20261212T150919Z | 30.14 t/s | 25 C |

**13.7% spread on identical code.** The in-session ABBA-with-cooling number is not in this file: the
cooling gate timed out, because bringing a card that had just burned in at 88 C back to <= 40 C takes
longer than the 600 s default, and to <= 26 C is not realistic at all on this card.

## What this means

1. **The per-shape instrument cannot resolve anything below ~15%.** 5% kernel hypotheses are not
   measurable on this box with `p40-matvec`. It stays useful only as a smoke test ("did the shape
   get 2x slower?").
2. **The end-to-end instrument resolves ~14% across sessions**, and within-session ABBA should be
   better but is unquantified. This is the same conclusion the fork reached empirically: it trusted
   *ratios inside one session*, and its wins were 10-60%, never 5%.
3. **The cooling gate needs a realistic target on this card**: <= 40 C with a ~20 min timeout, not
   <= 26 C, and a session that never gets there is UNMEASURABLE rather than failed.
4. **Consequence for the plan**: a change is only worth measuring individually if its predicted
   effect is >= 15% end-to-end. Smaller changes get bundled and judged together, or not made. The
   geometry proposal's per-shape predictions (+6..16%) fall on both sides of that line, which is why
   the bisect in step 10 has to be a single combined patch judged end-to-end, not three.
