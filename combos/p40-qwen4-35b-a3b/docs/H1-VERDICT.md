# H1 verdict: the three geometry constants are refuted (measured 2026-12-12)

Hypothesis (proposal 01): on sm_61, q2_K runs two of four warps empty, q8_0 ignores the small-row flag
for the 32-value types, and q4_K gets one trip per warp. Changing the three constants was predicted at
**+6..16% per shape**.

Instrument: `p40-matvec --ab 0 2`, 100 rounds per shape, order swapped every round, scored with
`tools/ab_ci.py` (median of per-round ratios, 4000-sample bootstrap CI).

| shape | what the constant changes | median B/A | 95% CI | verdict |
|---|---|---|---|---|
| q2_K 2048x512 | nwarps 4 -> 2 (kill the empty warps) | **1.0225** | [0.9975, 1.0395] | TIE |
| q4_K 512x2048 | rows 4 -> 8 on the short-K path | **1.0115** | [0.9840, 1.0365] | TIE |
| q8_0 2048x2048 | rows 2 -> 4 when rows < 2048 | **0.9975** | [0.9745, 1.0230] | TIE |

All three CIs straddle 1.0. The largest point estimate is +2.2%, well inside the +/-2.1% resolution of
its own run. **The geometry lever does not exist on these shapes**, and the earlier reading that
suggested +6..16% (72.1 -> 80.1 GB/s in one session, then 93.0 from the same code an hour later) was
the instrument's noise floor, exactly as `docs/CALIBRATION.md` section 1 warned before this was rerun.

Calibration of the instrument against itself, same conditions: median **0.9995**, 95% CI
**[0.9685, 1.0080]**, i.e. **+/-1.98%**. A TIE on identical geometry is the correct calibration result,
and it is what the instrument reports.

What remains for this combo: the launch lane is closed (`moe_weighted_reduction_f32` already 40.6x per
token), the geometry lane is refuted here, and the hc-q8 pack was refused by the quality gate
(`packs/hc-q8/MANIFEST.md`: KLD 0.0282, top-1 94.3%). What is left is the shape of the step itself -
2,372 launches over a ~59-node serial chain per layer - which is a dependency-latency problem, not a
geometry or bandwidth one.
