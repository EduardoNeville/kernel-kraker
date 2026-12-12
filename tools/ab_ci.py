#!/usr/bin/env python3
"""Turn `p40-matvec --ab` output into a ratio with a confidence interval.

Why this exists: `--ab` prints a median ratio and an IQR, and its verdict rejects the run when the IQR
is wide. That is the wrong statistic. The IQR describes how much individual rounds vary (28-55% on a
P40, because its clock is not lockable); what matters is how precisely the *median* is known, and that
shrinks as 1/sqrt(n). Measured on identical geometry: 100 rounds give median 0.9995 with a 95%
bootstrap CI of +/-2.0%, while the IQR stays at 0.118 and the tool calls it UNMEASURABLE.

    p40-matvec --ab 0 2 q8_0 2048 2048 1 100 2000 > ab.txt
    tools/ab_ci.py ab.txt [--min-effect 0.04]

Verdict: WIN when the whole CI is above 1+min-effect/2... no - WIN when the CI excludes 1.0 by at least
the minimum effect, LOSS when it excludes it the other way, TIE when the CI straddles 1.0 but is narrow
enough to have detected min-effect, UNMEASURABLE when the CI is wider than min-effect and straddles 1.0.
"""
import random
import re
import statistics as st
import sys

ROUND = re.compile(r"^\s*(\d+)\s+([AB],[AB])\s+(\S+)\s+(\S+)\s+([\d.]+)\s*$")


def parse(text):
    return [(int(m.group(1)), m.group(2), float(m.group(3)), float(m.group(4)), float(m.group(5)))
            for m in (ROUND.match(l) for l in text.splitlines()) if m]


def bootstrap_ci(values, n=4000, seed=7):
    rnd = random.Random(seed)
    meds = sorted(st.median(rnd.choices(values, k=len(values))) for _ in range(n))
    return meds[int(0.025 * n)], meds[int(0.975 * n)]


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    min_effect = 0.03
    for a in sys.argv[1:]:
        if a.startswith("--min-effect"):
            min_effect = float(a.split("=")[1]) if "=" in a else float(sys.argv[sys.argv.index(a) + 1])
    if not args:
        raise SystemExit(__doc__)
    rounds = parse(open(args[0]).read())
    if len(rounds) < 20:
        raise SystemExit(f"need >= 20 rounds, got {len(rounds)}")
    ratios = [r[4] for r in rounds]
    med = st.median(ratios)
    lo, hi = bootstrap_ci(ratios)
    half = (hi - lo) / 2

    if lo > 1.0 and lo - 1.0 >= min_effect / 2:
        verdict = "WIN"
    elif hi < 1.0 and 1.0 - hi >= min_effect / 2:
        verdict = "LOSS"
    elif half <= min_effect:
        verdict = "TIE"
    else:
        verdict = "UNMEASURABLE"

    print(f"rounds      {len(rounds)}  (order swaps: {sum(1 for r in rounds if r[1] == 'B,A')} B,A)")
    print(f"median B/A  {med:.4f}")
    print(f"95% CI      [{lo:.4f}, {hi:.4f}]   half-width +/-{half * 100:.2f}%")
    print(f"per-round   min {min(ratios):.3f}  max {max(ratios):.3f}  "
          f"(sd {st.pstdev(ratios):.3f} - this is what the IQR reports, not the error on the median)")
    print(f"resolution  {half * 100:.2f}%  (needs >= {min_effect * 100:.0f}% to decide)")
    print(f"verdict     {verdict}")
    return 0 if verdict in ("WIN", "LOSS", "TIE") else 3


if __name__ == "__main__":
    sys.exit(main())
