# kraker-<card>-<model>

Optimized **<engine>** for **<model>** on **<card>**, with the measurements that justify it.

Not affiliated with, endorsed by, or sponsored by <model vendor>, NVIDIA, AMD, Intel, or the
ggml authors. Model names describe compatibility only. Card and vendor names are trademarks of
their owners.

## Result

| | stock <engine> <upstream-sha> | this build | |
|---|---|---|---|
| decode tg128, depth 0, <quant> | <x> t/s | **<y> t/s** | +<z>% |
| prefill pp512, cold | <x> t/s | **<y> t/s** | +<z>% |
| TTFT at <ctx> | <x> ms | **<y> ms** | |
| perplexity, pinned corpus | <x> +/- <d> | <x> +/- <d> | in band |
| KLD vs fp32 | <x> | <x> | <= baseline x 1.05 |
| top-1 agreement | - | <x> % | |

Card fingerprint (same session as the numbers above):

    GPU      : <name>, <vram>, driver <x>, CUDA runtime <x>
    stream   : <x> GB/s measured   (roofline denominator)
    dp4a     : <x> TOPS
    clocks   : <x> MHz SM before/after, <x> C before/after
    model    : <quant>, <bytes>, sha256 <x>

Roofline: `<bytes/token>` GB/token at <bw> GB/s = **<ceiling> t/s**; this build is at **<pct>%**.

## Reproduce

    ./VERIFY.sh                 # checks sha256, prints the fingerprint, runs 3 fixed prompts
    ./build.sh                  # rebuilds from a pinned upstream SHA + patches/
    bench/run.sh                # full protocol; writes results/raw/*.jsonl

## What is in it

| `patches/` | one patch per win, each with its measurement in the commit message, each arch-gated |
| `results/raw/` | one JSON line per run: clocks, temps, driver, command line, metric |
| `RESULTS.md` | generated from `results/raw/` only - the prose cannot drift from the data |
| `docs/` | write-up per patch: what it changes, why it should work, what it measured, what it broke |
| `LICENSE`, `NOTICE` | MIT for our code; the upstream commit SHA; a statement that files were modified |

Runtime libraries from the vendor, if any, sit in `lib/nvidia/` with their own `EULA.txt`. MIT covers
this repository's code and nothing else. The driver is never shipped; the tested driver branch is
stated above and in `NOTICE`.

## Known limits

- <what was not tested: context beyond X, second GPU, other quant types, other model sizes>
- <any arch-gated assumption, e.g. head size 256 with GQA 6>
- <the failure mode we saw once and could not reproduce>

## Numbers we do not claim

Anything measured in a different session, anything under 5%, and any comparison against software we
did not run ourselves on this card.
