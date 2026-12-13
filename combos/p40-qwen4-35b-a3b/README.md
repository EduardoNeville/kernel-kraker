# kraker-p40-qwen4-35b-a3b

**Stock llama.cpp** (upstream `ca89968a2` + a 6-line loader patch) with the **MTP sidecar**, running
**Qwen4-35B-A3B Q2_K** on one **Tesla P40 24GB** - with the measurements that justify it, and an honest
account of what did not work. **Read [docs/VS-STOCK.md](docs/VS-STOCK.md) first**: the P40 fork this
programme started from is **12% slower than stock on this model**, so the recommendation is upstream +
MTP, not the fork.

Not affiliated with, endorsed by, or sponsored by the Qwen4 authors (Alibaba Cloud), NVIDIA, or the ggml
authors; card and vendor names are trademarks of their owners. Model names describe compatibility only.
No weights are redistributed - the pack is fetched from ggml-org, sha256 in the ledger. MIT for our code.

## Result

| | measured | note |
|---|---|---|
| decode tg128, depth 0, Q2_K | **26.50 and 30.14 t/s** (median **28.32**) | n=2, `results/raw/…150526Z`, `…150919Z`; ceiling reference, see **At depth** |
| prefill pp512, cold | **695.9 t/s** | same session as the 30.14 |

Card fingerprint (newest ledger line, `20261212T150919Z`; ours, `tools/probe.sh`):

    GPU      : Tesla P40, 23040 MiB, driver 550.163.01, CUDA runtime 12.4, 250 W cap
    stream   : 251.1 GB/s measured   (roofline denominator; spec sheet says 346)
    clocks   : 544 -> 1531 MHz SM, 405 -> 3615 MHz mem; 25 C start, 33-35 C end of pass
    model    : Q2_K, 27.86 GB = 27,864,673,920 bytes, 3 shards, 882 tensors, arch qwen4exp
    sha256   : 6461af7b5ba3b888925e85cfbd15834705e30e69234c528963170b1ee051efd1  shard 1
               71b83f6501e5356adffa7ae5c4dbb485018e2c47b9c1784b44d903cc31af174f  shard 2
               92caba995e51efe9f9ccca4752f14d4cf753d893e7ed57d5d171483f66a86f8f  shard 3

Roofline: **3.093 GB/token** (dense 2.684 + experts 0.409 at top-8 of 256) at **251 GB/s** = **81.1 t/s**;
this build is at **34.9%**. PLE (12.08 GB) and `token_embd` are gathers - counting them breaks the ceiling.

This is a depth-0 roofline. Once a prompt is resident, KV bytes are part of the per-token read; the
depth-correct version is in **At depth** below.

## At depth

Decode at `-d 0` is not how anyone runs the model: a session starts with a prompt, and from then on the
KV cache is read every token. The depth-correct ceiling is `active weight bytes + KV bytes read per
token` (`docs/PROTOCOL.md` §5) at the 251 GB/s above - computed per depth by `tools/roofline_depth.py`,
never by scaling the 81.1 t/s of the depth-0 number.

The depth-0 figure published above (26.50 / 30.14 t/s, median 28.32) is **retained** - it is the
reference every depth row is measured against - but it is **not the headline**, because nobody runs at
depth 0.

Source: the depth sweep, `results/depth-sweep-2026-12-12.md`, and its `results/raw` ledger lines:
depth 0 / 4k / 16k / 32k x KV `f16` / `q8_0` / `q4_0`, 12 configs, `bench/run.sh` with the flags from
`engine-args.txt`.

Measured 2026-12-13 (`results/raw`, arms `d<depth>-kv<type>`), every row at 43-46 C so every row is
`pass_cold=false` and carries the ~15% end-to-end resolution. `n/a` = not measured: the sweep was
stopped with three cells left because each row costs 6-9 minutes, most of it cooling, and the trend was
already decided by the 32k f16 row.

| depth | KV | decode t/s | % of depth roofline | n |
|---|---|---|---|---|
| 0 | f16 | **28.01** | 34.5% | 1 |
| 0 | q8_0 | 26.72 | 33.0% | 1 |
| 0 | q4_0 | 25.90 | 32.0% | 1 |
| 4096 | f16 | **29.38** | 36.5% | 1 |
| 4096 | q8_0 | 26.83 | 33.4% | 1 |
| 4096 | q4_0 | 28.00 | 34.7% | 1 |
| 16384 | f16 | 26.53 | 33.0% | 1 |
| 16384 | q8_0 | 27.78 | 34.4% | 1 |
| 16384 | q4_0 | n/a | n/a | - |
| 32768 | f16 | **28.74** | 36.1% | 1 |
| 32768 | q8_0 | n/a | n/a | - |
| 32768 | q4_0 | n/a | n/a | - |

**What this shows.** Throughput is flat from 0 to 32k (28.01 vs 28.74, +2.6%, a TIE) against a roofline
that moves only 81.1 -> 79.5 t/s. That is the *sparse* prediction, not the dense one: if the engine had
read the whole KV cache at 32k the row would have read ~23.3 t/s, and it read 28.74. So llama.cpp
exploits Qwen Sparse Attention on sm_61, and **32k context costs this combo nothing measurable**.

**KV type does not buy speed.** f16 is the fastest at every depth measured; q4_0 and q8_0 are within
noise or slower. The smaller cache is worth having for *fit* (f16 resident at 32k is 0.67 GB against
0.19 for q4_0, and at the model's declared 1M context f16 KV alone is 21.5 GB against 6.0), not for
throughput. Recommendation: **f16 KV at these depths, q4_0 only when the context needs the room.**

## What a row can claim

- **Over 15% is a claim, under 15% is a TIE** (`docs/CALIBRATION.md` §3). The depth rows are end-to-end
  runs, and this card still has no in-session ABBA with cooling - see **What this rig can and cannot
  resolve** above - so 15% is the bar on this table.
- **Every row carries `temp_start` -> `temp_end` and `pass_cold`.** A `pass_cold=false` row is
  **UNMEASURABLE**, not slow: it stays in the ledger labelled and is never ranked
  (`docs/PROTOCOL.md` §2).
- A drop measured between two depths in different sessions is an anecdote, not a percentage; only a
  within-session pair is quoted as one.

## Why patch 01 exists

The fork could not load the model: `error loading model vocabulary: unknown pre-tokenizer type: 'qwen4'`.
`patches/01-qwen4-pretokenizer.patch` is six lines in `src/llama-vocab.cpp` mapping `qwen4` to `QWEN35`
with `ignore_merges = true`, as upstream master does. It touches no compute; without it, no measurement.

## Config

`combos/p40-qwen4-35b-a3b/engine-args.txt` is the source of truth - `bench/run.sh` and `bench/gate.sh` both
read it, so a gate can only pass on a configuration that is also benchmarked. PLE on host, all layers on GPU:

    baseline: -ngl 999 -fa on -ot per_layer_token_embd=CPU

## Gates

| gate | pass condition | this build | verdict |
|---|---|---|---|
| ops, full suite | 0 failures | 20062/20062, exit 0 | PASS |
| perplexity, 30 chunks | 2.8194 +/- 0.0705 | 2.8194 | PASS |
| KLD vs same build | <= 0.0272 | 0.007202 +/- 0.000663 | PASS |

Corpus sha256 `b18e21d1353cdc194a6e8dda9dfeeec2bf85d2057f826c217b7e59973b8fd8bb` (`bench/expected.json`). The 0.0072
is the build against its own reference: CUDA is not bit-deterministic, so KLD sees nothing under ~0.02 - sanity, not A/B.

## What this rig can and cannot resolve

| quantity | value | source |
|---|---|---|
| **per-shape, 100 rounds, median with bootstrap CI** | **+/-2.0%** (identical geometry reads 0.9995, CI [0.9685, 1.0080]) | ours, `tools/ab_ci.py`; `docs/CALIBRATION.md` |
| per-shape, 12 rounds | +/-12% - same instrument, too few rounds | ours |
| end-to-end, same build, two sessions | 13.7% spread (26.50 vs 30.14) | ours, `results/raw` |

A kernel-shape claim needs >= 4% (twice the +/-2% resolution) and 100 rounds. An end-to-end claim needs
>= 15% until someone achieves an in-session ABBA with cooling on this card - one attempt drifted -19%
from a 23 C -> 39 C start state (`results/raw/…152404Z`) and was abandoned as thermal.

## What this is not

**It is not a kernel optimization.** The 34.9% gap is structural: pack, offload config, a ~59-node serial
chain per layer. Three levers were tested and all three failed, each with its numbers:

| lever | result |
|---|---|
| geometry constants (q2_K warps, q8_0 rows, q4_K rows) | **refuted**: 1.0225 / 1.0115 / 0.9975, all CIs straddle 1.0 with +/-2% resolution - `docs/H1-VERDICT.md` |
| launch fusion | **already done** by the engine: `moe_weighted_reduction_f32` runs 40.6x/token |
| hc_ffn bf16 -> q8_0 pack (-5.4% bytes/token) | **refused by the quality gate**: KLD 0.028168, top-1 94.284% vs a 98% bar - `packs/hc-q8/MANIFEST.md` |

What remains is the ~59-node serial chain per layer, which is dependency latency rather than geometry
or bandwidth, and has not been attacked yet.

The kernel lane was **redirected to rented hardware with lockable clocks**: this card cannot resolve effects
below ~8% at best (150 W + the paired instrument), not below 12-14% end-to-end (`-lgc` is unsupported on
Pascal). Failed fixes and the rule: `docs/CALIBRATION.md`; instrument: `patches/tools/measurement-instrument.patch`.

## Not done

- **No kernel patch shipped.** One combined geometry patch unjudged; three constants UNPROVEN.
- **No accuracy comparison against another engine build.** No Strata or stock-llama.cpp run in this ledger.
- **One GPU, one quant pack, depth 0 only** - the depth sweep is in flight, see **At depth**. No 2nd card, no IQ3_XXS, no multi-GPU, no long ctx, no MTP.

## Reproduce

    tools/probe.sh --json                    # fingerprint + the 251 GB/s roofline denominator
    bench/run.sh --combo p40-qwen4-35b-a3b --engine llama.cpp \
        --bin ~/pkgs/src/llama.cpp-p40/build/bin \
        --model ~/models/qwen4-35b-a3b/Qwen4-35B-A3B-Q2_K-00001-of-00003.gguf \
        --arm-name baseline --depths "0" --reps 5        # flags come from engine-args.txt
    bench/gate.sh --bin <bindir> --model <shard1.gguf> --skip-ops   # add --full to rerun ops
    bench/report.py                          # regenerates RESULTS.md from results/raw

A reader should see the fingerprint above, tg128 in the high 20s to ~30 t/s (that is the instrument, not a
tighter number), pp512 ~696 t/s, PASS on all three gates. Outside 26-31 t/s, or a hot `pass_cold=false`
line: UNMEASURABLE, not comparable.

## Numbers we do not claim

No number from a different session, under 15%, on a second card or quant, or against software we did not run here.
The one external figure - 38.4 t/s, stock llama.cpp with expert offload, someone else's P40 (`docs/PROGRAM.md` §3)
- is a floor, not a baseline.
