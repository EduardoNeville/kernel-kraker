# Correctness gates

Three gates run before any speed claim (docs/PROTOCOL.md §6, `:103-113`). Each answers a different
question and each is blind to something. The blind spots are the reason this file exists: the band
in `bench/expected.json` is only useful to a reader who knows what it does not cover.

`bench/verdict.py` records the logs into `bench/expected.json` (the committed baseline) and re-checks
that the file still describes the logs. It is the only writer of that file.

## 1. `ops` — did a kernel break its isolated case

Runs `test-backend-ops test`, all backends, one op at a time (`bench/gate.sh:125,128`; `--fast` is
`-o MUL_MAT,FLASH_ATTN_EXT` and is explicitly not the gate, `bench/gate.sh:18,124`). Counts the
`N/M tests passed` summaries (`bench/gate.sh:130-131`), fails on a non-zero exit
(`bench/gate.sh:134-135`) and on a total below `ops_min` (`bench/gate.sh:136-137`) — that second
check is what stops a filtered run from passing as the suite.

Proves: every op case in the suite computes what the reference computes, on every backend.

Does **not** prove: anything about two kernels running at the same time. The suite runs ops one at a
time with host syncs between them, "which is exactly the condition under which a cross-stream race
can't happen" (`~/pkgs/src/llama.cpp-p40/p100-docs/FINDINGS.md:88-92`). Two real races — an attention
softmax writing over scores it still read, and a tensor-parallel peer copy overwriting an all-reduce
buffer — passed all ~14600 cases for weeks (`p100-docs/FINDINGS.md:93-98`); the second one only
showed as acceptance falling 79% → 43% when forced. Same caution from the P40 side
(`p40-docs/QUICKSTART.md:80-82`). Races need repeated unsynchronised runs, delay injection or an
in-op self-check; no gate here provides that.

Also: `test-backend-ops perf` silently skips large-KV cases when VRAM is taken and still reports
success (`p100-docs/FINDINGS.md:129-131`). The gate runs `test`, not `perf`, so this one is
avoided by construction — do not "save time" by switching modes.

## 2. `perplexity` — does the model still predict the pinned document

`llama-perplexity -m MODEL -f CORPUS -c 4096 $ENGINE_ARGS` (`bench/gate.sh:143,145`); the point
estimate is scraped from `Final estimate: PPL =`
(`bench/gate.sh:146`) and compared as an **absolute** half-width, `|ppl - expected| <= band`
(`bench/gate.sh:156-159`). `band` is not a percentage field.

Proves: this build still reads this corpus like the recorded build did, end to end (every kernel the
model touches, in the order the model touches them).

Does **not** prove: any speed number. Ops run first, so perplexity is measured post-load
(`bench/gate.sh:12-13`); it is a correctness gate, never a throughput quote.

Does **not** prove: anything portable across corpora. The band belongs to one file, byte for byte.
Another corpus reads **2.7566 on any build, stock included**, and was twice mistaken for a
regression (`p100-docs/FINDINGS.md:113-115`; `p100-handoff/CORPUS.md:72,77`). Hence the pinned
`corpus_sha256` and the refusal to run when the hash moved (`bench/gate.sh:119-120`). If a build
"regresses" perplexity by ~2% first, prove the corpus and the engine args are the recorded ones.

The band assumes run-to-run bit-identity of the same build: it is 0.5% of the value, tighter than
the `+/- 0.02421` sampling spread the run prints (which describes chunks, not repeats). A build that
lands outside should be reproduced before anything is reverted — as a check, not as a claim.

## 3. `kld` — two names, two different questions

Only runs when `results/kl-base.bin` exists; otherwise `SKIP` (`bench/gate.sh:173-175`). Create the
reference once with `--write-kl-base` (`bench/gate.sh:161-171`, ~0.6 GB/chunk, refuses to overwrite,
`:164`); a real comparison is `--kl-divergence --kl-divergence-base` (`bench/gate.sh:176-181`) and
`mean KLD <= kld_max` (`bench/gate.sh:186-191`). `-c` and `--chunks` must match the base or there is
no `Mean KLD` line and the gate fails (`bench/gate.sh:185`).

Name the base correctly, the two are different questions:

| baseline | question | band |
|---|---|---|
| an **all-fp32** run on the same prompts | did the numerics move? | relative, PROTOCOL §6 uses `<= baseline x 1.05` (`docs/PROTOCOL.md:109`) |
| the **same build** on the same prompts | is this path deterministic? | absolute, `self + 0.02` in `expected.json` (`kld_max`) |

A self-KLD of 0 says "the build repeats itself", not "the build is right". A KLD against an fp32
base is the accuracy question, and it catches what perplexity cannot: the P100 fork reverted a
`half2` KQ dot that perplexity could not tell apart (2.6097 either way) but per-lane error grew ×1.22
(`p100-docs/FINDINGS.md:76-82`). Never report one as the other.

## Commands

```bash
BIN=~/pkgs/src/llama.cpp-p40/build/bin
MODEL=~/models/qwen4-35b-a3b/Qwen4-35B-A3B-Q2_K-00001-of-00003.gguf

# all three gates, full op suite; tee the transcript -- gate.sh does not save its own output,
# and verdict.py reads the exit codes and UNBASELINED wording from it (bench/gate.sh:139,152)
bench/gate.sh --bin "$BIN" --model "$MODEL" 2>&1 | tee /tmp/gate-run.log

bench/gate.sh ... --chunks 3            # same gates, bounded perplexity/KLD
bench/gate.sh ... --write-kl-base --chunks 3   # one-time KLD reference
bench/gate.sh ... --dry-run            # print the exact commands, touch nothing

bench/verdict.py parse [--json]        # what the logs say (ops, ppl, corpus, KLD)
bench/verdict.py write                 # record them in bench/expected.json
bench/verdict.py check                 # exit 1 unless expected.json still describes the logs
bench/verdict.py --self-test           # synthetic pass / fail / unbaselined log sets
```

Nothing runs beside another llama process: a second one steals VRAM and a hot card reads like a 20%
regression (`bench/gate.sh:91-95,10-11`).

## The engine-args rule

The gate runs the benchmark's configuration, not its own: one arm from
`combos/<combo>/engine-args.txt`, word-split verbatim (`bench/lib.sh:125-145`), chosen by
`GATE_ARM` and defaulting to the first arm (`bench/gate.sh:66-74`). `GATE_ARGS` overrides the file
and says so on stderr (`bench/gate.sh:69-72`). `bench/run.sh:87` reads the same file, so a gate can
only pass on a combination the benchmark also runs. Env vars are not engine flags — prefix the
command instead (`combos/p40-qwen4-35b-a3b/engine-args.txt:8-11`).

## When a gate says UNBASELINED

`UNBASELINED` means "the gate is not armed yet": no `ppl` (`bench/gate.sh:152`), no `band`
(`bench/gate.sh:153-154`, which does fail), or no `kld_max` (`bench/gate.sh:186-187`). The run is
clean, so record it: `bench/verdict.py write` copies ppl, the corpus sha256, the op count and (when
`results/gate-kld.json` exists) `kld_max = self + 0.02` into `bench/expected.json`, keeping any
other combo untouched, and does nothing when the numbers did not change. Commit the file — the logs
themselves are gitignored (`.gitignore:8-10`), so `expected.json` is the record.

## Current baseline

| field | value |
|---|---|
| combo | `p40-qwen4-35b-a3b` (arm `baseline`: `-ngl 999 -fa on -ot per_layer_token_embd=CPU`) |
| ops | 20062/20062, exit 0 (`ops_min` 20062) |
| ppl | 2.8181, band ±0.0141 (0.5%, absolute) |
| corpus | `p100-handoff/ppl-orig.txt`, 420098 bytes |
| corpus sha256 | `b18e21d1353cdc194a6e8dda9dfeeec2bf85d2057f826c217b7e59973b8fd8bb` |
| KLD self / `kld_max` | not recorded — `results/gate-kld.json` did not exist when this was written; the KLD gate ran `SKIP` (no `results/kl-base.bin`) |
| recorded | 2026-12-12T17:53:51Z by `bench/verdict.py write` from `results/gate-{ops,perplexity}.log` + `/tmp/gate-run.log` |
