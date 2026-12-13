# The harness

Status 2026-12-12: `bench/run.sh`, `bench/lib.sh`, `bench/gate.sh`, `bench/golden.sh`,
`bench/expected.json` and `bench/report.py` are in the tree. Every flag below was read from the
script or its `--help`; every command was dry-run (`--dry-run`) or self-tested (`--self-test`) on
this checkout, and the cooling gate was exercised against a stubbed `nvidia-smi`. Two things are
still contracts, not code: **`--engine` is a recorded label, not a dispatcher** (§5), and **the
stage-3 sweep is a loop you write** (§4).

| file | job | writes |
|---|---|---|
| `bench/lib.sh` | sourced helpers: cold check, per-pass cooling gate, fingerprint, shard expansion, sha256, llama-bench JSON parser | nothing |
| `bench/run.sh` | one measurement session, A/B interleaved, one JSON line per llama-bench test | `results/raw/<combo>-<utc>.jsonl` |
| `bench/gate.sh` | PROTOCOL §6 gates: op suite, perplexity vs `expected.json`, KLD vs `results/kl-base.bin` | `results/gate-{ops,perplexity,kld}.log` |
| `bench/golden.sh` | 32 greedy tokens + hashed log-probs, diffable by a stranger | stdout JSON; `results/golden.json` with `--write` |
| `bench/report.py` | tables from the raw lines: medians, A/B ratio, roofline efficiency, depth x KV matrix, drift re-runs | stdout; `combos/<combo>/RESULTS.md` with `--write` |
| `tools/probe.sh` | measured stream bandwidth — the only legal roofline denominator | `/tmp/kraker-probe` |
| `tools/gguf_info.py` | GGUF header -> geometry, bytes per token, ceiling | stdout JSON |

## 0. Once per card, before any benchmark

    tools/probe.sh --json > results/card.json        # 251-253 GB/s on a P40, not the 346 spec sheet
    tools/gguf_info.py /models/Qwen4-35B-A3B-Q2_K-00001-of-00003.gguf \
                       /models/Qwen4-35B-A3B-Q2_K-00002-of-00003.gguf --bw=251

`probe.sh` needs `PROBE_SRC` (default `~/pkgs/src/llama.cpp-p40/tools/p40-matvec/probe.cu`) and an
`nvcc` that can build `sm_61`; it exits 2 if the source is missing. `--bw` is measured. Paste the
ceiling `gguf_info.py` prints into `matrix.yaml` as `roofline_tps:` — `report.py` reads that key.

## 1. Stage 2 — baseline (1-2 GPU-h)

Idle card, <= 30 C, no compile or download running. `run.sh` refuses to start if a
`llama-bench|cli|server` process is resident, labels a run started above 30 C hot, and before
**every** pass waits for the card to fall to `--max-temp` (PROTOCOL §2: model load alone heats the
card ~4 C per pass, so a start-only gate turns the last arm of an A/B into a fake regression).

    BIN=$HOME/pkgs/src/llama.cpp-p40/build/bin
    M=/models/Qwen4-35B-A3B-Q2_K-00001-of-00003.gguf      # shard 1 only; lib.sh expands the rest

    bench/run.sh --combo p40-qwen4-35b-a3b --engine llama.cpp-p40 \
      --bin "$BIN" --model "$M" --arm-name stock-p40 \
      --engine-args "-ngl 999 -fa on -ot per_layer_token_embd=CPU --n-cpu-moe 32" \
      --depths "0,4096,16384" --reps 5 --quant Q2_K

`--dry-run` prints that exact `llama-bench` command and the JSON template, touches nothing. A real
run writes a `kind=fingerprint` line at start and end and one line per `llama-bench` test between
them. `-d` must come from `--depths` (refused inside `--engine-args`); `-r/-p/-n` are added only
when absent (`KRAKER_PP`, `KRAKER_TG` override the `-p 0 -n 128` default). Three quant points =
three runs with a different `--model` each.

### Cooling gate, per pass

Before each pass `run.sh` calls `kraker_wait_cool <max_c> <timeout_s>` (`bench/lib.sh`), which polls
`nvidia-smi --query-gpu=temperature.gpu` every 15 s and prints every poll to stderr:

| flag | default | meaning |
|---|---|---|
| `--max-temp C` | 26 | the pass may not start above this; also the `pass_cold` threshold |
| `--cool-timeout S` | 600 | give up after this long, **abandon** the run (`exit 1`) |

A timeout is not a bad card: it means nothing was measured and the session is dropped, with
`run.sh: ... run ABANDONED ...` on stderr. A missing `nvidia-smi` reading is treated the same way,
because "no reading" cannot prove cold. Then, per pass and per depth, one stderr line as it goes:

    pass 1/4 geom d0: 24 -> 31 C, 544 -> 1531 MHz, pp null tg 28.51 t/s
    pass 4/4 geom d0: 39 -> 47 C, 1531 -> 1531 MHz, pp null tg 15.99 t/s  << NOT COLD, not publishable

Every ledger line records `temp_start temp_end clocks_sm_start clocks_sm_end` and
`pass_cold=true|false` (`temp_start <= --max-temp`). After the last pass, if any `pass_cold` is
`false`, `run.sh` prints a `WARNING: this A/B is NOT publishable` line and exits **2**: the numbers
stay in the ledger, labelled, for the thermal-artifact post-mortem — they are not deleted and not
quoted.

Omit `--engine-args` and the arm named by `--arm-name` comes from
`combos/<combo>/engine-args.txt` instead; passing it wins for a one-off but prints a WARNING that
the file was overridden. That file is the single source of truth for engine flags (format: §7).

The Qwen4 args are the §4 table; the two that decide whether it runs at all are
`-ot per_layer_token_embd=CPU` (11.5-12.1 GB gathered, not matvec'd) and `--n-cpu-moe N` (expert
slices left on host). `--model` is **shard 1 only**: `kraker_shards` finds and hashes the rest.

## 2. Stage 2b — the A/B, same session (PROTOCOL §3)

Only the ratio counts. A is `--engine-args`; B is `KRAKER_PARTNER_ARGS` (+ `KRAKER_PARTNER_BIN` for
another build); the run executes A,B,B,A:

    KRAKER_PARTNER_BIN=$HOME/pkgs/src/llama.cpp/build/bin \
    KRAKER_PARTNER_ARGS="-ngl 999 -fa on -ot per_layer_token_embd=CPU --n-cpu-moe 32" \
    bench/run.sh --combo p40-qwen4-35b-a3b --engine llama.cpp-p40 \
      --bin "$BIN" --model "$M" --arm-name stock-p40 \
      --engine-args "-ngl 999 -fa on -ot per_layer_token_embd=CPU --n-cpu-moe 32" \
      --depths "0,4096,16384" --reps 5 --interleave stock-upstream

The ratio is recomputable from the log alone (`arm`, `pass`, `order`), which is the point. Under 3
samples per arm the report warns instead of quoting a number.

## 3. Report, then RESULTS.md

    python3 bench/report.py                            # every combo in results/raw
    python3 bench/report.py --write p40-qwen4-35b-a3b  # combos/<combo>/RESULTS.md
    python3 bench/report.py --self-test                # asserts medians, ratio, order, hot warning,
                                                       # the 4x3 matrix, a missing cell, a drift pair

The written file carries the protocol id, the newest raw fingerprint (the whole JSON record) and the
provenance line; regenerate it, never edit it by hand. Raw is the source: unknown fields pass
through, NaN tps is excluded with a warning, only `depth 0` gets a roofline verdict.

A sweep ledger whose arms are named `d<depth>-kv<type>` gets two extra tables; a baseline ledger
prints exactly what it printed before, because the matrix needs >= 4 matching arms:

    depth x KV: median tps_tg (n); "-" = arm absent from the ledger, not zero
    depth  f16        q8_0       q4_0
    0      28.01 (3)  26.72 (3)  25.90 (3)
    4096   29.38 (3)  26.83 (3)  28.00 (3)

Rows are depths, columns KV types, so the whole sweep reads as one table (PROTOCOL §7: still a
sorting device, not a claim). The second grid is the same cells as % of roofline, divided by the
depth-correct read (`tools/roofline_depth.py`: weights + KV gather + indexer scan); that has to read
the GGUF headers, so it is computed only when a sweep exists, and when the tool or the model file is
missing the report says which instead of quoting a denominator it made up. Arms named `drift-<arm>`
print a drift table against the twin they re-run: `drift/twin < 1` means the later run was slower,
i.e. a thermal ramp, not a depth or KV effect. `--write` puts both tables in RESULTS.md, still from
`results/raw` only.

## 4. Stage 3 — sweep (2-4 GPU-h)

Runtime knobs only, nothing rebuilds. One invocation per config, sequential on the card, each with
its own `--arm-name` so the report groups it:

    for moe in 0 16 32 48; do
      for kv in f16 q8_0; do
        bench/run.sh --combo p40-qwen4-35b-a3b --engine llama.cpp-p40 \
          --bin "$BIN" --model "$M" --arm-name "moe$moe-kv$kv" \
          --engine-args "-ngl 999 -fa on -ot per_layer_token_embd=CPU --n-cpu-moe $moe -ctk $kv -ctv $kv" \
          --depths "0,4096,16384" --reps 3
      done
    done
    python3 bench/report.py

| knob | where | why it is in the sweep |
|---|---|---|
| `-ngl 999` | engine args | residency floor; less than this is the offload path by accident |
| `-fa on` | engine args | flash attention, required for the q8_0 KV lane |
| `-ot per_layer_token_embd=CPU` | engine args | the PLE gather is 11.5-12.1 GB of the file for a few KB/token |
| `--n-cpu-moe N` | engine args | how much expert stack stays on host: the fit/speed trade |
| `-ctk/-ctv` | engine args | KV type; only 10 of 40 layers cache KV, so this is mostly a quality knob |
| depth (`-d`) | `--depths` | KV growth and attention cost, one llama-bench call per value |
| `--reps` | run.sh | repetitions per test: 5 for a claim, 3 for a sweep point |
| `--quant` | run.sh | a **label** recorded in the line; the file itself carries the quant |

Sweep arms are not interleaved with each other; only the winner earns the §2 A/B against stock. A
sweep table of absolute numbers is a sorting device, not a claim (PROTOCOL §7).

## 5. Adding an engine adapter (`bench/run.sh --engine X`)

`--engine` is a string written into the line; the runner is always `llama-bench` from `--bin`.
`argv_for()` in `run.sh` is the only llama-bench-specific function, so an adapter is a `case
"$ENGINE"` there. It must: emit one invocation per (arm, depth), word-split like `--engine-args`,
with no depth flag of its own; produce JSON with `n_depth`, `n_prompt`, `n_gen`, `avg_ts`
(`kraker_bench_rows`), or write the line itself; reuse `lib.sh` (`kraker_json`, `kraker_fingerprint`,
`kraker_model_sha`, `kraker_lib_sha`, `kraker_cold_check`) so the fingerprint cannot drift; keep the
cold refusal, the hot label and A,B,B,A; write only `results/raw/<combo>-<utcstamp>.jsonl`.

The line fields: `ts combo arm pass order engine engine_commit bin_path lib_sha model model_shards
model_sha model_bytes quant argv depth pp tg tps_pp tps_tg temp_start temp_end clocks_sm_start
clocks_sm_end pass_cold hot notes` (`tps_*` may be `null`). `report.py` needs only `combo arm depth
tps_tg hot` plus `pass` (or `arm_order`) and ignores the rest, so a new engine cannot break the
tables. Strata, ExLlamaV3 and vLLM do not print llama-bench JSON; that parser *is* the adapter.
An adapter must also call `kraker_wait_cool` before every pass and set `pass_cold`, or its session
is silently the thermal artifact PROTOCOL §2 describes.

## 6. Flags and env, per script

| script | flags | env |
|---|---|---|
| `bench/run.sh` | `--combo --engine --bin --model --arm-name --engine-args --depths --reps --interleave --quant --max-temp --cool-timeout --dry-run --self-test --help` | `KRAKER_PARTNER_ARGS` (required with `--interleave`), `KRAKER_PARTNER_BIN`, `KRAKER_PP` (0), `KRAKER_TG` (128) |
| `bench/gate.sh` | `--bin --model --corpus --chunks --full --fast --write-kl-base --dry-run --help` | `GATE_COMBO`, `GATE_CORPUS`, `GATE_ARM`, `GATE_ARGS` |
| `bench/golden.sh` | `--bin --model --write --dry-run` | `GATE_COMBO` |
| `bench/report.py` | `--write COMBO --self-test --root DIR` | — |
| `tools/probe.sh` | `--json` | `PROBE_SRC`, `ARCH`, `PROBE_BIN` |
| `tools/gguf_info.py` | `<shard.gguf>...`, `--bw N` / `--bw=N` | — |
| `tools/matrix.py` | (no arg = print), `--write` | — |

`gate.sh --fast` is `-o MUL_MAT,FLASH_ATTN_EXT`: ~1% of the suite, never the gate; `--full` is the
default and exists so a caller can say it out loud. `expected.json` starts with `ppl`, `band`,
`kld_max` null — the gate prints `UNBASELINED` and passes until one clean run is recorded; `ops_min`
(16000) and the corpus sha256 are the guards that a filtered run or a drifted corpus cannot pass.

## 7. What is not automated yet, honestly

- **TTFT**: nothing writes `ttft-*` lines. `llama-bench` gives prefill (`tps_pp`) and decode
  (`tps_tg`), not time to first token; PROTOCOL §4's `ttft-{1k,8k,32k}` has no runner.
- **Concurrency**: `mt-8x512` needs `llama-server` plus a client that issues 8 requests and records
  aggregate t/s. Nothing in `bench/` starts a server.
- **KLD**: only if the pinned build's `llama-perplexity` has `--kl-divergence` /
  `--kl-divergence-base`; `gate.sh` prints `SKIP` without `results/kl-base.bin`, `REFERENCE` for
  `--write-kl-base`. `golden.sh`'s hashed log-probs are the cheaper substitute.
- **Engine flags, one source (not per script)**: `combos/<combo>/engine-args.txt`, one
  `arm-name: <flags>` line per arm; `#` comments and blank lines are ignored and the flags are
  word-split verbatim. `run.sh` takes the arm named by `--arm-name`, `gate.sh` the one named by
  `GATE_ARM` (both default to the first arm), so the gate can only run a configuration the
  benchmark also runs. `--engine-args` / `GATE_ARGS` still win for a one-off and print
  `WARNING: ... overrides combos/<combo>/engine-args.txt`. Env vars are not engine flags and
  cannot go on those lines: prefix the command (`GGML_CUDA_DISABLE_GRAPHS=1 bench/run.sh ...`).
- **Roofline is manual**: `gguf_info.py` prints the ceiling; nobody writes `roofline_tps` into
  `matrix.yaml`, and `report.py` says "stage 1 incomplete" until a human does.
- **Sweep driver**: the §4 loop is yours. No search policy, no early stop, no per-type MMQ or quant
  table sweep, and `--engine` does not switch engines.
- **No engine adapters** for Strata, ExLlamaV3, vLLM, ik_llama.cpp (§5).
- **Publish**: `tools/publish.sh` does not exist; `combos/TEMPLATE/VERIFY.sh` is its contract.
- **Cold-card enforcement** is `pgrep`, one start temperature read and a per-pass cooling gate; it
  cannot see a compile on another card in the same box, and it cannot cool the card for you.

## 8. First 30 minutes on a new card (PROTOCOL §1-2)

1. `nvidia-smi --query-gpu=name,vbios_version,pcie.link.gen.current,pcie.link.width.current --format=csv,noheader`;
   then `--query-gpu=driver_version,clocks.sm,clocks.mem,clocks_throttle_reasons.active,temperature.gpu,power.draw,power.limit`.
2. `nvidia-smi -q` for persistence mode, compute mode, ECC. `lscpu | head` and `uname -a` for CPU,
   kernel, governor.
3. `tools/probe.sh --json` — measured stream bandwidth is the roofline denominator, not the box.
4. `tools/gguf_info.py <shard1> [shard2] --bw=<measured>` — does the quant fit, what is the ceiling.
5. Add the combo to `matrix.yaml` (status `baseline`), then `python3 tools/matrix.py --write`.
6. Idle to <= 30 C. `bench/run.sh --dry-run`, read the argv, then `--depths 0` for real: decode is
   the headline and must come first, before any perplexity run heats the card.
7. Read the line it wrote: `temp_start`, `temp_end`, `clocks_sm_*`, `pass_cold`, `hot`. A pass that
   started hot is not a baseline — the gate says so at the end of the run; cool the card and repeat;
   do not subtract a percentage.
8. `bench/gate.sh --bin ... --model ...` once so the correctness band exists before any number is
   quoted (PROTOCOL §6), then the §2 A/B and `bench/report.py --write <combo>`.
