# Measurement protocol

Every number we publish must be reproducible by a stranger on their own card, from this file alone.
The rules below are not style preferences: each one exists because it already cost the P40 fork a
wrong conclusion (`~/pkgs/src/llama.cpp-p40/p40-docs/FINDINGS.md` §"The traps").

## 1. Fingerprint the machine

Record, with every run:

| field | source |
|---|---|
| GPU name, count, VBIOS, PCIe link width/gen | `nvidia-smi --query-gpu=name,vbios_version,pcie.link.gen.current,pcie.link.width.current` |
| driver, CUDA runtime, engine commit | `nvidia-smi`, `llama.cpp`/engine version banner |
| clocks: SM, memory, throttle reasons | `nvidia-smi --query-gpu=clocks.sm,clocks.mem,clocks_throttle_reasons.active` |
| temperature, power draw, power cap | `nvidia-smi --query-gpu=temperature.gpu,power.draw,power.limit` |
| persistence mode, compute mode, ECC | `nvidia-smi -q` |
| host: CPU model, RAM, kernel, governor | `lscpu`, `uname -a` |
| model file sha256, quant type, file size | `sha256sum` |
| engine flags, exact command line | the harness records `argv` |

## 2. Cold cards, and only cold cards, for the headline number

A P40 loses ~10% of its SM clock after a few minutes of load; the same build measured 30.75 +/- 0.19
t/s cold and 24.9 +/- 2.6 straight after a perplexity run. So:

- Run the decode metric **first**, on an idle card (temperature <= 30 C, no process from the same
  family running: the harness refuses to start if it finds one).
- Never run a benchmark while a compile, a download or another inference process is running.
- Report temperature and SM clock before and after. A run that ends above 60 C is marked `hot` and
  is not used for claims.

### Cool between passes, not just before the session

Model load alone heats this box by ~4 C per pass, so a start-only gate measures the drift, not the
engine. Four interleaved ABBA passes of `-d 0 -n 128 -r 3` on 2026-12-12, one session, nothing else
running:

| pass | arm | tg128 t/s | temp | SM clock | state before the pass |
|---|---|---|---|---|---|
| 1 | geom | 28.51 | 23 C | 544 MHz | idle |
| 2 | baseline | 28.41 | 32 C | 1531 MHz | one pass of load |
| 3 | baseline | 25.83 | 35 C | 544 MHz | two passes |
| 4 | geom | **15.99** | 39 C | 1531 MHz | three passes, derated |

The session was reported as a 19% regression for `geom`. It is a thermal artifact: pass 4 started at
39 C and lost throughput well before the 60 C `hot` line, and no two passes shared a starting state,
so even a perfect ABBA order is biased against the last arm.

Rules that follow:

- **Cool between passes to <= 26 C.** `bench/run.sh` gates every pass on `--max-temp` (default 26 C,
  polled every 15 s); a gate that cannot reach it within `--cool-timeout` (default 600 s) abandons
  the run (exit 1, nothing measured). It never proceeds hot and calls it a baseline.
- **A pass that starts hot is labelled.** Each ledger line carries `pass_cold=true|false`
  (`temp_start <= --max-temp`), and the operator sees one stderr line per pass.
- **A session with any `pass_cold=false` is not publishable** (exit 2, a loud warning, the numbers
  stay in the ledger labelled). Report it as a thermal artifact, never as a percentage.
- Model load is part of the heat budget: a pass that takes 4 C to reload the model cannot be run
  back-to-back with the next arm.

## 3. Interleave A/B inside one session

Card state drifts. The only trustworthy comparison is A, B, B, A in one session, alternating.

- The result is the **ratio**, never the absolute number from two sessions.
- Any claim below 5% requires >= 3 interleaved repetitions and a reported spread.
- Absolute t/s is published as a range of same-session runs, with the fingerprint attached.

Whether a ratio is worth calling a result is fixed by `docs/CALIBRATION.md`: the rig's resolution is
measured on the card, and the verdict vocabulary (WIN / TIE / LOSS / UNMEASURABLE) is defined there
and not restated here. A pass that starts hot (`pass_cold=false`) is not a bad result but no result:
the session is **UNMEASURABLE**, written down as such, and never ranked.

## 4. Workload set (fixed, per combo)

| id | what | why |
|---|---|---|
| `tg128-d0` | `-p 0 -n 128`, 5 reps, median | decode at empty context: the bandwidth ceiling |
| `tg128-d{4k,16k,32k,...}` | `-d N`, same | KV-cache growth and attention cost |
| `pp512-cold` | `-p 512 -n 0` | prefill, fresh process, cold card |
| `ttft-{ctx}` | time to first token at ctx in {1k, 8k, 32k} | what users feel |
| `mt-8x512` | 8 parallel requests | batching/concurrency, only where the engine supports it |

Two sampling modes, both reported:

- `greedy`: `temp 0`, fixed seed. Used for correctness checks and token-hash comparison.
- `card`: the model card's own sampling (e.g. `temp 1.0 top-k 20 top-p 0.95 min-p 0`). Used for the
  headline speed number, because that is how people run it, and sampling cost is part of the engine.

## 5. The roofline is part of the result

For every combo, publish:

    bytes_per_token = active weight bytes + KV bytes read per token + activation traffic
    ceiling_t/s     = measured_stream_bw / bytes_per_token
    efficiency      = actual_t/s / ceiling_t/s

`measured_stream_bw` is measured **on that card in that session** by a fixed kernel (the fork's
`p40-matvec` harness, or a plain 1 GiB copy/matvec probe), never taken from the spec sheet: a P40
sells 346 GB/s and streams 253.

For a dense model `bytes_per_token` ~= weight file size. For MoE it is the active experts only, which
is why a 35B-A3B model can beat a 14B dense one on the same card.

The efficiency number decides whether kernel work is justified at all (see `docs/PROGRAM.md`).

## 6. Correctness gates, every build, before any speed claim

| gate | pass condition |
|---|---|
| full op suite (`test-backend-ops test`) | 0 failures, all backends; the flash-attn-only shortcut does not count |
| perplexity, pinned corpus + pinned chunks | inside the band measured for the *same* engine at the same quant (publish corpus sha256) |
| KLD vs an all-fp32 run, same prompts | <= baseline KLD x 1.05 |
| top-1 token agreement vs baseline | >= 98% |
| deterministic token hash, greedy, fixed prompt | identical across 3 runs, and equal to the pre-change hash if the change claims bit-identity |

A change that is faster and passes the op suite but moves KLD out of band is a regression, not a
win. The P40 fork found its fp16 verify matvec this way: faster *and* closer to fp32.

## 7. What we do not publish

- Numbers from a different session presented as a comparison.
- Single-run differences under 5%.
- Vendor-quoted bandwidth or TFLOPS as if measured.
- "Speedup vs stock" without the stock build's own fingerprint from the same session.
- A build without its gate log.

## 8. Raw logs

Every published combo ships `results/raw/*.jsonl`. One line per run, fields from §1 plus the metric.
`bench/report.py` regenerates the tables in `RESULTS.md` from those files only, so a reader can
verify that the prose matches the data.
