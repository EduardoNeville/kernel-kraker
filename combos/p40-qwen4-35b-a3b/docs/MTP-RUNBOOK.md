# MTP runbook — Qwen4-35B-A3B sidecar on one P40

Date 2026-12-13, build `810c9b821`. Nothing here has been run: the depth sweep owns the card. This is
the procedure and the arithmetic, not a result. **Read §3 first:** this fork already lost this bet once —
MTP loaded, `0 / 1191` accepted, −34% (`p40-docs/BONSAI25.md:68`) — so gate 0 decides whether anything
becomes a measurement.

## 1. Sidecar — downloaded, hashed

Both sha256 equal the HF LFS oid in `ggml-org/Qwen4-35B-A3B-GGUF`; they are in `~/models/qwen4-35b-a3b-mtp/`.

| file | bytes | sha256 | resident |
|---|---:|---|---:|
| `mtp-Qwen4-35B-A3B-Q8_0.gguf` | 2,006,806,176 | `26cf4dec3de9cbca3ed3f5a72278b091f86ab90320d4eaffc2b1557b744f7eb2` | 2.01 GB |
| `mtp-Qwen4-35B-A3B-Q4_0.gguf` | 1,087,188,640 | `a0ffbc982c16e9a51d47a1cd71259ee1aef68bcf37f1435b1d6df23949e2ae57` | 1.09 GB |

32 tensors, `block_count = 41`, `nextn_predict_layers = 1`: one MoE block `blk.40` (all 256 experts), its
four `blk.40.nextn.*` head tensors, and copies of `token_embd` + `output` (1.08 GB of the 2.01 GB — the head
samples its own draft). **The pack is trunk-only** — 882 tensors, `blk.0`–`blk.39`, no `nextn` (header dump
2026-12-13) — so the in-file path (`--spec-type draft-mtp` with no draft file) **cannot** work here and
`-md` is mandatory. Still viable because the *target* emits `h_nextn` from its own hyper-connection
residual (`src/models/qwen4exp.cpp:552-555`), never from MTP tensors.

## 2. The exact command line

| flag | file:line | here |
|---|---|---|
| `--spec-draft-model` / `-md` / `--model-draft` | `common/arg.cpp:4294` | `~/models/qwen4-35b-a3b-mtp/mtp-Qwen4-35B-A3B-Q8_0.gguf` |
| `--spec-type` | `common/arg.cpp:4302` | `draft-mtp` |
| `--spec-draft-n-max` | `common/arg.cpp:4168` | default `3` (`common/common.h:331`) → verify is 4 rows |
| `--spec-draft-p-min` | `common/arg.cpp:4235` | default `0.0` (`common.h:335`): never stop early |
| `--spec-draft-p-split` | `common/arg.cpp:4228` | default `0.1` (`common.h:334`), unused at temp 0 |
| `--spec-draft-type-k`/`-v`, `--spec-draft-sampling` | `arg.cpp:4118`, `:4131`, `:4251` | leave `f16` / `greedy` (`common.h:351-352`, `:340`) |

Not to assume: `-ot per_layer_token_embd=CPU` does **not** reach the draft, which inherits only
`--spec-draft-override-tensor` (`common/speculative.cpp:3034-3036`) and has no PLE anyway;
`--spec-draft-ngl` (`arg.cpp:4275`) defaults to `auto` = all 41 blocks up; the `mtp-` prefix matters only
to the downloader (`common/download.cpp:667`) and the models-dir scan (`common/preset.cpp:372-383`), so a
local file must go on `-md`; `--spec-type` is inferable from
`blk.{block_count-1}.nextn.eh_proj.weight` (`arg.cpp:571-577`, `speculative.cpp:2862-2866`) — pass it anyway.

```bash
B=~/pkgs/src/llama.cpp-p40/build/bin
M=~/models/qwen4-35b-a3b-hc-q8/Qwen4-35B-A3B-Q2_K-hc-q8.gguf
MD=~/models/qwen4-35b-a3b-mtp/mtp-Qwen4-35B-A3B-Q8_0.gguf
"$B/llama-server" -m "$M" -md "$MD" --spec-type draft-mtp -ngl 999 -fa on \
  -ot per_layer_token_embd=CPU -c 4096 -np 1 --host 127.0.0.1 --port 8080 -v 2>&1 | tee /tmp/mtp.log
```

## 3. Gate 0 — prove the path is taken, before measuring anything

| log string | where | meaning |
|---|---|---|
| `loading draft model '<path>'` | `common/speculative.cpp:3126` | sidecar path taken. Missing → you forgot `-md` |
| `creating MTP draft context against the target model` | `common/speculative.cpp:3146` | in-file path, dead end on a trunk-only pack — stop |
| `auto-detected speculative type 'draft-mtp'` | `common/speculative.cpp:2876` | header matched the loader's test (§2) |
| `adding speculative implementation 'draft-mtp'`, `n_max=3` | `common/speculative.cpp:1755-1759` (`-v`) | drafter live with 3 drafts |
| `draft acceptance = <r> (<A> accepted / <G> generated), mean len = <L>` | `tools/server/server-context.cpp:843` | **the gate metric**, per request, INFO |
| `statistics ... #gen tokens = <G>, #acc tokens = <A>, #mean acc len = <L>` | `common/speculative.cpp:3573` (`-v`) | same, cumulative |

```bash
curl -s localhost:8080/v1/chat/completions -H 'content-type: application/json' -d '{
 "messages":[{"role":"user","content":"Explain how a GPU memory hierarchy works, 300 words of prose."}],
 "max_tokens":256,"temperature":0,"ignore_eos":true,"cache_prompt":false}' >/dev/null
grep -E "draft acceptance|eval time" /tmp/mtp.log | tail -3
```

**Gate 0 = `A > 0` with `G >= 256`** (three drafts per cycle, so 256 generated ≈ 750 drafted). `A = 0`
there means the head drafts nothing this target accepts: **abandon the lever, take no speed number**,
record `accepted=0, generated=<G>, mean_len=1.00` as the second data point for the fork's silent-MTP
failure — plausible here, because `cparams.ctx_other = ctx_tgt` is set on every MTP init
(`speculative.cpp:3121`), so `is_mem_shared` reads true even for a separate sidecar (`:1793`).

## 4. VRAM, by arithmetic

`packs/hc-q8/tensor-types.txt`: 27.70 GB pack, PLE 12.08 GB on host → **15.61 GB** resident. KV 20.0
KiB/token at f16 (`tools/roofline_depth.py`: 10 of 40 layers, 2×512 dims); the draft context adds its own
f16 cache at the target's `n_ctx`, 2 KiB/token; both need buffers. Against 22.9 GB free (`BONSAI25.md:3`):

| at | main KV | sidecar | draft KV | total | verdict |
|---|---:|---:|---:|---:|---|
| 4k, Q8_0 | 0.08 | 2.01 | 0.01 | **17.71** | fits, 5.2 GB margin |
| 32k, Q8_0 | 0.84 (0.67 + 0.17 indexer) | 2.01 | 0.07 | **18.53** | fits, 4.4 GB margin |
| 32k, Q4_0 | 0.84 | 1.09 | 0.07 | **17.61** | reserve arm for OOM only |

Confirm from the log, not the table: `compute buffer size = ... MiB` for both contexts
(`src/llama-context.cpp:918`), then `nvidia-smi`.

## 5. The A/B — not through `bench/run.sh`

`bench/run.sh` drives `llama-bench` (`bench/run.sh:103`), and `llama-bench` here has **no speculative
flags** — it parses its own argv with no `common_params_parse` and registers no `--spec-*`/`-md` option
(`tools/llama-bench/llama-bench.cpp`), the wall the Bonsai run hit (`BONSAI25.md:62`). An `mtp:` line in
`engine-args.txt` would be rejected by the binary *and* put an unbenchmarkable arm in front of
`bench/gate.sh` — do not add one.
(`spec_pad`, `tools/server/server-context.cpp:1540`, is server-only and only at `-np 1`; that is what
forces the fixed 4-row verify, so keep `-np 1`.) Server instrument, 3 passes per arm, one server per pass,
each cold, order A,B,B,A,A,B:

```bash
cd ~/research/aird/kernel-kraker && . bench/lib.sh          # kraker_wait_cool, line 59
for arm in base mtp mtp base base mtp; do
  kraker_wait_cool 26 900 || exit 1                          # no cold card, no pass
  ~/pkgs/src/llama.cpp-p40/build/bin/llama-server -m "$M" -ngl 999 -fa on -ot per_layer_token_embd=CPU \
    -c 4096 -np 1 --port 8080 $([ $arm = mtp ] && echo "-md $MD --spec-type draft-mtp") \
    >/tmp/$arm-$(date +%s).log 2>&1 &                       # then: §3 request, grep, kill, next pass
done
```

Metric: tokens/second from `eval time = ... (<x> ms per token, <Y> tokens per second)`
(`tools/server/server-context.cpp:809`); ratio = median(mtp)/median(base). **Threshold: ratio >= 1.15**,
the end-to-end resolution this rig can defend (`CALIBRATION.md` table: 13.7% cross-session), and
`docs/STRATEGY.md` §5 closes the combo under it. Under 1.15 with `L >= 1.5` is still news — the lever
works, this card does not pay — so record it and do not round it up.

## 6. Ledger and abort conditions

One line per pass into `results/raw/p40-qwen4-35b-a3b-<stamp>.jsonl`: `kraker_record "$(kraker_rawfile
p40-qwen4-35b-a3b $TS)" combo=… arm=mtp|base instrument=llama-server n_gen=256 tps=<Y> accepted=<A>
generated=<G> mean_acc_len=<L> depth=0 pass_cold=true temp_c=<C> order=<n> sidecar_sha=<hash>`.
`instrument=llama-server` never enters a ratio with the `llama-bench` rows in that file
(`docs/PROTOCOL.md` §3). Abort, in order: `G == 0` → path not taken, re-read §3; `A == 0 && G >= 256` →
gate 0 fails, lever abandoned, no speed run; OOM at 32k → Q4_0 arm, both arms re-run; `pass_cold=false` →
UNMEASURABLE, re-run, never ranked (`CALIBRATION.md` §3); `ratio < 1.15` → publish the TIE/LOSS with `A`,
`G`, `L` and close the combo.
