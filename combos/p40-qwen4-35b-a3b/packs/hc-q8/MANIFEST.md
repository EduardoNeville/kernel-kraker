# Pack `hc-q8` — the 80 `hc_ffn_*` tensors moved from bf16 to q8_0

Built 2026-12-12 on CPU only (no card). Implements option A of
`docs/proposals/02-shared-expert-bf16.md` §2.2, with the 27-pattern pin list exactly as validated
there. Base pack `~/models/qwen4-35b-a3b/` is untouched; this is a new single-file pack next to it.

| | |
|---|---|
| source | `~/models/qwen4-35b-a3b/Qwen4-35B-A3B-Q2_K-0000{1,2,3}-of-00003.gguf` (3 shards, 27 864 103 920 B) |
| output | `~/models/qwen4-35b-a3b-hc-q8/Qwen4-35B-A3B-Q2_K-hc-q8.gguf` (27 706 158 400 B) |
| tool | `~/pkgs/src/llama.cpp-p40/build/bin/llama-quantize`, 0.9.0-dev build 12662 `bbad6fcfb`, 16 threads |
| **sha256** | `94eb9c65d779ee94341c4877797928e785983cecc43b14bb2623dbd8dcd61f01` |
| arch / geometry | `qwen4exp`, 40 layers, 2048 embd, 256 experts top-8, 882 tensors, ctx 1 048 576 — identical to source |

Note the output path differs from the proposal's `~/models/qwen4-35b-a3b/...-hcffn-q8_0.gguf`: the
pack lives in its own directory, the original directory is read-only for this task.

## 1. Dry run — the gate

`llama-quantize --dry-run` with the same argument list and the same 16 threads, 262.81 ms. Full
output in `dry-run.txt` (1426 lines: version banner, metadata dump, per-tensor plan). This build
prints no `changes:` summary line, so the count is taken from the per-tensor plan and cross-checked
against the source header tensor-by-tensor (name → type, 882 of 882 matched):

```
80 bf16 -> q8_0        # and nothing else
```

- 80 change lines, all of them `bf16 -> q8_0`; no other `->` transition appears in the file.
- per-tensor diff source-header vs. quantizer plan: 80 tensors differ, all of them
  `blk.{0..39}.hc_ffn_down_inject.weight` or `blk.{0..39}.hc_ffn_up.weight` (40 layers × 2),
  each bf16 → q8_0. Nothing outside that family moved.
- bf16 tensor count 133 → 53 (133 − 80).
- `model size = 26563.33 MiB (4.01 BPW)`, `quant size = 26412.16 MiB (3.99 BPW)`.
- `--allow-requantize` is **not** used, by design: every changed tensor is float-source, so this
  pass is a byte copy plus 80 conversions, which is what the absent requantise path proves.

## 2. The command, verbatim

```
cd ~/pkgs/src/llama.cpp-p40

./build/bin/llama-quantize \
  --tensor-type '^per_layer_token_embd\.weight=iq4_nl' \
  --tensor-type '^token_embd\.weight=q8_0' \
  --tensor-type '^output\.weight=q8_0' \
  --tensor-type 'hc_ffn_down_inject\.weight=q8_0' \
  --tensor-type 'hc_ffn_up\.weight=q8_0' \
  --tensor-type 'attn_q\.weight=q8_0' \
  --tensor-type 'attn_k\.weight=q8_0' \
  --tensor-type 'attn_v\.weight=q8_0' \
  --tensor-type 'attn_qkv_gate\.weight=q8_0' \
  --tensor-type 'attn_output\.weight=q8_0' \
  --tensor-type 'ssm_out\.weight=q8_0' \
  --tensor-type 'ffn_down_shexp\.weight=q8_0' \
  --tensor-type 'ffn_gate_shexp\.weight=q8_0' \
  --tensor-type 'ffn_up_shexp\.weight=q8_0' \
  --tensor-type 'hc_attn_up\.weight=q8_0' \
  --tensor-type 'hc_attn_down_inject\.weight=q8_0' \
  --tensor-type 'ple_key\.weight=q8_0' \
  --tensor-type 'ple_value\.weight=q8_0' \
  --tensor-type 'ffn_down_exps\.weight=q4_K' \
  --tensor-type 'ffn_gate_exps\.weight=q2_K' \
  --tensor-type 'ffn_up_exps\.weight=q2_K' \
  --tensor-type 'indexer\.k_proj\.weight=bf16' \
  --tensor-type 'indexer\.q_proj\.weight=bf16' \
  --tensor-type 'ssm_beta_alpha\.weight=bf16' \
  --tensor-type 'output_hc_down\.weight=bf16' \
  --tensor-type 'output_hc_up\.weight=bf16' \
  --tensor-type 'ple_conv1d\.weight=bf16' \
  ~/models/qwen4-35b-a3b/Qwen4-35B-A3B-Q2_K-00001-of-00003.gguf \
  ~/models/qwen4-35b-a3b-hc-q8/Qwen4-35B-A3B-Q2_K-hc-q8.gguf Q2_K 16
```

The dry run is the same block with `--dry-run` before the positional arguments and `/tmp/dry.gguf`
as the output.

## 3. Timing — what the next combo pays

| | |
|---|---|
| start | `2026-12-12T22:14:02+01:00` |
| end | `2026-12-12T22:15:26+01:00` |
| wall | **84 s** (`llama_quantize: total time = 83268.94 ms`) |
| host | 32-core x86, load average ~14 from unrelated work, 16 threads, `/home` on NVMe (262 GB free) |
| throughput | 26.6 GB read + 26.4 GB written in 84 s ≈ 630 MB/s aggregate |

Far below the 15–25 min budgeted: the pass is I/O-bound and nothing was memory-starved. Budget ~2 min
per re-quantised pack of this size on a warm page cache, plus ~3 min if you also want the sha256.

## 4. Before / after type tables (`tools/gguf_info.py`, `--bw=253`)

Before — source, all three shards:

```json
{
 "path": [
  "/home/eduardoneville/models/qwen4-35b-a3b/Qwen4-35B-A3B-Q2_K-00001-of-00003.gguf",
  "/home/eduardoneville/models/qwen4-35b-a3b/Qwen4-35B-A3B-Q2_K-00002-of-00003.gguf",
  "/home/eduardoneville/models/qwen4-35b-a3b/Qwen4-35B-A3B-Q2_K-00003-of-00003.gguf"
 ],
 "arch": "qwen4exp",
 "name": "Qwen4-35B-A3B",
 "n_tensors": 882,
 "layers": 40,
 "embd": 2048,
 "experts": 256,
 "top_k": 8,
 "context": 1048576,
 "total_gb": 27.854,
 "ple_sparse_gb": 12.083,
 "expert_stack_gb": 13.086,
 "dense_gb": 2.684,
 "active_gb_per_token": 3.0933,
 "types_gb": {
  "iq4_nl": 11.52,
  "q2_K": 7.046,
  "q4_K": 6.04,
  "q8_0": 2.776,
  "bf16": 0.381,
  "f32": 0.091
 },
 "bw_gbs": 253.0,
 "roofline_tps": 81.8,
 "note": "active_gb = dense weights + expert stacks x top_k/n_expert; excludes the PLE table and token_embd (gathers)"
}
```

After — output, same tool (`tensor-types.txt` is this file, verbatim):

```json
{
 "path": [
  "/home/eduardoneville/models/qwen4-35b-a3b-hc-q8/Qwen4-35B-A3B-Q2_K-hc-q8.gguf"
 ],
 "arch": "qwen4exp",
 "name": "Qwen4-35B-A3B",
 "n_tensors": 882,
 "layers": 40,
 "embd": 2048,
 "experts": 256,
 "top_k": 8,
 "context": 1048576,
 "total_gb": 27.695,
 "ple_sparse_gb": 12.083,
 "expert_stack_gb": 13.086,
 "dense_gb": 2.526,
 "active_gb_per_token": 2.9348,
 "types_gb": {
  "iq4_nl": 11.52,
  "q2_K": 7.046,
  "q4_K": 6.04,
  "q8_0": 2.955,
  "f32": 0.091,
  "bf16": 0.043
 },
 "bw_gbs": 253.0,
 "roofline_tps": 86.2,
 "note": "active_gb = dense weights + expert stacks x top_k/n_expert; excludes the PLE table and token_embd (gathers)"
}
```

Verification, by the header of the output file:

| check | expected | measured |
|---|---|---|
| arch | `qwen4exp` | `qwen4exp` |
| layers / experts / top-k | 40 / 256 / 8 | 40 / 256 / 8 |
| tensors, names, dims | 882, unchanged | 882, same name set, every dims identical |
| bf16 in the `hc_ffn_*` group | 0 | **0** — the 80 tensors are q8_0, no `hc_ffn` tensor is bf16 |
| `bf16` total | 0.381 → 0.043 GB (−0.338) | 0.381 → 0.043 GB |
| `q8_0` total | 2.776 → +0.180 | 2.776 → 2.955 (+0.179) |
| `iq4_nl` / `q2_K` / `q4_K` / `f32` | unchanged | 11.52 / 7.046 / 6.04 / 0.091, unchanged |
| metadata | identical except split keys | only `split.count`, `split.no`, `split.tensors.count` dropped (3 shards → 1 file) |

The 0.043 GB of bf16 that remains is exactly the families the pin list keeps at bf16 by design:
30 × `ssm_beta_alpha`, 10 × `indexer.k_proj`, 10 × `indexer.q_proj`, `output_hc_down`,
`output_hc_up`, `ple_conv1d` (53 tensors).

## 5. Size delta

| | bytes | GB | GiB |
|---|---|---|---|
| source (3 shards) | 27 864 103 920 | 27.864 | 25.951 |
| output | 27 706 158 400 | 27.706 | 25.804 |
| **delta** | **−157 945 520** | **−0.158** | **−0.147** |

`llama-quantize`'s own figures: `26563.33 MiB -> 26412.16 MiB` (−151.17 MiB), 4.01 → 3.99 BPW.

Per token (roofline inputs, `active_gb_per_token`): **3.0933 → 2.9348 GB, −158.5 MB/token**, i.e.
−5.1% of the 3.093 GB/token the card streams. At 253 GB/s measured bandwidth the ceiling moves
81.8 → 86.2 t/s. That is arithmetic, not a measured speed.

## 6. What this pack has NOT been checked for

- **Not speed-tested.** No `llama-bench`, no `llama-cli`, no `llama-perplexity`, no nsys run, no GPU
  work of any kind. This pack exists and its header was read on CPU. The expected effect is +2–4% tg
  at best (`02-shared-expert-bf16.md` §5) and the proposal's own trap applies: `hc_ffn_up` rows get
  *smaller* (512 → 272 B) while the kernel still does one row per block, so the per-block overhead
  per byte gets worse and part of the 158 MB may buy nothing. Anything under ~3% is below this
  card's session-to-session resolution (the ledger shows 30.136 and 26.504 t/s on identical arms).
- **Quality is ungated.** No KLD, no ppl, no task eval. The change is 16 → 8.5 bpw on two per-layer
  hyper-connection projections read 40× per token, and nothing in `research/11-quants.md` measures
  the `hc_*` family at all. The proposal's quality risk (§2.3) is therefore live and unmitigated
  until the KLD gate runs: `bench/gate.sh --write-kl-base` on the *current* pack first, then gate
  this pack against that base — that is the next step and it needs the card.
- **No A/B against the parent pack.** `hc-q8` is a candidate, not a replacement. The original
  `~/models/qwen4-35b-a3b/` shards are untouched and remain the shipping pack and the KLD base.

## 7. Reproduce / revert

Reproduce: the command in §2, then `sha256sum` the output and compare to §1's hash (the pass is
single-threaded per row but row-parallel with 16 threads; the bytes are deterministic).

Revert: `rm -rf ~/models/qwen4-35b-a3b-hc-q8/`. The source pack is never modified by this pass.

## Quality gate, run after the manifest was written (2026-12-12)

The pack was compared against the reference logits produced by the **original** Q2_K pack
(`results/kl-base.bin`, 30 chunks, pinned corpus) on the same card and build:

    llama-perplexity -m <hc-q8 pack> -f ppl-orig.txt -c 4096 -ngl 999 -fa on \
      -ot per_layer_token_embd=CPU --kl-divergence --kl-divergence-base results/kl-base.bin

| metric | this pack vs original | reference self-noise, same build | protocol bar |
|---|---|---|---|
| Mean KLD | **0.028168 +/- 0.001222** | 0.007202 (30 chunks) | <= 0.0272 (`kld_max`) |
| RMS delta-p | 4.956 +/- 0.210 % | - | - |
| same top token | **94.284 +/- 0.296 %** | ~100 % (self) | >= 98 % |

**Verdict: not shippable on this evidence.** Both gates fail, by a hair on KLD (0.0282 vs 0.0272, and
the card's own reproducibility floor is 0.0072, so 0.028 is roughly 4x noise rather than a decisive
signal) and clearly on top-1 agreement (94.3% against a 98% bar). The speed side of the trade is
+5.4% of *roofline* at best, which this card cannot measure at all.

So the pack stays a candidate for the rented-hardware lane, where the speed gain is measurable and a
second-quality reference can be built; it is **not** part of the published combo. Keeping it would
mean shipping a measurable behavioural change in exchange for a speed gain we cannot demonstrate -
which is the exact trade `docs/PROTOCOL.md` section 6 exists to refuse.

> Note (same session): the geometry hypothesis H1 was refuted with the fixed instrument
> (`docs/H1-VERDICT.md`). The pack remains a candidate, but it is now the *only* candidate lever for
> this combo, and its quality gate failed. Do not ship it on a speed argument alone.
