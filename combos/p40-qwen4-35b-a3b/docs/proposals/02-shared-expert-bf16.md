# Proposal 02 — the bf16 tensors in the Q2_K pack: re-quantise, or fix the kernel

Status: proposal, no code or pack changed. Written 2026-12-13 against fork `810c9b821`
(`~/pkgs/src/llama.cpp-p40`), pack `~/models/qwen4-35b-a3b/Qwen4-35B-A3B-Q2_K-0000{1,2,3}-of-00003.gguf`.
Everything below is from the GGUF header, the source tree, `llama-quantize --dry-run`, and the
arithmetic in `PROFILE-2026-12-12.md`. Nothing ran on the P40.

---

## 0. Verdict first: all three premises are wrong

| premise | what the files say |
|---|---|
| "the **shared experts** are bf16 (0.47 GB/token)" | **False.** `ffn_{down,gate,up}_shexp` are **q8_0**, 0.134 GB, already the second-highest precision in the pack. The bf16 group is `hc_ffn_down_inject` + `hc_ffn_up`, 0.338 GB — the hyper-connection FFN mix, not the shared expert. |
| "sm_61 has no native bf16, so **every element is converted**" | There is no slow conversion to remove: one `mov.b32` per element (`cuda_bf16.hpp:580-590`), and the *f32* matvec — zero conversion — is **slower per byte** than the bf16 one on this card (107 vs 127 GB/s, §3). |
| "**f16 would halve it**" | No. f16 = bf16 = 16 bits, so 0 bytes saved; and on cc 610 `fast_fp16_available()` returns **false** (`common.cuh:324-328`), so an f16 tensor still runs the float-accumulate path (`mmvf.cu:618-628`). f16 buys exactly nothing here. |

The one real lever is the one nobody named: those 80 `hc_ffn_*` tensors are **2 bytes/element for
something that could be 1.06 bytes/element**, and they are read on every token in every layer.

Expected value of the good option: **−158 MB/token, ~0.6–1.3 ms/token, +2–4% tg**, no rebuild,
validated by a dry-run that touches exactly 80 of 882 tensors (§2).

---

## 1. What is actually bf16, and why

`tools/gguf_info.py`'s reader over the three shards (`general.file_type = 10`, `arch = qwen4exp`):

```
bf16 tensors: 133 of 882, 380.7 MB total
  blk.*.hc_ffn_down_inject.weight   40   8192x260   170.39 MB   <- per token, every layer
  blk.*.hc_ffn_up.weight            40    256x8192  167.77 MB   <- per token, every layer
  blk.*.indexer.q_proj.weight       10   2048x512    20.97 MB   (full-attention layers only)
  blk.*.ssm_beta_alpha.weight       30   2048x64      7.86 MB   (recurrent layers only)
  blk.*.indexer.k_proj.weight       10   2048x128     5.24 MB
  output_hc_down.weight              1   8192x256     4.19 MB
  output_hc_up.weight                1    256x8192    4.19 MB
  blk.*.ple_conv1d.weight            1      4x8192    0.07 MB
```

That is the whole bf16 population. The 0.47 GB/token in the profile is `0.338 (hc_ffn_*) + 0.134
(the q8_0 shared experts)` — the profile added the shared expert's bytes to the bf16 row and
labelled the row after the wrong tensor family. `PROFILE-2026-12-12.md` should be corrected there;
I did not touch it.

**Why they are bf16, precisely:**

- `indexer.k_proj` / `indexer.q_proj` are kept at the *container* type **by rule**:
  `quantize &= name.find("indexer.k_proj.weight") == std::string::npos;`
  (`src/llama-quant.cpp:360-362`, "they are tiny"). Same for `ssm_conv1d`, `_norm.weight`,
  `ffn_gate_inp.weight` (`:312-315`, `:347-350`).
- The `hc_ffn_*` pair is **not** explained by any rule in this tree. There is no `qwen4exp` block in
  `tensor_allows_quantization` (`src/llama-quant.cpp:302-449`), and the name-based categoriser maps
  `hc_ffn_down_inject.weight` → `FFN_DOWN` and `hc_ffn_up.weight` → `FFN_UP`
  (`src/llama-quant.cpp:150-159`), so *this* tree would have written them as q3_K/q2_K, not bf16.
  The pack is `ggml-org/Qwen4-35B-A3B-GGUF` predownloaded by `~/models/qwen4-35b-a3b/get.sh`, so
  the bf16 is the upstream producer's choice, made with a build we do not have.

  Consequence: the bf16 pair is an **artefact of someone else's quantize run**, not a property of
  the model or a rule we must preserve. That is what makes the recipe below legitimate.

**Shapes matter more than dtype.** From the graph (`src/models/qwen4exp.cpp:348-380`,
tensor creation at `:257-259`):

| tensor | ne | matvec | row bytes (bf16) | row bytes (q8_0) |
|---|---|---|---|---|
| `hc_ffn_down_inject` | `{8192, 260}` = hc_ffn_down(256) ++ hc_ffn_inject(4) | K=8192 → M=260 | 16 KB | 8.5 KB |
| `hc_ffn_up` | `{256, 8192}` | K=256 → M=8192 | 512 B | 272 B |

`down_inject` is a healthy shape (few rows, 16 KB each). `hc_ffn_up` is pathological: 8192 rows of
512 bytes, one block per row, so each block does one 4-byte-per-thread load and then a
`__syncthreads` + warp reduce (`mmvf.cu:305-335`). Bytes per block are tiny; the kernel is
per-row-overhead bound, not bandwidth bound. **Any fix must be scored separately for the two.**

---

## 2. Option A — re-quantise those 80 tensors to q8_0 (one pass, no rebuild)

### 2.1 What the tool can and cannot do

`--tensor-type NAME=TYPE` exists (parsing at `tools/quantize/quantize.cpp:431` and `:317-347`, help
text at `:146-150`, README section "Advanced options"): `NAME` is lowercased and used with `std::regex_search` against the
full tensor name, first matching pattern wins (`src/llama-quant.cpp:817-828`), and `TYPE` goes through
`ggml_type_from_name` (`tools/quantize/quantize.cpp:305-315`) so `q8_0`, `bf16`, `iq4_nl` all work.
`--tensor-type-file` takes the same `name=type` words, one per line.

**There is no "keep the input's types" mode.** The base recipe always comes from the positional ftype
(`Q2_K`), and `--tensor-type` only overrides what it names. A naive

```
llama-quantize --allow-requantize --tensor-type "hc_ffn=q8_0" <pack> out.gguf Q2_K   # WRONG
```

re-quantises everything else downwards. Measured with `--dry-run` (362 ms, CPU only):

```
  213 q8_0 -> q2_K       (attn_q, attn_k, ssm_out, shexp, token_embd, output...)
   50 q8_0 -> q3_K
   40 q8_0 -> q4_K
   32 bf16 -> q2_K       (ssm_beta_alpha x30, output_hc_down/up; indexer k/q_proj are kept bf16 by rule)
    1 q8_0 -> q6_K       (output.weight)
    1 iq4_nl -> q4_0     (per_layer_token_embd)
    1 bf16 -> f16        (ple_conv1d, ne0=4 fallback)
   80 bf16 -> q8_0       (the ones we wanted)
quant size 26563 -> 23632 MiB   # -2.9 GB, i.e. the whole model was re-quantised
```

That is a full re-quantise with 338 tensors degraded, including every attention and SSM projection
from q8_0 to q2_K. Do not ship that.

`--output-tensor-type` is unrelated (it only names the output tensor, `src/llama-quant.cpp:809-811`),
and `--pure` makes it worse.

### 2.2 The corrected recipe — validated dry-run

Pin *every* family to the type it already has, then change the two we want. The `^` anchors are
required because `token_embd.weight` also matches inside `per_layer_token_embd.weight`, and the first
match wins.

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
  ~/models/qwen4-35b-a3b/Qwen4-35B-A3B-Q2_K-hcffn-q8_0.gguf Q2_K
```

Add `--dry-run` and it is free (434 ms, verified today):

```
model size  = 26563.33 MiB (4.01 BPW)
quant size  = 26412.16 MiB (3.99 BPW)
changes:      80 bf16 -> q8_0        # and nothing else
```

Exactly 80 tensors change type, all of them float-source, so **`--allow-requantize` is not needed and
must not be used** — its absence is the proof that this pass is a byte-copy plus 80 small
conversions. The copy path is `bool quantize = cur_type != new_type;` (`src/llama-quant.cpp:1298`)
followed by a slab copy (`:1318-1332`); the requantise guard is `:1374-1377`.

`--dry-run` is the gate for this path: if the change list is not exactly `80 bf16 -> q8_0`, do not run
the real pass. Re-check it on the same binary before any release build, because a ftype-recipe change
upstream moves the pins.

### 2.3 Size cost and quality risk

- Disk: near net-zero. 26563 → 26412 MiB, **−151 MiB** (−158.5 MB). Needs 26 GB free during the
  pass; `/home` has 259 GB.
- Per token: 338.2 → 179.6 MB, **−158.5 MB/token**, i.e. −5.1% of the 3.093 GB roofline.
- Soundness: no C code change. Both tensors are plain `MUL_MAT` operands
  (`src/models/qwen4exp.cpp:371-380`), ne0 = 8192 and 256, both multiples of 32, so q8_0 is legal.
  They are never fused — the mmvf fusion path only accepts f32/f16/bf16 sources
  (`ggml-cuda.cu:2359-2365`), so switching type cannot silently disable a fusion.
- **Quality risk: real but unmeasured.** `research/11-quants.md:23` (finding 8) records the house
  policy that "builders keep attention, shared experts, hyper-connections and the output head at
  Q8_0/BF16", and finding 23 (`:47`) says `ffn_down` and the attention/SSM projections are the
  sensitive classes. These are `hc_ffn_*` hyper-connection projections: two matvecs per layer
  feeding the residual mix, read 40 times per token. Nothing published measures that family
  (the ISTA allocation table covers `ffn_*_exps` and `attn_*`, not `hc_*`).
  Going bf16 → q8_0 is 16 → 8.5 bpw, not a 2-bit downgrade, and the tensor is still Q8_0-class, so the
  expected KLD is far under the 0.0134 measured at 6.21 bpw (`research/11-quants.md:41`) — but
  "expected" is not "measured". This must be KLD-gated against the current pack, not argued.

---

## 3. Option B — keep bf16, "fix the kernel"

### 3.1 What the code actually does

The bf16 branch of `mul_mat_vec_f` (`ggml/src/ggml-cuda/mmvf.cu:237-312`) is **already vectorised**,
unconditionally, with no arch gate:

```cpp
    } else if constexpr (std::is_same_v<T, nv_bfloat16>) {
...
#else
        const nv_bfloat162 * x2 = (const nv_bfloat162 *) x;        // mmvf.cu:274
        ...
        for (int col2 = tid; col2 < ncols2; col2 += block_size) {
            const nv_bfloat162 tmpx = x2[col2];
...
#pragma unroll
            for (int j = 0; j < ncols_dst; ++j) {
                const float2 tmpy = y2[j*stride_col_y2 + col2];
                ggml_cuda_mad(sumf[j], tmpx.x, tmpy.x);             // mmvf.cu:292
                ggml_cuda_mad(sumf[j], tmpx.y, tmpy.y);
```

The HIP branch above it (`:239-270`) is the *un*vectorised one, with an explicit
`//TODO: add support for ggml_cuda_mad for hip_bfloat162`. CUDA is not that branch.

There **is** no `ggml_cuda_mad(float&, nv_bfloat16, float)` overload — only
`(float,float,float)`, `(float,float2,float2)`, `(float,half2,half2)` (`common.cuh:780-812`) — so
`tmpx.x` goes through the implicit `operator float()` (`cuda_bf16.hpp:110`) →
`__bfloat162float` → `__internal_device_bfloat162float`, which on anything below sm_90 compiles to
one instruction:

```cpp
NV_IF_ELSE_TARGET(NV_PROVIDES_SM_90,
    asm("{ cvt.f32.bf16 %0, %1;}\n" : "=f"(f) : "h"(h));
,
    asm("{ mov.b32 %0, {0,%1};}\n" : "=f"(f) : "h"(h));     // cuda_bf16.hpp:588 — P40's path
)
```

One register insert per element, 2 per 4-byte load, dual-issued against the FMA stream that is
nowhere near saturated (≈1 FLOP/byte of traffic against a 48 FLOP/byte machine balance). It is not
12% of GPU time.

### 3.2 Existing predicates it should honour, and doesn't need to

- `fast_bf16_hardware_available(cc)` (`common.cuh:344-347`, ≥ Ampere) exists and is consulted only by
  the cuBLAS/batched path (`ggml-cuda.cu:2170-2196`) and by `bf16_mma_hardware_available` for *kernel
  selection* (`mmvf.cu:871, 879`). The bf16 kernel body never asks.
- `fast_fp16_available(cc)` (`common.cuh:324-328`) explicitly excludes cc 610
  (`... && ggml_cuda_highest_compiled_arch(cc) != 610`), which is why
  `const enum ggml_prec prec = fast_fp16_available(cc) ? ... : GGML_PREC_F32;` (`mmvf.cu:654, 746`)
  always gives F32 accumulation here, and why the half-accumulate path
  (`mul_mat_vec_f_cuda_switch_ncols_dst<T, half>`, `mmvf.cu:618-628`) is dead code on this card.
- `vecdotq.cuh` contains **zero** mentions of bfloat16: there is no bf16 `dequantize_mul_mat_vec` /
  mmvq path to fix, and no `__nv_bfloat162` path that is "gated to newer archs" in the way the brief
  suspected. bf16 has exactly one CUDA path and it already takes the 2-wide one.

### 3.3 The profile already falsifies the hypothesis

From the kernel table in `PROFILE-2026-12-12.md`, at 64 tokens and 1619 ms GPU:

| kernel | GPU ms (64 tok) | traffic/token | rate |
|---|---|---|---|
| `mul_mat_vec_f<bf16,*>` (hc_ffn_*, conversion present) | 191 ms | 0.381 GB/token | **127 GB/s** |
| `mul_mat_vec_f<f32,256>` (`ffn_gate_inp`, **no conversion at all**) | 50 ms | 0.084 GB/token | **107 GB/s** |
| `mul_mat_vec_q<q8_0>` (the best-behaved family here) | — | — | 143 GB/s |

The dtype with a conversion is *faster per byte* than the dtype without one. The limiter is the
shape (one block per row; 260 and 8192 rows; 16 KB and 512 B per row), not the element type.
The realistic kernel-side ceiling is 127 → 251 GB/s, i.e. 2.99 → 1.52 ms/token, and a 2× bandwidth
jump on a shape family that the f32 kernel also fails on is not a patch, it is a retune project.

### 3.4 If you still want a kernel change, the only defensible one

Not "remove the conversion". For `hc_ffn_up` (K=256, M=8192, 512 B/row) the work per block is one
load instruction; the fix is **more rows per block** (e.g. 4 rows to a 128-thread block, 32 threads a
row), which cuts block count 4× at identical bytes. It touches `mul_mat_vec_f` for all of
f32/f16/bf16 and therefore every `mul_mat_vec_f` on the card, so it needs the full
`bench/gate.sh` ops suite and an in-session A/B (`KRAKER_PARTNER_BIN`, which the harness supports
natively). Ceiling: ~0.65 ms/token for `hc_ffn_up`. Not worth it before the geometry retune that
the profile already ranks first.

### 3.5 Dead end worth recording

`ffn_gate_inp.weight` is f32 (2%, 0.78 ms/token) and **cannot be fixed from the pack**: the name is
hard-excluded from quantization (`src/llama-quant.cpp:315`), and `tensor_allows_quantization()`
returns the source type before `--tensor-type` is ever consulted (`:787-789`). No recipe can touch
it. Only a kernel/format change can.

---

## 4. Ranking

Assumes: today 30.1–30.6 t/s (ledger: `tg128 = 30.136` on a cold card,
`results/raw/p40-qwen4-35b-a3b-20261212T150919Z.jsonl`), 29–33 ms/token, 0.381 GB/token of bf16
in 2.99 ms/token of GPU time.

| | A — re-quantise hc_ffn_* to q8_0 | B — kernel work on the bf16 matvec |
|---|---|---|
| **bytes/token** | −158.5 MB (−5.1% of roofline) | 0 |
| **expected gain** | 0.6–1.3 ms/token, **+2 to +4% tg** (30.1 → 30.7–31.3). Lower end if `hc_ffn_up` stays overhead-bound (272 B rows may be *worse* per block than 512 B); upper end if `mul_mat_vec_q`'s multi-row-per-warp geometry also fixes `hc_ffn_up`. | 0 to 1.47 ms/token in theory, **~0 expected**, because the conversion-free f32 path is slower per byte on the same shape family. |
| **risk** | quality of two per-layer residual projections, unmeasured for this family; mitigated by KLD vs the current pack. Zero code risk. | touches every f32/f16/bf16 matvec on the card; per-fork, per-arch, easy to regress the q8_0 shapes indirectly via register pressure. |
| **gate cost** | 1 dry-run (0.4 s, done) + 1 quantize pass (28 GB read + 26 GB write, single-threaded rows; budget 10–20 min, CPU only, no card) + **1 two-model `llama-bench` session + 2 ppl/KLD runs (~25–40 min of card time)** | rebuild + full `test-backend-ops` (16000 tests) + an in-session interleaved bench (`KRAKER_PARTNER_BIN`, which the harness supports natively) + ppl/KLD: **~1.5–2 h of card time** |
| **reversible** | delete one file | revert a patch |
| **portable** | yes — helps any card without fast bf16, including a 1080 Ti fleet | P40-only |

**Ranking: A first, B not at all until the profile's geometry item is done.** A is a
pack-side change with a validated dry-run, a measurable byte reduction, and no code risk. B is a
2× bandwidth jump that the profile's own f32 row already argues against.

### Exact A/B for option A

Build the pack (no card):

```
cd ~/pkgs/src/llama.cpp-p40
# 1. re-validate the plan (must print "80 bf16 -> q8_0" and nothing else)
<the command in §2.2, with --dry-run and out path /tmp/dry.gguf>
# 2. do it
<the command in §2.2>
ls -la ~/models/qwen4-35b-a3b/Qwen4-35B-A3B-Q2_K-hcffn-q8_0.gguf   # expect ~26412 MiB
```

Speed. **The 4-session route cannot resolve +3%**: the ledger already has the same build and pack
reading `tps_tg = 30.136` and `26.504` in two cold sessions
(`results/raw/p40-qwen4-35b-a3b-20261212T1509{19,26}Z.jsonl`), a 12% spread with no arm difference at
all. A pack swap therefore has to be measured inside one process. `llama-bench` takes a list of
models (`tools/llama-bench/llama-bench.cpp:1112`, loop at `:1328`), so one cold-card invocation loads
both packs and runs the whole matrix for A, then for B, without a session boundary in between:

```
cd /home/eduardoneville/research/aird/kernel-kraker
OLD=~/models/qwen4-35b-a3b/Qwen4-35B-A3B-Q2_K-00001-of-00003.gguf
NEW=~/models/qwen4-35b-a3b/Qwen4-35B-A3B-Q2_K-hcffn-q8_0.gguf

~/pkgs/src/llama.cpp-p40/build/bin/llama-bench \
  -m $OLD -m $NEW -r 10 -p 0 -n 128 \
  -ngl 999 -fa on -ot per_layer_token_embd=CPU
```

Read the two `tg128` rows as a ratio in that one output; the ratio survives clock drift, the
absolute numbers do not (`docs/PROTOCOL.md` §2/§3). This is a block-A-then-block-B design, not a
strict A,B,B,A: `-r 10` averages drift within each block, and if the two blocks disagree with a
repeat run the result is a tie. Repeat with `-p 512` to prove prefill did not move.

Then record it for the ledger, which holds one model per session:

```
bench/run.sh --combo p40-qwen4-35b-a3b --engine llama.cpp \
  --bin ~/pkgs/src/llama.cpp-p40/build/bin --model $OLD --arm-name hcffn-bf16 \
  --quant Q2_K --depths 0 --reps 5
bench/run.sh ... --model $NEW --arm-name hcffn-q8_0 --quant Q2_K --depths 0 --reps 5
bench/run.sh ... --model $NEW --arm-name hcffn-q8_0 --quant Q2_K --depths 0 --reps 5
bench/run.sh ... --model $OLD --arm-name hcffn-bf16 --quant Q2_K --depths 0 --reps 5
```

A,B,B,A in that order, card ≤30 C at each start, order recovered from the `ts` field (there is no
`--notes` flag; `--interleave` only varies args/`KRAKER_PARTNER_BIN`, never the model). Treat the
four-session mean as corroboration only.

(`--engine-args` is omitted on purpose: `combos/p40-qwen4-35b-a3b/engine-args.txt` arm `baseline`
supplies `-ngl 999 -fa on -ot per_layer_token_embd=CPU` and the gate reads the same file.)

Quality — KLD against the current pack's logits, not a vibe check:

```
# base logits from the pack we ship today (3 chunks, ~0.6 GB each; --chunks is an int count)
bench/gate.sh --bin ~/pkgs/src/llama.cpp-p40/build/bin --model $OLD --write-kl-base --chunks 3
# now gate the new pack against that base, plus the pinned-corpus ppl
bench/gate.sh --bin ~/pkgs/src/llama.cpp-p40/build/bin --model $NEW
```

`bench/expected.json` has `ppl`/`band`/`kld_max` null ("UNBASELINED" — it prints and does not fail),
so record the ppl and KLD numbers and set the band from the A-arm before accepting the B-arm. A
change this small should land far below the published 0.0134 KLD at 6.21 bpw
(`research/11-quants.md:41`); if it does not, the hc_ffn family is more sensitive than anyone
documented and B becomes the only route.

One nsys run on the new pack, same command as the profile, confirms the mechanism rather than the
outcome: `mul_mat_vec_q<q8_0>` should appear where `mul_mat_vec_f<bf16,*>` was, with ~180 MB/token
instead of 338.

### Exact A/B for option B (only if A is rejected)

```
git -C ~/pkgs/src/llama.cpp-p40 checkout -b p40-mmvf-rows
# edit ggml/src/ggml-cuda/mmvf.cu: rows-per-block for ncols_dst==1 when ncols2 <= 4*block_size
cmake --build build -j
bench/gate.sh --bin ~/pkgs/src/llama.cpp-p40/build/bin --model $OLD --dry-run   # then for real
KRAKER_PARTNER_ARGS="-ngl 999 -fa on -ot per_layer_token_embd=CPU" \
KRAKER_PARTNER_BIN=~/pkgs/src/llama.cpp-p40/build-orig/bin \
bench/run.sh --combo p40-qwen4-35b-a3b --engine llama.cpp \
  --bin ~/pkgs/src/llama.cpp-p40/build/bin --model $OLD --arm-name mmvf-rows \
  --quant Q2_K --depths 0 --reps 5 --interleave mmvf-stock
```

This interleaves inside one session. Success bar: the bf16 kernels' rate in nsys moves from
~127 GB/s towards 200 GB/s and the interleaved `tg128` ratio clears the noise, which this design
controls for; anything under 3% is indistinguishable from the clock behaviour the ledger shows.

---

## 5. Roofline arithmetic at 251 GB/s

```
total per token now                  3.093 GB   12.32 ms   81.2 t/s ceiling
minus hc_ffn_* (bf16 -> q8_0)       -0.158 GB
total after option A                 2.934 GB   11.69 ms   85.6 t/s ceiling   (+5.3%)

hc_ffn_down_inject  0.170 GB -> 0.090 GB
hc_ffn_up           0.168 GB -> 0.089 GB
```

At the measured 30.1 t/s (33.2 ms), the same 0.158 GB removed is worth:
- 1.25 ms if the q8_0 kernels run at 127 GB/s (the bf16 rate today) → 31.96 ms → 31.3 t/s;
- 1.11 ms at 143 GB/s (the q8_0 rate the profile measures elsewhere) → 32.09 ms → 31.2 t/s;
- 0.63 ms if only `down_inject` speeds up and `hc_ffn_up` stays overhead-bound → 32.57 ms → 30.7 t/s.

Note the direction of the trap: q8_0 makes `hc_ffn_up` rows **smaller** (512 → 272 B) while the
block still does one row, so the per-block overhead per byte gets *worse*. That tensor's problem is
row geometry, not bits — which is exactly why "re-quantise" and "fix the kernel" are not
substitutes for the shape fix, and why the honest expected value of A is "2 to 4%", not the 5.3% the
byte arithmetic promises.

Sanity check on the whole exercise: the profile's budget has the bf16 item worth ~2.5 ms and
62 t/s at the end. Removing the bytes and running the remainder at 251 GB/s can recover at most
2.99 − 1.52 = **1.47 ms**, and only a kernel retune that also fixes the f32 `ffn_gate_inp` shape
(0.78 ms) gets near the rest. The 2.5 ms figure should not survive into a plan.

---

## 6. What needs the card to decide

1. **Does q8_0 beat bf16 on these two shapes?** Everything in §5 depends on it, and it cannot be
   answered from the headers — it is one two-model `llama-bench` invocation plus the ppl/KLD pair
   (~25–40 min). Predict +2–4%; the ppl/KLD pair is the veto.
2. **Is the hc_ffn family KLD-sensitive?** Unmeasured anywhere in the literature we cite
   (`research/11-quants.md` covers `ffn_*_exps`, `attn_*`, `ssm_out`, never `hc_*`). Needs the
   `--write-kl-base` run against the current pack. If it is sensitive, option A dies and option B
   becomes the only route — and option B's expected value is currently ~0.
3. **Does the nsys trace confirm the split** between `hc_ffn_down_inject` (bandwidth-bound) and
   `hc_ffn_up` (overhead-bound)? One profile run of the new pack settles whether the win came from
   bytes or from `mul_mat_vec_q`'s row batching — that determines whether the *next* fix is the
   geometry retune or a rows-per-block kernel.

Not needed from the card, already decided here: f16 is a no-op (same bits, `fast_fp16_available`
false at cc 610); `ffn_gate_inp` cannot be touched by any recipe (`src/llama-quant.cpp:315, 787`);
`--allow-requantize` must not appear in the A command.
