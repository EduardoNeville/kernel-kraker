# kernel-kraker

One optimized inference engine per (model, GPU card), measured, gated, published.

`https://github.com/EduardoNeville/kernel-kraker` - MIT for our code, no weights, no drivers.
Status and every step: [`WORKLOG.md`](WORKLOG.md). Current combo state: [`matrix.yaml`](matrix.yaml).

The unit of work is a **combo**: a model on a card. Each combo gets its own repository
(`kraker-<card>-<model>`) holding the patch stack, the raw run log, and a `VERIFY.sh` that
reproduces the headline number. This repository is the control plane: the method, the matrix, the
harness, and the research that chose the targets.

Not a model server. Not a quantizer. The product is a **measurement ledger plus the patches that
earn it**.

## The loop

Every step below ends in a commit and a push. One step, one commit, with the measurement in the
message - that is the same rule as `docs/UPSTREAM.md` §"Rules for a patch", applied to the programme
itself. A step that is not committed did not happen.

| # | stage | what runs | cost | automated |
|---|---|---|---|---|
| 0 | **feasibility** | `tools/gguf_info.py` on the model header; does the engine load this arch; does the quant fit the card | 5 min, no GPU | yes |
| 1 | **roofline** | bytes/token from the GGUF, ceiling from the card's *measured* bandwidth | 1 min | yes |
| 2 | **baseline** | stock engine, fixed protocol (`docs/PROTOCOL.md`), 3 quant points | 1-2 GPU-h | yes |
| 3 | **config sweep** | engine knobs + quant + KV type + context; runtime-tunable so it does not rebuild | 2-4 GPU-h | yes |
| 4 | **kernel work** | only if stage 3 lands under 85% of the roofline: patches from the library, each gated | 1-5 days | proposed by agent, reviewed by human |
| 5 | **publish** | bundle, raw logs, `VERIFY.sh`, README with the delta vs the same-session stock | 30 min | yes |

Stage 4 is where the existing P40 fork's value lives, and it is the only stage that is not
mechanical. The other five exist so that stage 4 is spent on models and cards where it can pay.

## Method, inherited

This repository was extracted from `llama.cpp-p40` (a sm_61 fork of a sm_60 fork, +36% decode on a
27B, +45-61% at 16k context) and from the 329-entry OPTLOG behind it. What transfers:

- **Cold cards, interleaved A/B, ratio not absolute** - `docs/PROTOCOL.md` §2-3.
- **The roofline decides**, not intuition: the P40 streams 253 GB/s measured, not the 346 on the
  spec sheet; a dense 27B at 8.41 GB is bounded at 30.1 t/s and the fork reached 69% of that.
- **Gates before speed claims**: full op suite, perplexity on a pinned corpus, KLD against fp32,
  token agreement. A passing op suite is not correctness - it runs one op, with host syncs.
- **One patch per win**, arch-gated, with the measurement in the commit message.
- **Prove the path is taken before tuning it.** A draft model that silently declines looks exactly
  like a fast one that works.

## Matrix

`matrix.yaml` is the source of truth: model x card -> engine, quant, status, measured t/s, % of
roofline. `tools/matrix.py` renders the table below from it.

<!-- matrix:begin -->
| model | card | engine | quant | status | t/s | % roofline |
|---|---|---|---|---|---|---|
| Qwen4-35B-A3B | Tesla P40 24GB | llama.cpp-p40 fork 810c9b821 + patches (+6.3% over stock) | Q2_K pack (ggml-org, 27.9 GB) | published | 32.9 | 40.6 |
| Qwen4-35B-A3B | RTX 3060 12GB | llama.cpp | - | planned | - | - |
| Qwen4-35B-A3B | RTX 4060 Ti 16GB | llama.cpp | - | planned | - | - |
| Qwen4-35B-A3B | RTX 3090 24GB | llama.cpp | - | planned | - | - |
| Qwen4-35B-A3B | RTX 5090 32GB | llama.cpp | - | planned | - | - |
| Qwen4-35B-A3B | Ryzen AI Max 395 / Radeon 8060S 128GB unified | llama.cpp or Strata | - | planned | - | - |
| Qwen3.8-27B | Tesla P40 24GB | llama.cpp-p40 | - | published | - | - |
<!-- matrix:end -->

## Reproduce

    tools/gguf_info.py /models/Qwen4-35B-A3B-Q2_K-00001-of-00003.gguf \
                       /models/Qwen4-35B-A3B-Q2_K-00002-of-00003.gguf --bw=251
    tools/probe.sh                       # card fingerprint: bw, dp4a, fp16, latency
    tools/matrix.py --write              # re-render the table above from matrix.yaml

Still to build, in this order: `bench/run.sh` (the protocol wrapper), `bench/gate.sh` (op suite +
perplexity + KLD), `bench/golden.sh` (32-token smoke test). Until they exist, the commands they wrap
are the ones in `docs/PROTOCOL.md` and in the P40 fork's `tools/gate.sh`.

## Documents

| `docs/PROGRAM.md` | the design: tier model, engine selection, automation, costs, sequencing, risks |
| `docs/PROTOCOL.md` | measurement rules; a published number is worthless without them |
| `docs/UPSTREAM.md` | upstream merge policy and the patch-stack discipline |
| `docs/STRATEGY.md` | what the negative results mean for the programme, and the decision rule for spending a week on a combo |
| `docs/KERNEL-PLAN.md` | how the fork gets faster than stock: Phase 0 localise the 12%, Phase 1 remove it, Phase 2 the four ranked kernel targets with pass thresholds |
| `matrix.yaml` | model x card -> engine, quant, status; the only dashboard |
| `research/` | eleven reports: engines, cards, quants, the P40 method, Strata, RunPod, legal, demand, competitors, prior art |
| `research/INDEX.md` | the ten findings that changed the plan |

## Non-negotiables

1. Numbers are same-session interleaved. Anything else is an anecdote.
2. Every published build passes the gates and ships its logs.
3. No NVIDIA runtime inside an MIT declaration; no model weights redistributed; no vendor marks in
   the product name.
4. A patch that cannot be explained to a reviewer does not ship.
5. Stage 4 is a bet, not a religion. If it stops paying on a combo, publish stage 3's result and move to the next card.
