# What the negative results mean for the programme

Written after step 13, when three levers on the first combo were killed in one session. The short
answer: the programme is intact and the first combo is nearly out of room. Those are different facts and
it matters that they are not confused.

## 1. Separate the product from the first customer

The product is not "a fast P40 build". It is: **for a newly released model, within days, produce a gated
bundle per card, with numbers a stranger can reproduce, at a cost of about a day and a few dollars.**

On that claim, step 0-13 delivered:

| claim | evidence |
|---|---|
| coverage speed | Qwen4-35B-A3B public 2026-12-04; loadable, gated (20,062/20,062 ops; ppl 2.8194) and published by 2026-12-12 |
| reproducible numbers | `VERIFY.sh` re-hashed the 27.9 GB pack and matched; ledger carries clocks, temps, lib sha per run |
| measurement survives audit | five defects found and fixed in one day (hot-card drift, corpus drift, log overwrite, chunk-count leak, IQR-vs-median); the rig went from "resolves nothing" to **±2% per shape** |
| per-combo cost | 3-6 GPU-hours, half a day of agent time, ~$1-2 rented; +1 week only if kernel work is attempted |

That is the part that generalises, and it is now built and exercised end to end. Nothing in the negative
results touches it.

## 2. The P40 combo is a mature target, not a broken method

34.9% of roofline with three levers dead:

| lever | verdict | number |
|---|---|---|
| geometry constants | refuted | 1.0225 / 1.0115 / 0.9975, all CIs straddle 1.0 at ±2% |
| launch fusion | already done upstream | `moe_weighted_reduction_f32` 40.6x/token |
| hc_ffn bf16 -> q8_0 pack | refused (quality) | KLD 0.028168, top-1 94.284% vs 98% bar |

Read it as what it is: llama.cpp on Pascal has been tuned by a community for years; the obvious levers
are gone and the published competitor landscape (solo sm_61 patch sets, Strata's merged P40 work)
confirms it. **A mature target is the normal case, not an accident.** Most (model, card) pairs the
programme meets will be either mature (no headroom) or new (headroom, but the win is config, not
kernels). Both outcomes are publishable; only one of them is a kernel story.

## 3. There is one lever left, and its mechanism fits both confirmed bottlenecks

**MTP / speculative decoding.** The model ships a 1-layer MTP head (`mtp-Qwen4-35B-A3B-Q8_0.gguf`,
2.01 GB) and this fork supports it as a sidecar (`common/arg.cpp:274-388`, `plan_spec.mtp`).

Why it is the right next experiment rather than a hopeful one: the profile found two bottlenecks, and
MTP attacks both with the same change.

1. **Small-M matvecs run at 84-156 GB/s** where the card streams 251. That is latency, not geometry -
   geometry is refuted. The one thing in the shape data that *did* scale is more rows per launch:
   `q8_0` at M=2048 reads 86 GB/s, at M=8192 it reads 173. A 4-token verify step turns M=1 into M=4.
2. **2,372 launches per token over a ~59-node serial chain.** Four tokens per cycle amortises the
   chain's latency instead of paying it four times.

Evidence it pays on this architecture: the P40 fork measured **+15% tokens/cycle** with sampled MTP at
2k on a 27B, and published Qwen4 numbers put MTP at 13-57%. Predicted here: **20-40%**, which is the
first candidate in this combo whose effect clears the end-to-end resolution (~15%) rather than sitting
under it.

## 4. The decision rule this session earned

A combo gets kernel effort only if all three hold:

1. **gap** - stock is under 60% of the measured roofline (P40/Qwen4: 34.9%, passes);
2. **mechanism** - at least one lever predicts an effect >= 2x the instrument's resolution *for the
   measurement that will judge it* (per-shape ±2%, end-to-end ±15%);
3. **population** - the card has enough users to justify a week (P40: 60 eBay sales/30d, the weakest
   card in the queue on this axis).

If a lever fails rule 2, it does not get a week; it gets an hour or nothing. That is why geometry got
100 rounds and died in 20 minutes instead of a week.

## 5. So the plan is: one more experiment here, then move

1. **Now, on this card:** MTP. One download (2 GB), one A/B, half a day. If it lands >= 20%, the combo
   is republished with it; if it lands under the resolution, the combo is *finished* and the write-up
   says why.
2. **Next, where the population is:** the 12-16 GB class is ~14x the 24 GB class on Steam, and those
   cards cannot hold Qwen4-35B-A3B whole, so the win there is **stage 3** - pack choice, expert-offload
   configuration, KV type, context - not kernels. That is exactly the lane this pipeline already
   automates, and it needs no secret sauce.
3. **Then** the 3090 (most liquid used card, $0.22/h rented) for the pairs where a kernel story exists
   on a modern arch.
4. **The P40 lane** continues as the cheap, zero-rental testbed for *method* changes, not as the place
   where speed records are set.

## 6. What would actually end the programme

Not a refuted lever. Only two things:

- **no combo where stock is under 60% of roofline** - i.e. the engines are all near-optimal everywhere
  we can measure. Today that is false for at least the tight-VRAM class, where 35% is common.
- **per-combo cost that does not fall** - if every combo took a week of kernel work, the model breaks.
  Today the mechanical stages take half a day and the kernel stage is optional, which is the shape the
  plan predicted.

## 7. What the negative results are worth

Three refuted levers with confidence intervals are worth more to a reader than one cherry-picked win,
and they are the reason the published bundle can claim credibility at all. They also cost 20 minutes
each once the instrument was right. The expensive part of this session was not the failures - it was
building an instrument that could distinguish a failure from a win, which is now built and reusable for
every combo that follows.
