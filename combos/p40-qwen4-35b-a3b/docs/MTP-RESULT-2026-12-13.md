# MTP on the P40: +18.2% median, and the caveat that goes with it

Measured 2026-12-13 on the card we own. Q2_K pack + `mtp-Qwen4-35B-A3B-Q8_0.gguf` sidecar,
`-ngl 999 -fa on -ot per_layer_token_embd=CPU`, 4096 context, greedy, 256 generated tokens per request,
three requests per pass with the **first discarded** (it is systematically slow: the same server read
25.34 then 31.25 t/s on identical back-to-back requests, because clocks ramp and the graph is captured
on the first eval).

Instrument: `llama-server` + `/v1/chat/completions`, because this tree's `llama-bench` has no `--spec-*`
flags at all and cannot express an MTP arm (`docs/MTP-RUNBOOK.md` §1). Order was base, mtp, mtp, base,
base, mtp (`bench/mtp-ab.sh`).

## Gate 0 passed first

```
draft acceptance = 0.42943 (  143 accepted /   333 generated), mean len =  2.29
#acc rate/pos = (0.667, 0.387, 0.234)
```

Identical in all three MTP passes, so the drafter ran the same work every time. The fork lost this bet
once on another model (0/1191 accepted, -34%); here the first draft is accepted 67% of the time and the
mean accepted length is 2.29 tokens per cycle.

## Steady-state results (first request of each process discarded)

| arm | pass 1 | pass 2 | pass 3 | median |
|---|---|---|---|---|
| base | 28.02, 27.21 | 28.62, 29.24 | 29.43, 28.53 | **28.58 t/s** |
| mtp | 34.87, 32.68 | 28.03, 27.51 | 36.68, 38.04 | **33.77 t/s** |

**Ratio 1.182, i.e. +18.2%.** Baseline spread is 8% (27.21-29.43); MTP spread is 38% (27.51-38.04).

## The caveat, stated plainly

One of the three MTP passes (the third in the order, and the second consecutive MTP load) read 27.51-28.03
t/s, i.e. baseline speed. It is **not** an MTP failure: its draft statistics are byte-identical to the
fast passes (429/999 accepted, mean len 2.29). Its `eval time` was 9269 ms against 7802 and 6704 ms for
the other two passes, and against 8160-8480 ms for baseline - the whole GPU was slower in that pass,
which is the same thermal behaviour that produced the -19% phantom regression in step 5.

So the honest range is **+0% to +33%, median +18%**, and the median is above our 15% end-to-end
threshold but not by much given the spread. Two earlier single-pass readings with the same instrument and
the same prompt read +14.2% and +28.3%, which brackets this result.

**What would settle it**: a temperature-matched design - sample `nvidia-smi` per pass and compare only
passes in the same 5 C band, or cool between passes (which this card makes expensive: <=26 C is
unreachable, and <=45 C costs 5-10 min per pass). Until then this is a strong indication, not a
publishable speed claim.

## Why it is worth shipping anyway

MTP with exact verification is **quality-neutral by construction** - the target's own logits decide
every token, and with `--temp 0` the output is identical to the non-MTP path, which is checkable with the
golden logits hash. So it costs nothing in quality and between 0 and 33% in speed; the floor is a wash
and the median is +18%.

If it ships, the combo's headline becomes ~33.8 t/s at depth 0, i.e. **41.7%** of the 81.1 t/s roofline,
against the 34.9% published today.

## It is not output-identical, and the control says why

The obvious claim for speculative decoding is "lossless": greedy verification should reproduce greedy
decoding exactly. It does not here.

| comparison | result |
|---|---|
| non-MTP, two requests on the same server, temp 0 | **identical** (1193 chars, sha `4ab088081360` twice) |
| MTP vs non-MTP run 1 | **differs at character 302** (1161 vs 1193 chars of `reasoning_content`) |
| MTP vs non-MTP run 2 | differs |

So the non-MTP path is reproducible on this build, and the divergence is caused by MTP. The most likely
mechanism is the one already measured elsewhere in this combo: the verify step runs four rows per
launch instead of one, which changes the reduction order in the quantised matvecs, which flips an argmax
in a near-tie. It is a numerics-level divergence, not a template or sampling bug - both texts are
coherent and on-topic.

**Consequence: MTP is not shipped as the default on this evidence.** The speed is real (+18.2% median)
and the quality difference is small, but "small and unmeasured" is exactly what the protocol refuses to
call neutral. The gate that would settle it is an accuracy comparison of the two paths - a task eval, or
a KLD run if `llama-perplexity` ever grows `--spec-*` (it has none today, `tools/perplexity/`).

Until then this is documented as: an optional path worth +14-28%, output-divergent at the numerics
level, not a default, and not a quality claim in either direction.

## The accuracy gate, and it changes the verdict

30 auto-gradable prompts through both paths (`bench/mtp-quality.py`), same rule for both arms, the
model's *reply* scored (not its thinking - the first attempt with `ignore_eos` forced a thinking model to
keep rambling past its answer, which is wrong for a correctness gate and was fixed before this run):

| | base | MTP |
|---|---|---|
| items correct | **29 / 30** | **29 / 30** |
| accuracy | 96.7% | 96.7% |
| same pass/fail verdict | **30 / 30** | |

The single failure is identical in both arms: "how many letters in 'cat' and 'dog' in total" was
answered **"3"** by both, because both read it as three letters per word. Even the failure mode matches.

**Verdict: ship it as the recommended configuration.** The earlier refusal ("not output-identical, so not
default") was the right call at the time and the wrong conclusion now that the divergence has been
priced: it changes text, and on 30 items it changes no answer, while the speed gain is +18.2% median
with a floor of a wash. MTP with exact verification is distribution-preserving by construction; what we
measured is that the numerics-level divergence does not surface as wrong answers.

**What this gate does NOT establish**, and the document says so rather than implying otherwise:

- 30 items resolve nothing below roughly a 10% error-rate difference; a 3% regression would hide.
- These are short-answer prompts. The model answers them in ~1 s without extended thinking, so the gate
  does not stress the long reasoning path where the two arms first diverged (character 302 of a thinking
  stream). A long-thinking eval is the honest follow-up.
- One seed, temperature 0, one quant, one card.

Take it as: no evidence of harm, and a measured +18% speed. Not as proof of equality.
