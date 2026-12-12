# Upstream policy

## Posture

Publish, do not submit. llama.cpp's `AGENTS.md` exempts forks and forbids fully autonomous agents
from contributing to `ggml-org/llama.cpp`; batch or automated PRs can get a contributor banned. So:

- forks publish, with the patch series and the evidence attached;
- a named human opens at most one PR at a time, answers review, and owns maintenance;
- nothing automated ever touches the upstream tracker.

Realistically, sm_61-specific kernel tuning has low upstream value. The honest framing is "we
maintain this, here is the patch if you want it", which is also what keeps maintainers non-hostile.

## Patch stack, not fork-forever

Upstream moves ~700 commits a month and every merge re-breaks a Pascal assumption. The OPTLOG
records a new `launch_fattn` parameter shifting an argument into a `bool` with no warning, and two
cross-stream races that passed ~14,600 op cases for weeks.

So each win is a patch, not a branch:

    patches/
      01-p40-mmvq-geometry.patch
      02-p40-prmt-sign.patch
      03-fp16-paths-off.patch
      ...
    upstream.txt        # the upstream SHA the stack was last validated against

Rules for a patch:

1. **One logical change.** If the commit message needs "and", split it.
2. **Arch-gated at the call site and in the host-side allocator**, both reading the same predicate
   (`fast_fp16_available(cc)`), because host code reads `__CUDA_ARCH_LIST__` while device code reads
   `__CUDA_ARCH__` and the two disagreeing is how sm_61 got the P100 paths.
3. **The measurement is in the commit message**: same-session interleaved A/B, before and after, the
   card's temperature, and the gate results. A patch with no measurement is a hypothesis, not a win.
4. **Revertible in isolation.** The stack applies in order; any prefix must build, pass gates, and be
   shippable - because one of them will turn out to be wrong after an upstream merge.
5. **No new CLI knobs in a shipped build.** Search knobs are env-gated and compiled out of releases;
   a plain build cannot silently miss the tuning (the P100 fork deleted its `-DP100_*` flags for this
   reason).

## Merge procedure

    git fetch upstream && git log --oneline HEAD..upstream/master | wc -l     # know the size first
    git merge upstream/master
    tools/gate.sh --full        # op suite, ~25 min, 0 failures
    tools/klgate.sh             # KLD against the pre-merge logit snapshot  (to build)
    VERIFY.sh                   # first 32 token ids of 3 fixed prompts

A clean merge is not a correct merge. If the KLD snapshots do not exist yet for a combo, create them
*before* the next merge; that is the first thing a new combo owes the one after it.

## What we do not do

- No upstream PR from automation.
- No "sync everything" merge that also changes behaviour. Behaviour changes are their own patches.
- No patch that only wins on one quant type and silently costs on another without a note in
  `RESULTS.md` - the per-type MMQ tuning showed exactly that failure mode (+12% Q8_0, -52% Q6_K).
