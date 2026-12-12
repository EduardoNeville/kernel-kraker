# Shapes — the per-kernel bisection harness

Status 2026-12-12: `bench/shape.sh` is in the tree and self-tested (`bench/shape.sh --self-test`).
Nothing has run a full shape sweep on the card yet: the numbers in §3 are derived from the profile
and from the fork's op-suite table, not from this harness. One accidental single sample exists
(§3.3) and it does not agree with the model — which is the reason this file exists.

`p40-matvec <type> <K> <M> <ncols> [iters]` times one `ggml_mul_mat` and prints `us` and `GB/s`
(`~/pkgs/src/llama.cpp-p40/tools/p40-matvec/matvec.cpp`). It is the only tool that answers a
geometry question in seconds instead of minutes, so it is what
`combos/p40-qwen4-35b-a3b/docs/proposals/01-mmvq-geometry.md` §6 asks for.

## 1. What the harness measures

For each shape, alternately against two library sets, `--reps` rounds (odd rounds `base,new`, even
rounds `new,base`; `--reps 2` is literally `base,new,new,base`):

    LD_LIBRARY_PATH=<libdir> p40-matvec <type> <K> <M> <ncols>

and per shape it reports base median GB/s, new median GB/s, `ratio = new/base`, both spreads
`(max-min)/median`, and a verdict:

| verdict | rule |
|---|---|
| `WIN` | ratio >= 1.05 **and** both spreads < 5% |
| `LOSS` | ratio <= 0.95 (no spread guard — read the spread column) |
| `TIE` | everything else, including a big ratio with a noisy arm |

Nothing is written to disk: the table is on stdout, `--json` puts the full run (including
`nvidia-smi` temperature and SM clock before and after **every** invocation, both library
sha256s, and the resolved `libggml-cuda.so` path per arm) on stdout instead. Redirect it yourself:

    bench/shape.sh --base /tmp/bin-base --new ~/pkgs/src/llama.cpp-p40/build/bin --json \
        > results/raw/shape-$(date -u +%Y%m%dT%H%M%SZ).json

Exit codes: `0` verdicts produced, `2` refused (contended card, card above 30 C, a libdir where
`LD_LIBRARY_PATH` would not win, a launch that failed or printed no `GB/s`).

## 2. What it does NOT measure

- **Absolute GB/s.** `p40-matvec` syncs once after all `iters` calls, so the printed number carries
  host submission and per-call overhead. Card state moves it 15-20%: the same binary at the same
  shape read **86.5 GB/s** at one moment and **72.1 GB/s** later on 2026-12-12 (§3.3 got 96.9).
  The absolute value is a sanity check; the ratio inside one session is the result.
- **The model.** No launch gaps (23% of a token's wall clock), no `quantize_q8_1` (327 launches/token),
  no mixed-M launch mix, no KV cache, no bf16→f32 conversion at launch boundaries. A shape can gain
  here and lose end to end; only `bench/run.sh` scores `t/s`, and only `bench/gate.sh` says
  "correct".
- **Correctness.** It never checks an output value. A geometry change that is 30% faster and wrong
  passes this harness and fails `bench/gate.sh`.
- **Prefill or multi-column decode.** `ncols=1` only. `ncols>1` takes the `split_rows` path
  (`mmvq.cu:931`), which is a different kernel configuration — do not mix the numbers.
- **The real expert launch.** `MUL_MAT_ID` with `n_expert_used=8` launches a `(rows, 8, 1)` grid
  (`mmvq.cu:2223`); here `M` is the per-expert row count at `grid.y=1`. The q2_K/q4_K shapes below
  measure the block geometry (warps, rows, trips) that the proposal changes, not the full launch.
- **Temperature control.** It records temp/clocks, it does not hold them. Anything above 30 C at
  start is refused; drift inside a run shows up as spread, not as a correction.

## 3. Known numbers, 2026-12-12 (they drift 15-20% with card state)

Bytes per launch = `K*M * bytes/weight`, with `q8_0` 34/32, `q2_K` 84/256, `q4_K` 144/256, `bf16` 2,
`f32` 4. The `µs` column is *derived* (bytes ÷ GB/s) — it is what to expect, not something measured.

### 3.1 In-model rates (the profile, 2026-12-12)

Per-launch averages over the mixed M of a real run, launch gaps included. These are the numbers a
geometry change has to move, and they are averages — §3.3 shows one shape reading far below its
bucket average in isolation.

| bucket | GB/s in the model | share of GPU time | source |
|---|---|---|---|
| `mul_mat_vec_q<q8_0>` (K=2048, M=2048-4096) | ~143 | 45.3% | `PROFILE-2026-12-12.md` §Kernel table |
| `mul_mat_vec_q<q2_K>` (expert gate/up) | ~123 | 7.1% | same |
| `mul_mat_vec_q<q4_K>` (expert down) | ~84 | 8.8% | same |
| `mul_mat_vec_f<bf16,128>` (shared expert) | ~156 | 6.6% | same |

### 3.2 Isolated rates from the fork's op suite (k=14336, m=4096, n=1)

The same kernel at a long K row, which is what the geometry was tuned on. Use these as the
"if the shape has enough K trips per warp" reference, not as this combo's numbers.

| type | µs/call | GB/s | source |
|---|---|---|---|
| q8_0 | 272.49 | 229 | `p40-docs/RESULTS.md` (op suite) |
| q4_K | 143.73 | 230 | same |
| q2_K | 87.44 | 221 | same |
| bf16 | 496.83 | 236 | same |
| f32 | 920.41 | 255 | same (no dequant work; the clean ceiling) |
| q8_0 K=5120 M=17408 | 431 | 220 | the FFN shape the fork tuned; `proposals/01` §6 expects 431 µs to reproduce |

### 3.3 What the harness should print for the default shapes

| shape | bytes/launch | expect (GB/s, §3.1/3.2) | implied µs |
|---|---|---|---|
| `q8_0 2048 2048` | 4.46 MB | 143 (measured in isolation: **96.9**, see below) | 31 @143, 22 @200 |
| `q8_0 2048 4096` | 8.91 MB | 143 | 62 @143, 45 @200 |
| `q8_0 2048 8192` | 17.8 MB | 143 → 175-200 if P2 works | 125 @143 |
| `q8_0 5120 17408` *(control)* | 94.7 MB | 220 | 430 |
| `q2_K 2048 512` | 0.34 MB | far below 123 — launch cost dominates | ~3-8 |
| `q2_K 2048 1536` | 1.03 MB | 123 → 140-175 if P1 works | 8.4 @123 |
| `q2_K 2048 5120` *(control)* | 3.44 MB | 123, must not move | 28 |
| `q4_K 512 2048` | 0.59 MB | far below 84 — launch cost dominates | ~7-15 |
| `q4_K 2048 1536` | 1.77 MB | 84 → 110-130 if P3 works | 21 @84 |
| `q4_K 5120 17408` *(control)* | 50.1 MB | ~218 (derived from 230 at k=14336) | 218 |
| `bf16 2048 2048` | 8.39 MB | 236 at long K; the profile's in-model 156 is the real one | 36 @236 |
| `f32 2048 2048` | 16.8 MB | 255 | 66 |

Sub-1 MB shapes read low on purpose: 50 iterations of a 3 µs launch plus one sync is mostly
overhead. Their ratio is still meaningful (they are where P1 and P3 bite), their absolute GB/s is not.

The one real measurement taken so far, and the reason §2's first bullet is not pedantry: on
2026-12-12, `LD_LIBRARY_PATH=~/pkgs/src/llama.cpp-p40/build/bin p40-matvec q8_0 2048 2048 1` printed
**45.99 µs, 96.9 GB/s** (iters=50, card ~35 C, one sample, taken while verifying the loader — not a
baseline). The profile's q8_0 bucket average is 143 GB/s. Same kernel, same shape, a third slower in
isolation — either the M mix matters more than the geometry, or the card was not in the state the
profile was taken in. §6 item 2 of the proposal is exactly this question, and this is the harness
that answers it; do not read either number as "the q8_0 shape".

## 4. The bisect recipe

The binary must stay the same for both arms; only the libraries change. Every libdir needs the full
lib set, because that is where the kernel comes from (§5).

    # control build, once per session
    cp -a ~/pkgs/src/llama.cpp-p40/build/bin/. /tmp/bin-base/

    bench/shape.sh --base /tmp/bin-base --new <new-build>/bin          # add --reps 2 to go faster
    bench/shape.sh --base /tmp/bin-base --new <new-build>/bin --json > results/raw/shape-<stamp>.json

Reading it, per proposal 01:

1. `q8_0 2048 4096` up >=10% with `q8_0 5120 17408` flat → P2 (rows 2→4 at short K) lands; the
   `q8_0` bucket is 45% of GPU time, so this is the one that moves t/s.
2. `q8_0 2048 4096` flat → per-thread overhead is not what binds; P4 (warps 4→2, keeping the
   overhead and doubling trips) is the next arm. That is the §6 experiment's whole purpose.
3. `q2_K 2048 1536` up >=8% with `q2_K 2048 5120` flat → P1.
4. `q4_K 2048 1536` up >=15% with `q4_K 5120 17408` flat → P3.
5. Any **control** that reads `WIN`/`LOSS` invalidates the whole run: the comparison is broken, not
   the kernel. Check in this order — wrong libdir (the JSON records both sha256s), a launch that
   silently used the other arm's library (§5), another process on the card, or drift the median did
   not absorb (raise `--reps`).

If a change touches more than the kernel (new symbols, another ggml ABI), rebuild
`tools/p40-matvec` from the new tree and point `KRAKER_MATVEC` at it: the *same* binary still runs
both arms, so the comparison stays fair, and the JSON records its sha256.

## 5. Why `LD_LIBRARY_PATH` is enough here — and how that was checked

`ggml_backend_load_all()` looks for a `libggml-cuda.so` **next to the executable** and `dlopen`s it by
absolute path (`ggml/src/ggml-backend-reg.cpp:492` and `:554`), so a staging copy of the binary would
be needed if the backend were loaded that way. It is not, in this build:

- `GGML_BACKEND_DL=OFF` in `build/CMakeCache.txt`, so the CUDA backend is a normal shared
  dependency: `readelf -d build/bin/libggml.so.0 | grep libggml-cuda` lists
  `libggml-cuda.so.0` in `DT_NEEDED`.
- `p40-matvec` has `DT_RUNPATH`, not `DT_RPATH`. The loader search order for a `DT_NEEDED` entry is
  `LD_LIBRARY_PATH` **before** the run path, so `LD_LIBRARY_PATH` decides which kernel is mapped.

Verified three ways, none of which runs a kernel:

    $ LD_LIBRARY_PATH=/tmp/farm ldd build/bin/p40-matvec | grep libggml-cuda
        libggml-cuda.so.0 => /tmp/farm/libggml-cuda.so.0            # LD_LIBRARY_PATH wins
    $ ldd build/bin/p40-matvec | grep libggml-cuda
        libggml-cuda.so.0 => .../build/bin/libggml-cuda.so.0        # without it, the RUNPATH wins
    $ bench/shape.sh --base /tmp/emptylib --new /tmp/farm           # an empty libdir must be refused
      shape.sh: LD_LIBRARY_PATH=/tmp/emptylib did not win: libggml-cuda comes from
      .../build/bin/libggml-cuda.so.0 ...                            # exit 2, nothing measured

The third is the one that matters in practice, and the harness runs it every time: `ldcheck()` per
arm refuses unless `ldd` resolves `libggml-cuda.so` *inside the given directory*, and the resolved
paths go into the JSON (`base_resolved`, `new_resolved`). So a `--base`/`--new` typo, a bin dir
without the libs, or a future `GGML_BACKEND_DL=ON` build fails loudly instead of measuring the same
kernel twice and calling it a tie.

One consequence worth knowing: `/tmp/farm`-style dirs of symlinks work (the loader opens the symlink,
and `ldcheck` compares the path it opened, not the file it points at). `cp -a` is still the recipe in
§4 because a symlink farm breaks the moment the control build is rebuilt.

## 6. Self-test

    $ bench/shape.sh --self-test
    self-test OK: WIN q8_0 2048x2048 1.224, LOSS q2_K 2048x1536 0.890, TIE bf16 1.026,
    TIE f32 1.167 withheld by a 17.1% spread

It writes a fake `p40-matvec` (a shell script printing fixed `us`/`GB/s` in the real output format)
into a temp dir, runs the actual harness against it with `--no-guard` (no card, no libs, no `ldd`),
and asserts four crafted cases through the real parsing, median, ratio and verdict code: a clean
`WIN` (+22%), a clean `LOSS` (-11%), a `TIE` (+2.6%), and a case with a large ratio and a 17% spread
that must be withheld from `WIN` by the spread guard. It also asserts 3 rounds × 2 arms = 6 runs per
shape, i.e. that the interleaving happened.

`--list` prints the shape list and runs nothing; `--dry-run` prints every command in order with the
`LD_LIBRARY_PATH` it would use, and touches nothing (`--reps 3` prints `b,n,n,b,b,n` — check that
before every real run, it is the only way the interleaving can be wrong).

## 7. Changing the shape list

The defaults live in `DEFAULT_SHAPES` at the top of `bench/shape.sh`; a `--shapes FILE` of
`type K M [ncols]` lines replaces them (`#` comments, `ncols` defaults to 1):

    q8_0 2048 2048          # what the model actually launches
    q8_0 14336 4096         # the shape the geometry was tuned on
    q2_K 2048 1536          # expert rows, per-expert M at grid.y=1

Keep at least one control per type you A/B: a shape whose geometry the patch does not touch. A run
without a control cannot tell a kernel win from a card that cooled down.
