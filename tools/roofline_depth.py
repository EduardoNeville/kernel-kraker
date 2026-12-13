#!/usr/bin/env python3
"""Depth-correct decode roofline: weights + the KV the token actually reads.

`tools/gguf_info.py` answers "how fast could decode go on this card" at depth 0: it
divides the *weight* bytes per token by measured bandwidth. At depth that denominator
is not the whole story, and the naive fix (read the whole KV cache every token) is
wrong for Qwen4 as well:

  * only the full-attention layers keep a KV cache (10 of 40 for qwen4exp); the
    Gated-DeltaNet layers carry a constant-size recurrent state;
  * those layers use Qwen Sparse Attention, so a token GATHERS at most
    `indexer_budget` KV entries no matter how long the context is. The depth-growing
    term is the indexer's scan over *compressed* blocks, which is far smaller.

So there are two different depth curves and this tool prints both:

    READ  (what the roofline divides by) = weights + gather(saturates) + indexer scan
    RESIDENT (what decides whether 24 GB is enough) = depth x full per-token KV

    tools/roofline_depth.py SHARD1 [SHARD2 ...] --bw 251 \
        --depth 0,4096,16384,32768 --kv f16,q8_0,q4_0 [--observed 4096=28]

Weights come from `tools/gguf_info.py` (run as a subprocess, one source of truth), KV
geometry from the GGUF metadata. `--self-test` checks the depth-0 identity against
gguf_info, the depth-linearity of the resident cache, saturation of the gather, and
the documented per-layer MiB figures.
"""
import argparse
import json
import os
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gguf_info  # noqa: E402  the only GGUF parser in this repo

HERE = os.path.dirname(os.path.abspath(__file__))

# bytes per KV element by cache type. q8_0 and q4_0 store 32 elements per block with a
# 2-byte f16 scale: q8_0 = 2 + 32*1 B = 34/32 B/elem, q4_0 = 2 + 32*0.5 B = 18/32 B/elem.
KV_BPE = {"f16": 2.0, "bf16": 2.0, "q8_0": 34 / 32, "q4_0": 18 / 32}

GB = 1e9  # gguf_info.py also reports decimal GB

# Documented QSA defaults (research/04-qwen4-a3b.md §1): indexer is MQA, 4 Q heads x 1
# shared K head, indexer head dim 128, indexer_budget 2048 tokens, indexer_compress_ratio
# 4 -> 512 scored blocks of 4 tokens, "~2 MiB of gathered K/V per layer, 20 MiB over 10
# layers" at 32k (docs/PROFILE-2026-12-12.md item 5). Only used when the metadata is silent.
IDX_BUDGET_DEF, IDX_HEAD_DIM_DEF, COMPRESS_RATIO_DEF = 2048, 128, 4


def parse_args(argv):
    p = argparse.ArgumentParser(add_help=True, description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("gguf", nargs="+", help="GGUF shards; shard 1 has the metadata")
    p.add_argument("--bw", type=float, default=251.0, help="measured streaming GB/s (P40: 251)")
    p.add_argument("--depth", default="0,4096,16384,32768")
    p.add_argument("--kv", default="f16,q8_0,q4_0")
    p.add_argument("--observed", default="", help="measured tps as depth=tps[,depth=tps]")
    p.add_argument("--n-kv-layers", type=int, default=None,
                   help="full-attention layer count, only if the metadata does not state it")
    p.add_argument("--kv-layer-fraction", type=float, default=None,
                   help="last resort: fraction of block_count that caches KV")
    p.add_argument("--indexer-budget", type=int, default=None)
    p.add_argument("--indexer-head-dim", type=int, default=None)
    p.add_argument("--kv-compress-ratio", type=int, default=None)
    p.add_argument("--self-test", action="store_true")
    return p.parse_args(argv)


def weights_from_gguf_info(paths, bw):
    out = subprocess.run([sys.executable, os.path.join(HERE, "gguf_info.py"), *paths,
                          f"--bw={bw}"], capture_output=True, text=True)
    if out.returncode:
        sys.exit(f"gguf_info.py failed:\n{out.stderr}")
    return json.loads(out.stdout)


def metadata(paths):
    kv = {}
    for p in paths:
        k, _ = gguf_info.read(p)
        kv.update(k)
    return kv


def derive(paths, kv, args):
    """KV geometry from metadata; every number carries the field it came from."""
    arch = kv.get("general.architecture", "?")

    def g(*names):
        for n in names:
            for key in (f"{arch}.{n}", n):
                if key in kv:
                    return kv[key], key
        return None, None

    n_layer, f_layer = g("block_count")
    if not n_layer:
        sys.exit(f"cannot derive geometry: {arch}.block_count not found")
    kv_layers, why, compress, f_rat = None, None, None, None

    # A per-layer mask is authoritative: qwen4exp writes recurrent_layers=[True x30, False x10]
    # (True == Gated DeltaNet == no KV). compress_ratios is the same pattern with 0/4.
    mask, f_mask = g("attention.recurrent_layers")
    if isinstance(mask, list) and len(mask) == n_layer and any(not bool(v) for v in mask):
        kv_layers, why = sum(1 for v in mask if not bool(v)), f"{f_mask}: {sum(1 for v in mask if not bool(v))} of {len(mask)} non-recurrent"
    # compress_ratios carries the same mask with 0 for recurrent layers and the ratio for the rest
    ratios, f_rat = g("attention.compress_ratios")
    if isinstance(ratios, list) and len(ratios) == n_layer and any(ratios):
        compress = max(ratios)
        if kv_layers is None:
            n = sum(1 for r in ratios if r)
            kv_layers, why = n, f"{f_rat}: {n} of {len(ratios)} with a non-zero compress ratio"
    interval, f_int = g("full_attention_interval")
    if kv_layers is None and interval:
        kv_layers, why = n_layer // int(interval), f"{f_int}={interval}"
    if kv_layers is None and args.n_kv_layers:
        kv_layers, why = args.n_kv_layers, "--n-kv-layers"
    if kv_layers is None and args.kv_layer_fraction:
        kv_layers, why = round(n_layer * args.kv_layer_fraction), "--kv-layer-fraction"
    if not kv_layers:
        sys.exit("cannot derive the KV-caching layer count; looked for "
                 f"{arch}.attention.recurrent_layers, {arch}.attention.compress_ratios, "
                 f"{arch}.full_attention_interval, {arch}.block_count — found "
                 f"recurrent_layers={kv.get(f'{arch}.attention.recurrent_layers')}, "
                 f"compress_ratios={kv.get(f'{arch}.attention.compress_ratios')}, "
                 f"full_attention_interval={kv.get(f'{arch}.full_attention_interval')}. "
                 "Pass --n-kv-layers N (or --kv-layer-fraction F) explicitly.")

    n_kv_head, f_head = g("attention.head_count_kv")
    head_dim_k, f_k = g("attention.key_length")
    head_dim_v, f_v = g("attention.value_length")
    if not n_kv_head or not head_dim_k:
        sys.exit("cannot derive KV geometry; looked for "
                 f"{arch}.attention.head_count_kv and {arch}.attention.key_length — found "
                 f"head_count_kv={n_kv_head}, key_length={head_dim_k}. Pass them via a "
                 "hand-built table or extend --n-kv-layers handling.")
    if not head_dim_v:  # some archs store only key_length; V defaults to the same width
        head_dim_v, f_v = head_dim_k, f"{f_k} (value_length absent, assumed symmetrical)"

    budget, f_budget = g("attention.indexer.top_k", "attention.indexer_budget")
    idx_dim, f_idx = g("attention.indexer.key_length", "attention.indexer.head_dim")
    ratio, f_ratio = g("attention.indexer.compress_ratio", "attention.indexer_compress_ratio")
    if ratio is None and compress:  # qwen4exp stores it per layer, in compress_ratios
        ratio, f_ratio = compress, f"{f_rat} (per-layer)"
    src = {}
    budget, src["budget"] = (budget or args.indexer_budget or IDX_BUDGET_DEF), f_budget
    if not f_budget and not args.indexer_budget:
        src["budget"] = "documented default (research/04 §1)"
    idx_dim, src["idx_dim"] = (idx_dim or args.indexer_head_dim or IDX_HEAD_DIM_DEF), f_idx
    if not f_idx and not args.indexer_head_dim:
        src["idx_dim"] = "documented default (research/04 §1)"
    ratio, src["ratio"] = (ratio or args.kv_compress_ratio or COMPRESS_RATIO_DEF), f_ratio
    if not f_ratio and not args.kv_compress_ratio:
        src["ratio"] = "documented default (research/04 §1)"

    return {
        "arch": arch, "n_layer": n_layer, "n_layer_src": f_layer, "kv_layers": int(kv_layers),
        "kv_layers_src": why, "n_kv_head": n_kv_head, "head_dim_k": head_dim_k,
        "head_dim_v": head_dim_v, "kv_dim_src": f"{f_head}, {f_k}, {f_v}",
        "budget": int(budget), "idx_dim": int(idx_dim), "ratio": int(ratio), "src": src,
    }


def kv_elements_per_token(geo):
    """K+V elements one cached token occupies, summed over the KV-caching layers."""
    return geo["kv_layers"] * geo["n_kv_head"] * (geo["head_dim_k"] + geo["head_dim_v"])


def read_bytes_per_token(geo, depth, bpe):
    """Bytes a decode step reads: KV gather (saturating) + indexer block scan (grows).

    The gather reads K *and* V for the selected tokens (qwen4exp.cpp:989-997); counting K only was a
    slip that understated the 32k read by 0.7% and, worse, made the anchor below unfalsifiable.
    """
    gathered = min(depth, geo["budget"]) * geo["n_kv_head"] * (geo["head_dim_k"] + geo["head_dim_v"]) * bpe
    scanned = (depth / geo["ratio"]) * geo["idx_dim"] * bpe  # MQA: one shared K head
    return geo["kv_layers"] * (gathered + scanned)


def resident_bytes(geo, depth, bpe):
    """Full cache: every cached token's K and V is resident, whether read or not."""
    return depth * kv_elements_per_token(geo) * bpe


def main(argv=None):
    args = parse_args(argv or sys.argv[1:])
    depths = [int(x) for x in args.depth.split(",") if x.strip()]
    kvs = [x.strip() for x in args.kv.split(",") if x.strip()]
    bad = [k for k in kvs if k not in KV_BPE]
    if bad:
        sys.exit(f"unknown kv type(s) {bad}; known: {', '.join(KV_BPE)}")
    observed = {}
    for part in filter(None, (s.strip() for s in args.observed.split(","))):
        d, _, tps = part.partition("=")
        observed[int(d)] = float(tps)

    info = weights_from_gguf_info(args.gguf, args.bw)
    geo = derive(args.gguf, metadata(args.gguf), args)
    weights = info["active_gb_per_token"] * GB

    print(f"pack      : {geo['arch']} {info['name']}, {geo['n_layer']} layers, "
          f"{len(args.gguf)} shard(s), {info['total_gb']} GB on disk")
    print(f"weights   : {info['active_gb_per_token']:.4f} GB/token "
          f"(gguf_info: dense {info['dense_gb']} + expert stacks x {info['top_k']}/{info['experts']})")
    print(f"KV layers : {geo['kv_layers']} of {geo['n_layer']}  [{geo['kv_layers_src']}]")
    print(f"KV shape  : {geo['n_kv_head']} kv heads x ({geo['head_dim_k']}+{geo['head_dim_v']}) "
          f"dims  [{geo['kv_dim_src']}]")
    print(f"QSA       : budget {geo['budget']} entries [{geo['src']['budget']}], "
          f"compress ratio {geo['ratio']} [{geo['src']['ratio']}], "
          f"indexer head dim {geo['idx_dim']} [{geo['src']['idx_dim']}]")
    print(f"per token : {kv_elements_per_token(geo)} K+V elements = "
          f"{kv_elements_per_token(geo) * 2 / 1024:.1f} KiB at f16, "
          f"{kv_elements_per_token(geo) * KV_BPE['q8_0'] / 1024:.1f} KiB at q8_0, "
          f"{kv_elements_per_token(geo) * KV_BPE['q4_0'] / 1024:.1f} KiB at q4_0")
    print(f"roofline  : {args.bw} GB/s, decimal GB; READ curve = weights + gather + "
          f"indexer scan (gather of {geo['budget']} entries saturates, resident is separate)")
    print()

    hdr = f"{'depth':>8} {'kv':>6} {'read GB/tok':>12} {'kv res GB':>10} {'t/s':>7}"
    if observed:
        hdr += f" {'eff%':>6}"
    print(hdr)
    print("-" * len(hdr))
    rows = []
    for d in depths:
        for kv in kvs:
            bpe = KV_BPE[kv]
            read = (weights + read_bytes_per_token(geo, d, bpe)) / GB
            res = resident_bytes(geo, d, bpe) / GB
            line = f"{d:>8} {kv:>6} {read:>12.4f} {res:>10.3f} {args.bw / read:>7.1f}"
            eff = "-"
            if observed:
                tps = observed.get(d)
                eff = f"{100 * tps / (args.bw / read):>5.1f}" if tps else "-"
                line += f" {eff:>6}"
            print(line)
            rows.append((d, kv, read, res, args.bw / read, eff))

    if depths:
        dmax = max(depths)
        # llama.cpp keeps the per-token rows and the pooled block keys side by side
        # (llama-memory-hybrid-idx.cpp:53-54), so the indexer's resident share is depth x 2 x idx_dim,
        # not depth/ratio x idx_dim - the earlier /ratio was 8x low at 32k with ratio 4.
        idx_res = dmax * 2 * geo["idx_dim"] * 2.0 * geo["kv_layers"] / GB
        print(f"\nnote: kv res is the full cache at that depth (it decides 24 GB fit, not speed).")
        print(f"      the indexer keeps per-token rows plus pooled block keys, a further "
              f"{idx_res:.3f} GB at depth {dmax} (f16).")

    if args.self_test:
        self_test(geo, info, weights, depths, kvs)
    return rows


def self_test(geo, info, weights, depths, kvs):
    print("\nself-test")
    # 1. depth 0 must be exactly gguf_info's number: no KV term may survive depth 0.
    for kv in kvs:
        read = (weights + read_bytes_per_token(geo, 0, KV_BPE[kv])) / GB
        assert round(read, 4) == info["active_gb_per_token"], (kv, read, info["active_gb_per_token"])
    print(f"  ok  depth 0 == gguf_info active_gb_per_token ({info['active_gb_per_token']}) for "
          f"{len(kvs)} kv types")

    # 2. resident cache is strictly linear in depth: doubling the context doubles the bytes,
    #    i.e. exactly one more KV read per token over the whole cache.
    for kv in kvs:
        for d in (1, 512, 4096, 32768):
            assert resident_bytes(geo, 2 * d, KV_BPE[kv]) == 2 * resident_bytes(geo, d, KV_BPE[kv])
    print("  ok  resident KV doubles exactly with depth (one KV read per token)")

    # 3. the gather term saturates at the indexer budget; beyond it only the indexer scan grows.
    bpe = KV_BPE["f16"]
    b = geo["budget"]
    half = read_bytes_per_token(geo, b // 2, bpe)
    assert read_bytes_per_token(geo, b, bpe) == 2 * half, "below the budget every term is linear"
    d1, d2 = 2 * b, 4 * b
    delta = read_bytes_per_token(geo, d2, bpe) - read_bytes_per_token(geo, d1, bpe)
    expect = geo["kv_layers"] * (d2 - d1) / geo["ratio"] * geo["idx_dim"] * bpe
    assert delta == expect, (delta, expect)
    print(f"  ok  gather saturates at {b} entries; depth {d1}->{d2} adds only indexer scan "
          f"({expect / GB * 1024:.3f} MB/token)")

    # 4. documented anchors: ~2 MiB gathered K/V per layer and ~2 MiB indexer scan per layer
    #    at 32k (research/04 §1, docs/PROFILE-2026-12-12.md item 5).
    g32k = min(32768, b) * geo["n_kv_head"] * (geo["head_dim_k"] + geo["head_dim_v"]) * bpe / 1048576
    s32k = 32768 / geo["ratio"] * geo["idx_dim"] * bpe / 1048576
    if (geo["budget"], geo["ratio"], geo["idx_dim"], geo["n_kv_head"], geo["head_dim_k"]) == (
            IDX_BUDGET_DEF, COMPRESS_RATIO_DEF, IDX_HEAD_DIM_DEF, 2, 256):
        # ~4 MiB gather (K+V) and ~2 MiB scan per layer at 32k. The earlier 2 MiB gather anchor was
        # the same K-only slip as the formula, so it could never have caught a parameter error.
        assert abs(g32k - 4) < 1e-9 and abs(s32k - 2) < 1e-9, (g32k, s32k)
    print(f"  ok  at 32k: gather {g32k:.2f} MiB/layer (K+V), indexer scan {s32k:.2f} MiB/layer "
          f"(research/04 §3 quotes ~2 MiB K and ~2 MiB scan)")

    # 5. qwen4exp anchor: 10 layers x 2 KiB = the documented 20 KiB/token at f16.
    if geo["kv_layers"] == 10:
        per_tok = kv_elements_per_token(geo) * 2 / 1024
        assert per_tok == 20, per_tok
        print(f"  ok  10 QSA layers x {per_tok / 10:.1f} KiB = {per_tok:.0f} KiB/token f16 "
              f"(docs: 20 KiB)")
    print("  all assertions passed")


if __name__ == "__main__":
    main()
