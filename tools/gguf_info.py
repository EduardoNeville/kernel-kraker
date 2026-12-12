#!/usr/bin/env python3
"""Read a GGUF header (index shard is enough) and report geometry + bytes/token.

The pipeline needs two things before it downloads 30 GB or rents a GPU: does the
file say what we think, and what is the decode roofline on a given card.

    tools/gguf_info.py MODEL-00001-of-00003.gguf [--bw 253]

`--bw` is the card's *measured* streaming bandwidth in GB/s (P40: 253, not the
346 on the spec sheet). Prints JSON.
"""
import json
import struct
import sys

# ggml_type -> (name, block_size, bytes_per_block)
TYPES = {
    0: ("f32", 1, 4), 1: ("f16", 1, 2), 2: ("q4_0", 32, 18), 3: ("q4_1", 32, 20),
    6: ("q5_0", 32, 22), 7: ("q5_1", 32, 24), 8: ("q8_0", 32, 34), 9: ("q8_1", 32, 36),
    10: ("q2_K", 256, 84), 11: ("q3_K", 256, 110), 12: ("q4_K", 256, 144),
    13: ("q5_K", 256, 176), 14: ("q6_K", 256, 210), 15: ("q8_K", 256, 292),
    16: ("iq2_xxs", 256, 66), 17: ("iq2_xs", 256, 74), 18: ("iq3_xxs", 256, 98),
    19: ("iq1_s", 256, 50), 20: ("iq4_nl", 32, 18), 21: ("iq3_s", 256, 110),
    22: ("iq2_s", 256, 82), 23: ("iq4_xs", 256, 136), 24: ("i8", 1, 1),
    25: ("i16", 1, 2), 26: ("i32", 1, 4), 27: ("i64", 1, 8), 28: ("f64", 1, 8),
    29: ("iq1_m", 256, 56), 30: ("bf16", 1, 2), 34: ("tq1_0", 256, 54),
    35: ("tq2_0", 256, 66), 36: ("mxfp4", 32, 17), 37: ("q1_0", 128, 18),
    38: ("q2_0", 64, 18), 39: ("nvfp4", 64, 36),
}

# gguf metadata value types
T_U8, T_I8, T_U16, T_I16, T_U32, T_I32, T_F32, T_BOOL, T_STR, T_ARR, T_U64, T_I64, T_F64 = range(13)
FIXED = {T_U8: "<B", T_I8: "<b", T_U16: "<H", T_I16: "<h", T_U32: "<I", T_I32: "<i",
         T_F32: "<f", T_BOOL: "<?", T_U64: "<Q", T_I64: "<q", T_F64: "<d"}


class R:
    def __init__(self, f):
        self.f = f

    def take(self, n):
        b = self.f.read(n)
        if len(b) != n:
            raise EOFError("short read")
        return b

    def unpack(self, fmt):
        return struct.unpack(fmt, self.take(struct.calcsize(fmt)))[0]

    def string(self):
        return self.take(self.unpack("<Q")).decode("utf-8", "replace")

    def value(self, t):
        if t in FIXED:
            return self.unpack(FIXED[t])
        if t == T_STR:
            return self.string()
        if t == T_ARR:
            et = self.unpack("<I")
            n = self.unpack("<Q")
            return [self.value(et) for _ in range(n)]
        raise ValueError(f"bad type {t}")


def read(path):
    with open(path, "rb") as f:
        r = R(f)
        if r.take(4) != b"GGUF":
            raise SystemExit("not a GGUF file")
        ver = r.unpack("<I")
        if ver not in (2, 3):
            raise SystemExit(f"unsupported GGUF version {ver}")
        n_tensors, n_kv = r.unpack("<Q"), r.unpack("<Q")
        kv = {}
        for _ in range(n_kv):
            k = r.string()
            kv[k] = r.value(r.unpack("<I"))
        tensors = []
        for _ in range(n_tensors):
            name = r.string()
            n_dims = r.unpack("<I")
            dims = [r.unpack("<Q") for _ in range(n_dims)]
            ttype = r.unpack("<I")
            r.unpack("<Q")  # offset
            tensors.append({"name": name, "dims": dims, "type": ttype})
    return kv, tensors


def bytes_of(t):
    name, blk, bpb = TYPES[t["type"]]
    n = 1
    for d in t["dims"]:
        n *= d
    return n // blk * bpb, name


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    bw = 253.0
    for a in sys.argv[1:]:
        if a.startswith("--bw"):
            bw = float(a.split("=")[1]) if "=" in a else float(sys.argv[sys.argv.index(a) + 1])
    if not args:
        raise SystemExit(__doc__)
    # A split GGUF keeps the metadata in shard 1 and (usually) the tensors in the rest, so
    # accept several shards and merge them; one shard alone gives 0 tensors or arch "?".
    kv, tensors = {}, []
    for p in args:
        k, t = read(p)
        kv.update(k)
        tensors += t
    arch = kv.get("general.architecture", "?")

    def g(*names, default=None):
        for n in names:
            for key in (f"{arch}.{n}", n):
                if key in kv:
                    return kv[key]
        return default

    n_layer = g("block_count")
    n_embd = g("embedding_length")
    n_expert = g("expert_count")
    n_expert_used = g("expert_used_count")

    # per-tensor bytes, split into "every token reads this" and "one expert slot"
    total = 0
    always = 0
    expert_stack = 0
    sparse = 0
    by_type = {}
    for t in tensors:
        b, tname = bytes_of(t)
        total += b
        by_type[tname] = by_type.get(tname, 0) + b
        # the PLE / per-layer-embedding table is a 20B-row lookup: a few rows per token, never a
        # full read. Counting it as dense turns a 180 t/s roofline into 21 t/s and hides the truth.
        if "per_layer_token_embd" in t["name"] or "ple_" in t["name"]:
            sparse += b
            continue
        # token_embd is a gather of one row per token, not a matvec over the whole matrix; the
        # output head IS fully read (it produces the logits), so only the input table is excluded.
        if "token_embd" in t["name"] and "output" not in t["name"]:
            sparse += b
            continue
        # an expert tensor is a 3-D stack [.., .., n_expert]
        is_experts = len(t["dims"]) == 3 and n_expert and t["dims"][2] == n_expert
        if is_experts:
            expert_stack += b
        else:
            always += b

    active = always
    if n_expert and n_expert_used:
        active += expert_stack * n_expert_used / n_expert

    out = {
        "path": args,
        "arch": arch,
        "name": kv.get("general.name"),
        "n_tensors": len(tensors),
        "layers": n_layer,
        "embd": n_embd,
        "experts": n_expert,
        "top_k": n_expert_used,
        "context": g("context_length"),
        "total_gb": round(total / 1e9, 3),
        "ple_sparse_gb": round(sparse / 1e9, 3),
        "expert_stack_gb": round(expert_stack / 1e9, 3),
        "dense_gb": round(always / 1e9, 3),
        "active_gb_per_token": round(active / 1e9, 4),
        "types_gb": {k: round(v / 1e9, 3) for k, v in sorted(by_type.items(), key=lambda x: -x[1])},
        "bw_gbs": bw,
        "roofline_tps": round(bw / (active / 1e9), 1) if active else None,
        "note": "active_gb = dense weights + expert stacks x top_k/n_expert; excludes the PLE table and token_embd (gathers)",
    }
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
