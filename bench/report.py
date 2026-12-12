#!/usr/bin/env python3
"""Regenerate the RESULTS.md tables from results/raw/*.jsonl. Stdlib only.

    bench/report.py                  # tables to stdout, every combo in the raw dir
    bench/report.py --write COMBO    # combos/<combo>/RESULTS.md
    bench/report.py --self-test      # synthetic fixtures, asserts, prints the real output

Reads docs/PROTOCOL.md §8 raw lines. Two shapes are accepted because the producer moved:
`arm_order` (protocol document) and `pass`+`order` (what bench/run.sh writes), and lines with
`kind=fingerprint` are fingerprint records, not measurements. Unknown fields are ignored, so a
newer lib.sh never breaks an older report.
"""
import argparse
import importlib.util
import json
import math
import re
import statistics
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
RAW = "results/raw"
KNOWN = {"ts", "combo", "arm", "arm_order", "pass", "order", "engine", "engine_commit",
         "bin_path", "lib_sha", "model", "model_shards", "model_sha", "model_bytes", "quant",
         "depth", "pp", "tg", "tps_pp", "tps_tg", "hot", "temp_start", "temp_end",
         "clocks_sm_start", "clocks_sm_end", "argv", "notes", "kind", "when"}


def num(v, cast=float):
    """Finite number or None. NaN/Inf and junk strings are not measurements."""
    try:
        x = cast(v)
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) else None


def f2(x):
    return "-" if x is None else "%.2f" % x


def table(headers, rows):
    rows = [["-" if c is None else str(c) for c in r] for r in rows]
    w = [max([len(h)] + [len(r[i]) for r in rows]) for i, h in enumerate(headers)]
    line = lambda cs: "  ".join(c.ljust(w[i]) for i, c in enumerate(cs)).rstrip()
    return [line(headers), line(["-" * n for n in w])] + [line(r) for r in rows]


def matrix_rows(root):
    """matrix.yaml, parsed by tools/matrix.py's loader: one YAML subset in the repo."""
    src = REPO / "tools" / "matrix.py"
    if not src.is_file() or not (root / "matrix.yaml").is_file():
        return []
    spec = importlib.util.spec_from_file_location("kraker_matrix", src)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.load(str(root / "matrix.yaml"))


def protocol_id(root):
    """matrix.yaml's meta.protocol, or the default when the file is absent."""
    p = root / "matrix.yaml"
    if p.is_file():
        m = re.search(r"(?m)^  protocol:\s*(\S+)", p.read_text(errors="replace"))
        if m:
            return m.group(1).strip("'\"")
    return "docs/PROTOCOL.md"


def load_rows(root):
    rows, bad, files = [], 0, []
    for path in sorted((root / RAW).glob("*.jsonl")):
        files.append(path.relative_to(root).as_posix())
        for line in path.read_text(errors="replace").splitlines():
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except ValueError:
                bad += 1
                continue
            if isinstance(row, dict) and row.get("combo"):
                row["_file"] = path.relative_to(root).as_posix()
                rows.append(row)
            else:
                bad += 1
    return rows, bad, files


def summarize(root=REPO):
    rows, bad, files = load_rows(root)
    matrix = {c.get("id"): c for c in matrix_rows(root) if c.get("id")}
    data = {"files": files, "bad": bad, "combos": {}}
    for combo in sorted({r["combo"] for r in rows}):
        cr = sorted((r for r in rows if r["combo"] == combo),
                    key=lambda r: str(r.get("ts", "")))  # stable: file order within one ts
        groups, warnings, skipped = {}, [], 0
        for r in cr:
            if r.get("kind"):  # fingerprint record, not a measurement
                continue
            tps = num(r.get("tps_tg"))
            if tps is None:
                skipped += 1 if r.get("tps_tg") is not None else 0
                continue
            arm = str(r.get("arm") or "?")
            d = num(r.get("depth", 0), int)
            g = groups.setdefault((arm, 0 if d is None else d),
                                  {"vals": [], "hot": False, "rank": [], "reps": 0})
            g["hot"] = g["hot"] or bool(r.get("hot"))
            g["vals"].append(tps)
            # one ledger line can carry -r N reps; n must count measurements, not lines
            # (PROTOCOL §3 asks for >=3 reps, and a single -r 3 line satisfies it)
            g["reps"] += int(num(r.get("reps")) or 1)
            rank = num(r.get("arm_order")) or num(r.get("pass"))
            if rank is not None:
                g["rank"].append(rank)
        arms = sorted({a for a, _ in groups},
                      key=lambda a: (statistics.median(
                          next(g["rank"] for (x, _), g in groups.items() if x == a) or [99]), a))
        letter = {a: chr(65 + i) for i, a in enumerate(arms)}
        for g in groups.values():
            v = g["vals"]
            g["n"], g["median"] = g["reps"] or len(v), statistics.median(v)
            g["min"], g["max"] = min(v), max(v)
        depths = sorted({d for _, d in groups})
        seq = {}
        for d in depths:
            seq[d] = ",".join(letter[r["arm"]] for r in cr
                              if not r.get("kind") and num(r.get("tps_tg")) is not None
                              and (0 if num(r.get("depth", 0), int) is None
                                   else num(r.get("depth", 0), int)) == d)
        ab = {}
        if len(arms) >= 2:
            A, B = arms[0], arms[1]
            for d in depths:
                ga, gb = groups.get((A, d)), groups.get((B, d))
                if ga and gb and ga["median"] and gb["median"]:
                    ab[d] = (A, B, gb["median"] / ga["median"])
        for arm in arms:
            n = sum(g["n"] for (a, _), g in groups.items() if a == arm)
            if n < 3:
                warnings.append("arm %s has %d sample(s) (<3): PROTOCOL §3 requires >=3 "
                                "interleaved reps before any claim under 5%%" % (arm, n))
        hot = sum(1 for r in cr if r.get("hot"))
        if hot:
            warnings.append("%d run(s) labelled hot (ended above 60 C): not used for claims "
                            "- PROTOCOL §2" % hot)
        if skipped:
            warnings.append("%d run(s) excluded: tps_tg is NaN/Inf, not a measurement" % skipped)
        if len(arms) == 1:
            warnings.append("one arm only (%s): absolute numbers, no A/B ratio" % arms[0])
        elif len(arms) > 2:
            warnings.append("%d arms: ratio shown for the two with the lowest pass order" % len(arms))
        fps = [r for r in cr if r.get("kind") == "fingerprint"] or cr
        data["combos"][combo] = {
            "files": sorted({r["_file"] for r in cr}), "rows": cr, "arms": arms,
            "groups": groups, "depths": depths, "seq": seq, "ab": ab, "warnings": warnings,
            "roofline": num((matrix.get(combo) or {}).get("roofline_tps")),
            "newest": max(fps, key=lambda r: str(r.get("ts", ""))),
        }
    return data


def fingerprint(row):
    """The whole raw record: PROTOCOL §1 wants all of it, and unknown fields pass through."""
    keep = {k: v for k, v in row.items() if not k.startswith("_") and k != "notes"}
    return json.dumps(keep, sort_keys=True)


def render(data, only=None, md=False):
    out = []
    if data["bad"]:
        out.append("note: %d unusable raw line(s) skipped" % data["bad"])
    if not data["files"]:
        out.append("no JSONL under %s/ - run stage 2 first (docs/HARNESS.md)" % RAW)
    for combo, c in data["combos"].items():
        if only and combo != only:
            continue
        if not c["groups"]:
            out += ["", ("## %s" if md else "== %s") % combo,
                    "results exist but no usable tps_tg measurement yet "
                    "(fingerprint-only or prefill-only session)"]
            out += ["WARN " + w for w in c["warnings"]]
            continue
        out += ["", ("## %s" if md else "== %s") % combo,
                "%d run(s) from %s" % (len(c["rows"]), ", ".join(c["files"])), ""]
        out += table(["arm", "depth", "median tps_tg", "min", "max", "n", "hot"],
                     [[a, d, f2(g["median"]), f2(g["min"]), f2(g["max"]), g["n"],
                       "hot" if g["hot"] else "-"]
                      for (a, d), g in sorted(c["groups"].items(),
                                              key=lambda kv: (c["arms"].index(kv[0][0]), kv[0][1]))])
        if c["ab"]:
            A, B = c["arms"][0], c["arms"][1]
            out += ["", "A/B  A=%s  B=%s  (ratio > 1 means B faster)" % (A, B)]
            out += table(["depth", "order (observed)", "A median", "B median", "B/A"],
                         [[d, c["seq"][d], f2(c["groups"][(A, d)]["median"]),
                           f2(c["groups"][(B, d)]["median"]), "%.3f" % r]
                          for d, (_, _, r) in sorted(c["ab"].items())])
        out.append("")
        if c["roofline"]:
            rows = []
            for a in c["arms"]:
                g = c["groups"].get((a, 0))
                if not g:
                    continue
                eff = 100.0 * g["median"] / c["roofline"]
                verdict = ("engine at the card's limit" if eff >= 85 else
                           "headroom, patch library" if eff >= 60 else
                           "structural: config before kernels")
                rows.append([a, f2(g["median"]), f2(c["roofline"]), "%.1f%%" % eff, verdict])
            if rows:
                out.append("efficiency vs roofline (depth 0 decode, matrix.yaml roofline_tps=%s)"
                           % f2(c["roofline"]))
                out += table(["arm", "median tps_tg", "roofline tps", "% of roofline", "verdict"],
                             rows)
            else:
                out.append("no depth-0 decode run: the roofline is a depth-0 number, "
                           "efficiency not quotable (PROTOCOL §5)")
        else:
            out.append("no roofline_tps for %s in matrix.yaml: stage 1 incomplete, "
                       "efficiency not quotable (PROTOCOL §5)" % combo)
        out += ["WARN " + w for w in c["warnings"]]
    return "\n".join(out).strip("\n")


def write_combo(root, data, combo, out):
    c = data["combos"][combo]
    head = ["# RESULTS - %s" % combo, "",
            "protocol: %s" % protocol_id(root),
            "card fingerprint, newest raw run (%s): %s"
            % (c["newest"].get("ts", "?"), fingerprint(c["newest"])),
            "generated from results/raw/ only - do not edit by hand", ""]
    out.write_text("\n".join(head) + "\n" + render(data, only=combo, md=True) + "\n")


def self_test():
    """Fixture 1: the protocol schema (arm_order), 6 lines, 2 arms x 3, one hot.
    Fixture 2: what bench/run.sh actually writes (pass + order + a fingerprint line)."""
    fails = []

    def chk(cond, msg):
        print(("ok   " if cond else "FAIL ") + msg)
        if not cond:
            fails.append(msg)

    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        (root / RAW).mkdir(parents=True)
        lines = [
            {"ts": "2026-12-12T10:00:00", "combo": "synth", "arm": "A", "arm_order": 1, "depth": 0,
             "tps_tg": 30.0, "hot": False, "notes": ""},
            {"ts": "2026-12-12T10:05:00", "combo": "synth", "arm": "B", "arm_order": 2, "depth": 0,
             "tps_tg": 36.0, "hot": False},
            {"ts": "2026-12-12T10:10:00", "combo": "synth", "arm": "A", "arm_order": 1, "depth": 0,
             "tps_tg": 34.0, "hot": False},
            {"ts": "2026-12-12T10:15:00", "combo": "synth", "arm": "B", "arm_order": 2, "depth": 0,
             "tps_tg": 40.0, "hot": True},
            {"ts": "2026-12-12T10:20:00", "combo": "synth", "arm": "B", "arm_order": 2, "depth": 0,
             "tps_tg": 38.0, "hot": False},
            {"ts": "2026-12-12T10:25:00", "combo": "synth", "arm": "A", "arm_order": 1, "depth": 0,
             "tps_tg": 32.0, "hot": False, "gpu": "Tesla P40"},
        ]
        (root / RAW / "synth.jsonl").write_text("\n".join(json.dumps(x) for x in lines) + "\n")
        (root / "matrix.yaml").write_text(
            "combos:\n  - id: synth\n    model: synth\n    roofline_tps: 80\n")

        data = summarize(root)
        text = render(data)
        print(text)
        c = data["combos"]["synth"]
        chk(c["groups"][("A", 0)]["median"] == 32.0, "A median == 32.0")
        chk(c["groups"][("B", 0)]["median"] == 38.0, "B median == 38.0 (the 40.0 hot run is kept)")
        chk(c["groups"][("A", 0)]["n"] == 3 and c["groups"][("B", 0)]["n"] == 3, "n == 3 per arm")
        chk(abs(c["ab"][0][2] - 1.1875) < 1e-9, "B/A ratio == 1.1875 (38/32)")
        chk(c["seq"][0] == "A,B,A,B,B,A", "observed order shown as A,B,A,B,B,A")
        chk(c["groups"][("B", 0)]["hot"], "hot flag reaches the B row")
        chk(any("labelled hot" in w for w in c["warnings"]), "hot warning emitted")
        chk(not any("<3" in w for w in c["warnings"]), "no <3 samples warning at 3 runs per arm")
        chk(abs(100.0 * 38.0 / 80.0 - 47.5) < 1e-9 and "47.5%" in text,
            "efficiency 38/80 == 47.5% (roofline_tps read from matrix.yaml)")
        out = root / "combos" / "synth" / "RESULTS.md"
        out.parent.mkdir(parents=True)
        write_combo(root, data, "synth", out)
        md = out.read_text()
        chk("generated from results/raw/ only" in md and "results/raw/synth.jsonl" in md,
            "RESULTS.md header states the raw-only provenance")
        chk('"gpu": "Tesla P40"' in md, "unknown raw field tolerated and kept in the fingerprint")

        # bench/run.sh shape: pass instead of arm_order, 'order' plan, kind=fingerprint lines
        sh = [
            {"ts": "2026-12-12T11:00:00", "combo": "synth", "arm": "stock", "pass": 1,
             "order": "A,B,B,A", "kind": "fingerprint", "when": "start", "engine": "llama.cpp",
             "engine_commit": "8f2c1a3", "hot": False},
            {"ts": "2026-12-12T11:00:01", "combo": "synth", "arm": "stock", "pass": 1,
             "order": "A,B,B,A", "engine": "llama.cpp", "depth": 0, "tps_tg": 40.0, "hot": False},
            {"ts": "2026-12-12T11:00:02", "combo": "synth", "arm": "partner", "pass": 2,
             "order": "A,B,B,A", "engine": "llama.cpp", "depth": 0, "tps_tg": 44.0, "hot": False},
            {"ts": "2026-12-12T11:00:03", "combo": "synth", "arm": "partner", "pass": 2,
             "order": "A,B,B,A", "engine": "llama.cpp", "depth": 0, "tps_tg": 44.0, "hot": False},
            {"ts": "2026-12-12T11:00:04", "combo": "synth", "arm": "stock", "pass": 1,
             "order": "A,B,B,A", "engine": "llama.cpp", "depth": 0, "tps_tg": 40.0, "hot": False},
        ]
        (root / RAW / "synth.jsonl").write_text("\n".join(json.dumps(x) for x in sh) + "\n")
        d2 = summarize(root)
        t2 = render(d2)
        c2 = d2["combos"]["synth"]
        print("\n" + t2)
        chk(c2["groups"][("stock", 0)]["n"] == 2,
            "run.sh shape: fingerprint line is not counted as a measurement")
        chk(c2["seq"][0] == "A,B,B,A", "run.sh shape: observed order A,B,B,A")
        chk(abs(c2["ab"][0][2] - 1.1) < 1e-9, "run.sh shape: B/A == 1.100 (44/40)")
        chk(any("<3" in w for w in c2["warnings"]), "run.sh shape: 2 samples triggers the <3 warning")
    print("")
    print("self-test: %s" % ("PASS" if not fails else "FAIL (%d)" % len(fails)))
    return 1 if fails else 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--write", metavar="COMBO", help="write combos/<COMBO>/RESULTS.md")
    ap.add_argument("--self-test", action="store_true", help="synthetic fixture with asserts")
    ap.add_argument("--root", default=str(REPO), help="repo root (default: this checkout)")
    args = ap.parse_args(argv)
    if args.self_test:
        return self_test()
    root = Path(args.root)
    data = summarize(root)
    if args.write:
        if args.write not in data["combos"]:
            print("no raw runs for combo %r under %s/" % (args.write, root / RAW), file=sys.stderr)
            return 2
        out = root / "combos" / args.write / "RESULTS.md"
        out.parent.mkdir(parents=True, exist_ok=True)
        write_combo(root, data, args.write, out)
        print(str(out))
        return 0
    print(render(data))
    return 0


if __name__ == "__main__":
    sys.exit(main())
