#!/usr/bin/env python3
"""Render BENCHMARKS.md - the front page - from results/raw/*.jsonl. Stdlib only.

    bench/publish.py              # to stdout
    bench/publish.py --write      # BENCHMARKS.md
    bench/publish.py --check      # exit 1 if BENCHMARKS.md is not what the ledger renders
    bench/publish.py --self-test  # synthetic ledger, asserts, prints the real output

Every table, date and provenance line is computed here; the prose lives in this file's templates.
`results/raw/abandoned/` is deliberately outside the glob: those runs are kept as evidence and
must never be aggregated (results/raw/abandoned/README.md).

The JSONL field handling is bench/report.py's, imported here so the two views cannot drift.
"""
import argparse
import datetime
import difflib
import importlib.util
import json
import re
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
RAW = "results/raw"
HOWTO = (
    "These numbers are **one card on one box**. The card, driver, engine commit, quant and flags "
    "are part of every row (see provenance below), and another card will not reproduce them. This "
    "page is a **longitudinal record** of what that one rig measured over time, **not a "
    "leaderboard**: rows from different sessions are not a comparison (`docs/PROTOCOL.md` §3, "
    "§7). The rig's own resolution is quoted in the header; a difference smaller than that "
    "resolution is a **TIE** (`docs/CALIBRATION.md` §3), not a small win, and absolute t/s from "
    "two sessions is an anecdote."
)


def _report():
    spec = importlib.util.spec_from_file_location("kraker_report", REPO / "bench" / "report.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


R = _report()


def iso(ts):
    m = re.match(r"^(\d{4})(\d{2})(\d{2})T", str(ts or ""))
    return "%s-%s-%s" % m.groups() if m else "-"


def short(sha, n=12):
    return str(sha or "").strip()[:n] or "-"


def uniq(vals):
    out = []
    for v in vals:
        if v not in (None, "", "-") and v not in out:
            out.append(v)
    return out


def md_table(headers, rows):
    cells = [["-" if c is None or c == "" else str(c) for c in r] for r in rows]
    w = [max([len(h)] + [len(r[i]) for r in cells]) for i, h in enumerate(headers)]
    line = lambda cs: "| " + " | ".join(c.ljust(w[i]) for i, c in enumerate(cs)) + " |"
    return [line(headers), "|" + "|".join("-" * (n + 2) for n in w) + "|"] + \
        [line(r) for r in cells]


def kv_of(row):
    """KV type from the sweep arm name (report.py's regex), else the argv -ctk/-ctv flags."""
    m = R.SWEEP_ARM.match(str(row.get("arm") or ""))
    if m:
        return m.group(2)
    argv = str(row.get("argv") or "")
    m = re.search(r"-ctk\s+(\S+)", argv) or re.search(r"-ctv\s+(\S+)", argv)
    return m.group(1) if m else "-"


def measured(rows, arm, depth):
    """The same filter report.py applies to a group: not a fingerprint, numeric tps_tg."""
    return [r for r in rows if not r.get("kind")
            and str(r.get("arm") or "?") == arm
            and (R.num(r.get("depth", 0), int) or 0) == depth
            and R.num(r.get("tps_tg")) is not None]


def cell(ms, g):
    cold = [r.get("pass_cold") for r in ms if r.get("pass_cold") is not None]
    return {
        "kv": kv_of(ms[0]) if ms else "-",
        "hot": "yes" if g["hot"] else "-",
        "cold": "-" if not cold else ("yes" if all(cold) else "NO"),
        "temp": ",".join(str(v) for v in uniq(r.get("temp_start") for r in ms)) or "-",
        "lib": "+".join(short(v) for v in uniq(r.get("lib_sha") for r in ms)) or "-",
    }


def resolution(root):
    """The rig's measured resolution, quoted from CALIBRATION.md so no number is invented here."""
    p = root / "docs" / "CALIBRATION.md"
    if not p.is_file():
        p = REPO / "docs" / "CALIBRATION.md"
    txt = p.read_text(errors="replace") if p.is_file() else ""
    shape = re.search(r"(?m)^\|\s*\*\*resolution, per shape, 100 rounds\*\*\s*\|"
                      r"\s*(.+?)\s*\|\s*$", txt)
    e2e = re.search(r"(?m)^\|\s*end-to-end tg128, same build, two sessions\s*\|"
                    r"\s*(.+?)\s*\|\s*$", txt)
    if not (shape and e2e):
        return "not found in `docs/CALIBRATION.md` - this page will not invent one"
    return ("per shape, 100 rounds %s; end-to-end tg128, same build, two sessions %s"
            % (shape.group(1), e2e.group(1)))


def shard_names(model, n):
    b = Path(str(model or "")).name
    m = re.search(r"-(\d{5})-of-(\d{5})\.gguf$", b)
    if not m or n <= 1:
        return [b] if b else []
    return [b[:m.start()] + "-%05d-of-%s.gguf" % (i + 1, m.group(2)) for i in range(n)]


def provenance(c, spec):
    rows = c["rows"]
    fps = [r for r in rows if r.get("kind") == "fingerprint"] or rows
    model = next((r.get("model") for r in rows if r.get("model")), "")
    shas = next((str(r.get("model_sha") or "").split(",") for r in rows if r.get("model_sha")), [])
    shards = max([R.num(r.get("model_shards"), int) or 1 for r in rows] or [1])
    nbytes = max([R.num(r.get("model_bytes")) or 0 for r in rows] or [0])
    ts = sorted(str(r.get("ts") or "") for r in rows if r.get("ts"))
    nmeas = len([r for r in rows if not r.get("kind") and R.num(r.get("tps_tg")) is not None])
    out = ["- runs: %s .. %s, %d ledger file(s), %d line(s), %d measurement(s)"
           % (iso(ts[0]), iso(ts[-1]), len(c["files"]), len(rows), nmeas),
           "- engine: %s, commit(s) %s"
           % (", ".join(uniq(r.get("engine") for r in rows)) or "-",
              ", ".join(uniq(r.get("engine_commit") for r in rows)) or "-"),
           "- build: libggml-cuda.so sha256 %s"
           % (", ".join(short(v) for v in uniq(r.get("lib_sha") for r in rows)) or "-"),
           "- bin (host path): %s"
           % (", ".join(uniq(r.get("bin_path") for r in rows)) or "-"),
           "- model: %s, %d shard(s), %d bytes (%.2f GiB)"
           % (spec.get("model") or Path(str(model)).name or "-", shards, int(nbytes),
              nbytes / 2 ** 30)]
    if shas:
        for name, sha in zip(shard_names(model, len(shas)), shas):
            out.append("  - %s sha256 %s" % (name, short(sha)))
    else:
        out.append("  - no model_sha in the ledger: shard hashes not recorded")
    out += [
        "- card: %s, driver %s, vram %s MiB"
        % (", ".join(uniq(r.get("gpu") for r in fps)) or "-",
           ", ".join(uniq(r.get("driver") for r in fps)) or "-",
           ", ".join(str(v) for v in uniq(r.get("vram_mib") for r in fps)) or "-"),
        "- host: %s, kernel %s, cpu %s, arch %s"
        % (", ".join(uniq(r.get("host") for r in fps)) or "-",
           ", ".join(uniq(r.get("kernel") for r in fps)) or "-",
           ", ".join(uniq(r.get("cpu") for r in fps)) or "-",
           ", ".join(uniq(r.get("arch") for r in fps)) or "-")]
    return out


def not_here(root, data):
    ab = sorted((root / RAW / "abandoned").glob("*.jsonl"))
    mtp = sorted({a for c in data["combos"].values() for a in c["arms"] if "mtp" in a.lower()})
    cold = [(combo, r) for combo, c in data["combos"].items() for r in c["rows"]
            if r.get("pass_cold") is False]
    prefill = [(combo, r) for combo, c in data["combos"].items() for r in c["rows"]
               if not r.get("kind") and R.num(r.get("tps_tg")) is None
               and r.get("pp")]
    out = ["", "## What is not here", "",
           "- `%s/abandoned/` is outside the glob this page reads: %d ledger file(s) are kept "
           "there as evidence and never aggregated - a run deleted for being inconvenient is a "
           "run that cannot teach anything (see the directory's own README)." % (RAW, len(ab))]
    out += ["  - `%s`" % p.name for p in ab]
    out.append(
        "- MTP arms come from `llama-server`, not `llama-bench`: `llama-bench` has no `--spec-*` "
        "flags (`results/mtp-quality.json`, `results/vs-stock.log`), so an MTP number is never "
        "directly comparable to the rows above."
        + (" In this ledger: %s." % ", ".join(mtp) if mtp
           else " No MTP arm is in this ledger yet."))
    if cold:
        out.append("- `pass_cold=false` - recorded, not rankable (`docs/PROTOCOL.md` §2, "
                   "`docs/CALIBRATION.md` §3): %d ledger line(s)" % len(cold))
        out += ["  - %s: `%s` depth %s, started %s C, %s t/s, %s"
                % (combo, r.get("arm"), r.get("depth"), r.get("temp_start"),
                   R.f2(R.num(r.get("tps_tg"))), r.get("ts"))
                for combo, r in cold]
    else:
        out.append("- `pass_cold=false`: none in this ledger.")
    if prefill:
        out.append("- decode only: %d prefill-only ledger line(s) (`tps_tg` null) have no decode "
                   "median to show, e.g. `%s` `%s` `pp=%s`."
                   % (len(prefill), prefill[0][0], prefill[0][1].get("arm"),
                      prefill[0][1].get("pp")))
    return out


def render(root, data, today):
    spec = {x.get("id"): x for x in R.matrix_rows(root) if x.get("id")}
    nlines = sum(len(c["rows"]) for c in data["combos"].values())
    out = ["# BENCHMARKS", "",
           "<!-- generated by bench/publish.py from %s/*.jsonl; do not edit this file by hand -->"
           % RAW, "",
           "- generated: %s (UTC)" % today,
           "- protocol: `%s`" % R.protocol_id(root),
           "- rig resolution, quoted from `docs/CALIBRATION.md`: %s" % resolution(root),
           "- ledger: %d combo(s), %d line(s) from %d file(s) under `%s/`"
           % (len(data["combos"]), nlines, len(data["files"]), RAW)]
    if data["bad"]:
        out.append("- note: %d unusable raw line(s) skipped" % data["bad"])
    out += ["", "## How to read this", "", HOWTO]
    for combo, c in data["combos"].items():
        s = spec.get(combo) or {}
        nmeas = len([r for r in c["rows"]
                     if not r.get("kind") and R.num(r.get("tps_tg")) is not None])
        ctx = "%s on %s" % (s.get("model") or "-", s.get("card") or "an unrecorded card")
        if s.get("status"):
            ctx += " (matrix.yaml status: %s)" % s["status"]
        out += ["", "## %s" % combo, "",
                "%s; %d measurement(s) in %d ledger file(s)." % (ctx, nmeas, len(c["files"])), ""]
        if not c["groups"]:
            out += ["No usable `tps_tg` measurement yet "
                    "(fingerprint-only or prefill-only session)."]
            continue
        roof = c["roofline"]
        headers = ["arm", "depth", "median t/s", "n", "kv", "hot", "pass_cold", "temp_start",
                   "lib_sha"]
        if roof:
            headers.append("roofline t/s")
        rows = []
        for arm, d in sorted(c["groups"], key=lambda k: (k[1], k[0])):
            g = c["groups"][(arm, d)]
            x = cell(measured(c["rows"], arm, d), g)
            row = [arm, d, R.f2(g["median"]), g["n"], x["kv"], x["hot"], x["cold"], x["temp"],
                   x["lib"]]
            if roof:
                row.append(R.f2(roof) if d == 0 else "-")
            rows.append(row)
        out += md_table(headers, rows) + [""]
        if roof:
            out.append("`roofline t/s` is `matrix.yaml`'s depth-0 decode ceiling (%s t/s); a "
                       "deeper row shows `-` because the depth-0 number does not apply "
                       "(`docs/PROTOCOL.md` §5)." % R.f2(roof))
        else:
            out.append("`matrix.yaml` has no `roofline_tps` for this combo: efficiency is not "
                       "quotable (`docs/PROTOCOL.md` §5).")
        out += ["", "### provenance", ""] + provenance(c, s)
    out += not_here(root, data)
    return "\n".join(out)


def build(root, today=None):
    today = today or datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d")
    return render(root, R.summarize(root), today)


def write(p, text):
    with open(p, "w", encoding="utf-8", newline="\n") as f:
        f.write(text + "\n")


def check(root, text):
    p = root / "BENCHMARKS.md"
    want = text + "\n"
    if not p.is_file():
        print("%s is missing - run bench/publish.py --write" % p, file=sys.stderr)
        return 1
    got = p.read_text(errors="replace")
    if got == want:
        return 0
    print("%s does not match the ledger - run bench/publish.py --write" % p, file=sys.stderr)
    diff = difflib.unified_diff(got.splitlines(), want.splitlines(), "BENCHMARKS.md", "ledger",
                                n=0, lineterm="")
    print("\n".join(list(diff)[:40]), file=sys.stderr)
    return 1


def _fingerprint(ts, combo, model, shards):
    return {"ts": ts, "combo": combo, "arm": "proto", "kind": "fingerprint", "when": "start",
            "engine": "llama.cpp", "engine_commit": "abc1234", "gpu": "Tesla P40",
            "driver": "550.163.01", "vram_mib": 23040, "host": "phalanx",
            "kernel": "6.12.118+deb13-amd64", "cpu": "Xeon E5-2690 0", "arch": "x86_64",
            "lib_sha": "ab" * 32, "model": model, "model_shards": shards,
            "model_sha": ",".join(["cd" * 32] * shards), "model_bytes": 1 << 30,
            "bin_path": "/opt/llama.cpp/build/bin"}


def self_test():
    fails = []

    def chk(cond, msg):
        print(("ok   " if cond else "FAIL ") + msg)
        if not cond:
            fails.append(msg)

    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        (root / RAW / "abandoned").mkdir(parents=True)
        alpha = [_fingerprint("20261201T100000Z", "alpha",
                              "/m/Synth-1B-Q2_K-00001-of-00002.gguf", 2),
                 {"ts": "20261201T100001Z", "combo": "alpha", "arm": "stock", "depth": 0,
                  "tps_tg": 30.0, "reps": 3, "hot": False, "pass_cold": True, "temp_start": 25},
                 {"ts": "20261202T100002Z", "combo": "alpha", "arm": "patched", "depth": 0,
                  "tps_tg": 36.0, "reps": 3, "hot": True, "pass_cold": False, "temp_start": 61}]
        beta = [_fingerprint("20261203T100000Z", "beta", "/m/Synth-2B-Q4_K-00001-of-00001.gguf", 1),
                {"ts": "20261203T100001Z", "combo": "beta", "arm": "fork", "depth": 0,
                 "tps_tg": 12.0, "reps": 3, "hot": False, "pass_cold": True, "temp_start": 24}]
        ghost = [{"ts": "20261204T100000Z", "combo": "alpha", "arm": "ghost", "depth": 0,
                  "tps_tg": 99.0, "reps": 3, "hot": False}]
        for name, rows in (("alpha.jsonl", alpha), ("beta.jsonl", beta),
                           ("abandoned/ghost.jsonl", ghost)):
            (root / RAW / name).write_text("\n".join(json.dumps(r) for r in rows) + "\n")
        (root / "matrix.yaml").write_text(
            "combos:\n"
            "  - id: alpha\n    model: Synth-1B\n    card: Tesla P40 24GB\n    roofline_tps: 80\n"
            "  - id: beta\n    model: Synth-2B\n    card: Tesla P40 24GB\n")

        text = build(root)
        print(text)
        print("")
        chk("## alpha" in text and "## beta" in text, "both combos rendered")
        for arm in ("stock", "patched", "fork"):
            chk(any(l.startswith("| " + arm + " ") for l in text.splitlines()),
                "arm %s has a row" % arm)
        chk(not any(l.startswith("| ghost ") for l in text.splitlines()) and "99.00" not in text,
            "abandoned file's arm and number are not rendered")
        chk(sum(l.startswith("| arm") and "roofline t/s" in l for l in text.splitlines()) == 1,
            "roofline column only under the combo matrix.yaml gives roofline_tps")
        patched = next(l for l in text.splitlines() if l.startswith("| patched"))
        chk(" yes " in patched and " NO " in patched,
            "patched row shows hot=yes and pass_cold=NO")
        chk("abc1234" in text and "550.163.01" in text and "Tesla P40" in text,
            "provenance carries engine commit, driver and card")
        chk("sha256 cdcdcdcdcdcd" in text, "model shard sha256 printed in short form")
        chk("2026-12-01 .. 2026-12-02" in text, "date range of the runs")
        chk("ghost.jsonl" in text and "abandoned" in text,
            "what-is-not-here names the excluded abandoned ledger")
        chk("recorded, not rankable" in text and "`patched`" in text,
            "pass_cold=false line is called out with its arm")
        chk("per shape, 100 rounds" in text and "protocol: `docs/PROTOCOL.md`" in text,
            "resolution quoted from CALIBRATION.md and protocol id from the repo")

        path = root / "BENCHMARKS.md"
        write(path, text)
        first = path.read_bytes()
        text2 = build(root)
        chk(text2 == text, "two renders are byte-identical")
        write(path, text2)
        chk(path.read_bytes() == first, "two writes are byte-identical")
        chk(check(root, text2) == 0, "--check passes against the file just written")
        path.write_text(first.decode() + "stale\n")
        chk(check(root, text2) == 1, "--check exits 1 when the file is stale")
        path.unlink()
        chk(check(root, text2) == 1, "--check exits 1 when the file is missing")
    print("")
    print("self-test: %s" % ("PASS" if not fails else "FAIL (%d)" % len(fails)))
    return 1 if fails else 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--write", action="store_true", help="write BENCHMARKS.md")
    ap.add_argument("--check", action="store_true", help="exit 1 if BENCHMARKS.md is stale")
    ap.add_argument("--self-test", action="store_true", help="synthetic ledger with asserts")
    ap.add_argument("--root", default=str(REPO), help="repo root (default: this checkout)")
    args = ap.parse_args(argv)
    if args.self_test:
        return self_test()
    root = Path(args.root)
    text = build(root)
    if args.write:
        p = root / "BENCHMARKS.md"
        write(p, text)
        print(str(p))
        return 0
    if args.check:
        return check(root, text)
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
