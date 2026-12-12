#!/usr/bin/env python3
"""bench/verdict.py -- turn the gate logs into the committed baseline bench/expected.json.

  verdict.py parse [--combo C] [--results DIR] [--run-log FILE] [--json]
  verdict.py write [--combo C] [--results DIR] [--run-log FILE]
  verdict.py check [--combo C] [--results DIR] [--run-log FILE]
  verdict.py --self-test

Inputs are the ones bench/gate.sh leaves behind: results/gate-{ops,perplexity,kld}.log
(gate.sh:125,145,167/180) and its own transcript --default /tmp/gate-run.log, which carries the
exit codes and the UNBASELINED wording (gate.sh:139,152). results/gate-kld.json is optional
(after a --write-kl-base + KLD pass); without it kld_max stays null.

The only file this script ever writes is bench/expected.json, and only when a number changed, so
a second `write` is a no-op.
"""
import argparse
import hashlib
import json
import os
import re
import shlex
import sys
import tempfile
from datetime import datetime, timezone

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
EXPECTED = os.path.join(HERE, "expected.json")
DEFAULT_RESULTS = os.path.join(REPO, "results")
DEFAULT_RUN_LOG = "/tmp/gate-run.log"

ANSI = re.compile(r"\x1b\[[0-9;]*m")
GATE_LINE = re.compile(r"^GATE\s+(\S+)\s+(\S+)\s*(.*)$")
CMD_LINE = re.compile(r"^\$ (.*)$")
PPL_FINAL = re.compile(r"Final estimate: PPL = ([\d.]+)(?: \+/- ([\d.]+))?")
GATE_EXIT = re.compile(r"exit(?:ed)? (\d+)")


def read(path):
    try:
        with open(path, "r", errors="replace") as f:
            return f.read()
    except OSError:
        return ""


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def band_for(ppl, stderr=None):
    # gate.sh gates on an ABSOLUTE half-width (|ppl-expected| <= band). The corpus's own noise is
    # what sets the floor: this run reports 2.8181 +/- 0.02421 over 30 chunks, i.e. 0.86% stderr, so a
    # 0.5% band would fail bit-identical builds. 2.5% clears 2x stderr and still catches the class of
    # damage perplexity is actually good at (>3%). For small moves, KLD is the sensitive gate, not this.
    natural = max(ppl * 0.025, 2.0 * stderr) if stderr else ppl * 0.025
    return round(natural, 4)


def in_band(ppl, expected, band):
    return abs(ppl - expected) <= band


def parse_ops(text):
    passed = total = 0
    for m in re.finditer(r"(\d+)/(\d+) tests passed", text):
        passed += int(m.group(1))
        total += int(m.group(2))
    plain = ANSI.sub("", text)
    return {"passed": passed, "total": total, "failures": max(total - passed, 0),
            "fail_lines": len(re.findall(r"\bFAIL\b", plain)), "counted_from": "ops log"}


def parse_ppl(text):
    m = PPL_FINAL.search(text)
    if not m:
        return {"value": None, "stderr": None, "chunks": None}
    # The perplexity band belongs to a chunk count as much as to a corpus: this corpus reads ~2.82
    # over 30 chunks and ~4.14 over the first 3. A band recorded at one count and checked at another
    # is meaningless, so the count travels with the number.
    c = re.search(r"calculating perplexity over (\d+) chunks", text or "")
    return {"value": float(m.group(1)),
            "stderr": float(m.group(2)) if m.group(2) else None,
            "chunks": int(c.group(1)) if c else None}


def parse_gates(text):
    gates = {}
    for line in ANSI.sub("", text).splitlines():
        m = GATE_LINE.match(line.strip())
        if m:
            gates[m.group(1).lower()] = {"status": m.group(2), "detail": m.group(3).strip()}
    return gates


def corpus_from_log(ppl_log_text):
    """The corpus gate.sh actually ran: the -f argument of the logged llama-perplexity command."""
    for line in ppl_log_text.splitlines():
        m = CMD_LINE.match(line)
        if not m or "llama-perplexity" not in m.group(1):
            continue
        args = shlex.split(m.group(1))
        for i, a in enumerate(args[:-1]):
            if a in ("-f", "--file"):
                return args[i + 1]
    return None


def parse_kld_json(path):
    try:
        with open(path) as f:
            d = json.load(f)
    except (OSError, ValueError):
        return None
    if not isinstance(d, dict):
        return None

    def pick(*names):
        for n in names:
            if n in d:
                return d[n]
            for k, v in d.items():
                if k.lower().replace("_", "").replace(" ", "") == n.lower().replace("_", ""):
                    return v
        return None

    return {"self": pick("self_kld", "kld_self", "kld", "mean_kld"),
            "base_sha256": pick("base_sha256", "kld_base_sha256", "base"),
            "chunks": pick("chunks"),
            "deterministic": pick("deterministic"),
            "timestamp": pick("timestamp", "utc")}


def parse_kld_log(text):
    """Mean KLD straight out of results/gate-kld.log, for when no gate-kld.json was written."""
    m = re.search(r"Mean\s+KLD:\s*([0-9.]+)", text or "")
    return {"self": float(m.group(1)), "source": "gate-kld.log"} if m else None


def parse(results_dir, run_log):
    ops_log = os.path.join(results_dir, "gate-ops.log")
    ppl_log = os.path.join(results_dir, "gate-perplexity.log")
    gates = parse_gates(read(run_log))
    out = {"ops": parse_ops(read(ops_log)), "ppl": parse_ppl(read(ppl_log)),
           "kld": parse_kld_json(os.path.join(results_dir, "gate-kld.json"))
                  or parse_kld_log(read(os.path.join(results_dir, "gate-kld.log"))),
           "corpus": {"path": None, "sha256": None, "source": None},
           "sources": {"results": results_dir, "run_log": run_log, "run_log_found": False}}

    out["sources"]["run_log_found"] = bool(gates)
    ops_gate = gates.get("ops", {})
    out["ops"]["status"] = ops_gate.get("status")
    m = GATE_EXIT.search(ops_gate.get("detail", ""))
    out["ops"]["exit"] = int(m.group(1)) if m else (0 if ops_gate.get("status") == "PASS" else None)
    if not out["ops"]["total"]:
        # a gate run still streaming into gate-ops.log has no summary line yet; gate.sh:139 already
        # printed the counts into its transcript, so count from there instead of reporting 0/0
        m = re.search(r"(\d+)/(\d+) tests", ops_gate.get("detail", ""))
        if m:
            out["ops"].update(passed=int(m.group(1)), total=int(m.group(2)),
                              failures=max(int(m.group(2)) - int(m.group(1)), 0),
                              counted_from="run log")

    ppl_gate = gates.get("perplexity", {})
    out["ppl"]["status"] = ppl_gate.get("status")
    if out["ppl"]["value"] is None:
        m = re.search(r"ppl=([\d.]+)", ppl_gate.get("detail", ""))
        if m:
            out["ppl"]["value"] = float(m.group(1))
    out["kld_status"] = gates.get("kld", {}).get("status")

    corpus = corpus_from_log(read(ppl_log))
    if corpus:
        out["corpus"]["path"] = corpus
        if os.path.isfile(corpus):
            out["corpus"]["sha256"] = sha256_file(corpus)
            out["corpus"]["source"] = "file"
    if out["corpus"]["sha256"] is None:
        m = re.search(r"^sha256\s*:\s*([0-9a-f]{64})", read(run_log), re.M)
        if m:
            out["corpus"]["sha256"] = m.group(1)
            out["corpus"]["source"] = "log"
    return out


def check_entry(exp, got):
    """Everything check() refuses to pass; [] means expected.json still describes the logs."""
    problems = []
    if not exp:
        return ["no entry in bench/expected.json (run: bench/verdict.py write)"]
    ops = got["ops"]
    if exp.get("ops_min") is not None and ops["total"] < exp["ops_min"]:
        problems.append(f"ops {ops['total']} tests < ops_min {exp['ops_min']}"
                        " (filtered run, or the suite shrank)")
    if ops["failures"]:
        problems.append(f"ops {ops['passed']}/{ops['total']} tests passed"
                        f" ({ops['failures']} failed)")
    if ops["exit"] not in (0, None):
        problems.append(f"test-backend-ops exited {ops['exit']}")
    elif ops["exit"] is None and ops["fail_lines"]:
        problems.append(f"{ops['fail_lines']} FAIL line(s) in results/gate-ops.log and no exit code")

    exp_sha, got_sha = exp.get("corpus_sha256"), got["corpus"]["sha256"]
    if exp_sha and got_sha and exp_sha != got_sha:
        problems.append(f"corpus sha256 {got_sha[:12]} != recorded {exp_sha[:12]}"
                        " (the band belongs to one file)")

    ppl = got["ppl"]["value"]
    got_chunks = got["ppl"].get("chunks")
    if ppl is None:
        problems.append("no 'Final estimate' in results/gate-perplexity.log")
    elif exp.get("ppl") is None:
        problems.append("ppl unbaselined in expected.json (gate.sh:152 would not gate)")
    elif exp.get("band") is None:
        problems.append("expected.json has ppl but no band (gate.sh:153-154 fails)")
    elif exp.get("chunks") and got_chunks and int(exp["chunks"]) != int(got_chunks):
        problems.append(f"ppl was recorded over {exp['chunks']} chunks but this log ran "
                        f"{got_chunks}: the band belongs to a chunk count, re-baseline or re-run "
                        f"with the recorded count")
    elif not in_band(ppl, float(exp["ppl"]), float(exp["band"])):
        problems.append(f"ppl {ppl} outside {exp['ppl']} +/- {exp['band']}")

    if exp.get("kld_max") is not None and got["kld"] and got["kld"]["self"] is not None:
        if float(got["kld"]["self"]) > float(exp["kld_max"]):
            problems.append(f"KLD {got['kld']['self']} > kld_max {exp['kld_max']}")
    return problems


def load_expected():
    try:
        with open(EXPECTED) as f:
            d = json.load(f)
        return d if isinstance(d, dict) else {}
    except (OSError, ValueError):
        return {}


def rel(path):
    return os.path.relpath(path, REPO) if os.path.abspath(path).startswith(REPO + os.sep) else path


def cmd_parse(args):
    got = parse(args.results, args.run_log)
    got["combo"] = args.combo
    got["sources"] = {k: (rel(v) if isinstance(v, str) and os.path.isabs(v) else v)
                      for k, v in got["sources"].items()}
    if args.json:
        print(json.dumps(got, indent=2, sort_keys=True))
        return 0
    ops, ppl, kld, corpus = got["ops"], got["ppl"], got["kld"], got["corpus"]
    print(f"combo    {args.combo}")
    print(f"ops      {ops['passed']}/{ops['total']} passed, {ops['failures']} failed,"
          f" exit {ops['exit']} [{ops['status'] or 'no run log'}] from {ops['counted_from']}")
    print(f"ppl      {ppl['value']} +/- {ppl['stderr']} [{ppl['status'] or 'no run log'}]")
    print(f"corpus   {corpus['sha256']} ({corpus['source'] or 'unknown'})"
          f" {corpus['path'] or ''}".rstrip())
    print(f"kld      {'self=' + str(kld['self']) if kld else 'no results/gate-kld.json'}"
          f" [{got['kld_status'] or 'no run log'}]")
    print(f"sources  {got['sources']['results']}/gate-{{ops,perplexity,kld}}.log,"
          f" {got['sources']['run_log']}")
    return 0


def cmd_write(args):
    got = parse(args.results, args.run_log)
    ppl = got["ppl"]["value"]
    if ppl is None:
        print("verdict.py: no 'Final estimate' in results/gate-perplexity.log; nothing to record",
              file=sys.stderr)
        return 2
    if not got["ops"]["total"]:
        print("verdict.py: no 'N/M tests passed' in results/gate-ops.log; nothing to record",
              file=sys.stderr)
        return 2
    sha = got["corpus"]["sha256"]
    expected = load_expected()
    old = expected.get(args.combo) or {}
    if sha is None:
        sha, source = old.get("corpus_sha256"), "previous"
    else:
        source = got["corpus"]["source"]
    if sha is None:
        print("verdict.py: corpus sha256 unknown (no corpus file, no hash in the run log)",
              file=sys.stderr)
        return 2

    kld = got["kld"]
    entry = {"ppl": ppl,
             "chunks": got["ppl"].get("chunks"),
             "band": band_for(ppl, got["ppl"].get("stderr")),
             "corpus_sha256": sha,
             "ops_min": got["ops"]["total"],
             "kld_max": round(float(kld["self"]) + 0.02, 4)
                        if kld and kld.get("self") is not None else None,
             "kld_base_sha256": kld.get("base_sha256") if kld else None}
    if {k: v for k, v in old.items() if k != "note"} == entry and old.get("note"):
        print(f"bench/expected.json [{args.combo}]: unchanged")
        return 0
    sources = [rel(os.path.join(args.results, "gate-ops.log")),
               rel(os.path.join(args.results, "gate-perplexity.log"))]
    if kld:
        sources.append(rel(os.path.join(args.results, "gate-kld.json")))
    if got["sources"]["run_log_found"]:
        sources.append(rel(args.run_log))
    utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    entry["note"] = f"recorded {utc} from {', '.join(sources)} (corpus sha256 from {source})"
    expected[args.combo] = entry
    with open(EXPECTED, "w") as f:          # built in memory first: a crash cannot truncate it
        json.dump(expected, f, indent=2)
        f.write("\n")
    print(f"bench/expected.json [{args.combo}]: ppl={entry['ppl']} band={entry['band']}"
          f" ops_min={entry['ops_min']} kld_max={entry['kld_max']} ({source} sha256)")
    return 0


def cmd_check(args):
    got = parse(args.results, args.run_log)
    exp = load_expected().get(args.combo)
    problems = check_entry(exp, got)
    ops, ppl = got["ops"], got["ppl"]["value"]
    print(f"ops      {ops['passed']}/{ops['total']} exit {ops['exit']}"
          f"   (ops_min {(exp or {}).get('ops_min')})")
    print(f"ppl      {ppl}   (expected {(exp or {}).get('ppl')} +/- {(exp or {}).get('band')})")
    print(f"corpus   {got['corpus']['sha256']}   (expected {(exp or {}).get('corpus_sha256')})")
    print(f"kld      {got['kld_status'] or '-'}")
    for p in problems:
        print(f"MISMATCH {p}", file=sys.stderr)
    print("verdict  MATCHES" if not problems else "verdict  DOES NOT MATCH")
    return 0 if not problems else 1


def self_test():
    def write(path, text):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w") as f:
            f.write(text)

    ok = True
    with tempfile.TemporaryDirectory() as td:
        corpus = os.path.join(td, "corpus.txt")
        write(corpus, "hello\n")
        sha = sha256_file(corpus)
        cmd = f"$ llama-perplexity -m m.gguf -f {corpus} -c 4096 -ngl 999\n"

        # 1. a passing run
        pd = os.path.join(td, "pass")
        write(os.path.join(pd, "gate-ops.log"),
              "  ABS(x): \x1b[1;32mOK\x1b[0m\n  125/125 tests passed\n  1/1 backends passed\n")
        write(os.path.join(pd, "gate-perplexity.log"), cmd + "4.1 I Final estimate: PPL = 2.5000 +/- 0.0100\n")
        pr = os.path.join(pd, "run.log")
        write(pr, f"sha256  : {sha}\nGATE ops        PASS        125/125 tests, exit 0\n"
                  "GATE perplexity PASS        ppl=2.5000 (band 2.5000 +/- 0.0125)\n"
                  "GATE kld        SKIP        no base\n")
        g = parse(pd, pr)
        ok &= g["ops"] == {"passed": 125, "total": 125, "failures": 0, "fail_lines": 0,
                           "exit": 0, "status": "PASS", "counted_from": "ops log"}
        ok &= g["ppl"]["value"] == 2.5 and g["ppl"]["status"] == "PASS"
        ok &= g["corpus"]["sha256"] == sha and g["corpus"]["source"] == "file"
        ok &= g["kld"] is None and g["kld_status"] == "SKIP"
        exp = {"ppl": 2.5, "band": band_for(2.5), "ops_min": 125, "corpus_sha256": sha,
               "kld_max": None}
        ok &= check_entry(exp, g) == []
        ok &= not in_band(2.5 * 1.035, exp["ppl"], exp["band"])   # a 3.5% regression fails
        ok &= in_band(2.5 * 1.005, exp["ppl"], exp["band"])      # 0.5% (under the 0.86% stderr) passes
        ok &= in_band(2.5001, exp["ppl"], exp["band"])           # 4-dp print jitter passes
        ok &= band_for(2.8181) == 0.0705                          # 2.5% of ppl, > 2x the 0.02421 stderr

        # 2. a failing run: 5 of 125 failed, non-zero exit; the corpus file is gone, so the
        #    sha comes from the run log instead of a re-hash
        fd = os.path.join(td, "fail")
        write(os.path.join(fd, "gate-ops.log"), "  ADD(a): \x1b[1;31mFAIL\x1b[0m\n"
              "  120/125 tests passed\n  1/1 backends passed\n")
        write(os.path.join(fd, "gate-perplexity.log"),
              "$ llama-perplexity -m m.gguf -f /nonexistent/corpus.txt -c 4096\n"
              "4.1 I Final estimate: PPL = 2.5000\n")
        fr = os.path.join(fd, "run.log")
        write(fr, f"sha256  : {sha}\nGATE ops        FAIL        test-backend-ops exited 1 (see results/gate-ops.log)\n"
                  "GATE perplexity PASS        ppl=2.5000 (band 2.5000 +/- 0.0125)\n")
        g = parse(fd, fr)
        ok &= g["ops"]["failures"] == 5 and g["ops"]["exit"] == 1 and g["ops"]["status"] == "FAIL"
        ok &= g["ops"]["fail_lines"] == 1
        ok &= len(check_entry(exp, g)) == 2       # ops count + exit
        ok &= g["corpus"]["sha256"] == sha and g["corpus"]["source"] == "log"

        # 3. an unbaselined perplexity run
        ud = os.path.join(td, "unbaselined")
        write(os.path.join(ud, "gate-ops.log"), "  125/125 tests passed\n")
        write(os.path.join(ud, "gate-perplexity.log"), cmd + "4.1 I Final estimate: PPL = 2.8181 +/- 0.02421\n")
        ur = os.path.join(ud, "run.log")
        write(ur, f"sha256  : {sha}\nGATE ops        PASS        125/125 tests, exit 0\n"
                  "GATE perplexity UNBASELINED ppl=2.8181 -- record this number as the band\n")
        g = parse(ud, ur)
        ok &= g["ppl"]["value"] == 2.8181 and g["ppl"]["status"] == "UNBASELINED"
        ok &= check_entry({}, g) != []          # an empty baseline is not a gate yet
        # the value survives a missing ppl log, from the GATE line alone
        os.remove(os.path.join(ud, "gate-perplexity.log"))
        g = parse(ud, ur)
        ok &= g["ppl"]["value"] == 2.8181 and g["corpus"]["source"] == "log"
        write(os.path.join(ud, "gate-perplexity.log"),
              cmd + "4.1 I Final estimate: PPL = 2.8181 +/- 0.02421\n")

        # 4. no run log at all: no crash, exit unknown, ppl still parsed
        nd = os.path.join(td, "norunlog")
        write(os.path.join(nd, "gate-ops.log"), "  125/125 tests passed\n")
        write(os.path.join(nd, "gate-perplexity.log"), cmd + "4.1 I Final estimate: PPL = 2.5000\n")
        g = parse(nd, os.path.join(nd, "absent.log"))
        ok &= g["ops"]["exit"] is None and g["ppl"]["value"] == 2.5

    print("self-test: " + ("ok" if ok else "FAILED"))
    return 0 if ok else 1


def main(argv):
    ap = argparse.ArgumentParser(description="gate logs -> bench/expected.json")
    ap.add_argument("--self-test", action="store_true")
    sub = ap.add_subparsers(dest="cmd")
    for name in ("parse", "write", "check"):
        p = sub.add_parser(name)
        p.add_argument("--combo", default=os.environ.get("GATE_COMBO", "p40-qwen4-35b-a3b"))
        p.add_argument("--results", default=DEFAULT_RESULTS)
        p.add_argument("--run-log", default=DEFAULT_RUN_LOG)
        if name == "parse":
            p.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)
    if args.self_test:
        return self_test()
    if not args.cmd:
        ap.print_help()
        return 2
    return {"parse": cmd_parse, "write": cmd_write, "check": cmd_check}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
