#!/usr/bin/env python3
"""Is MTP accuracy-neutral? Drive the same 30 auto-gradable prompts through both paths.

The speed win is +18% median (docs/MTP-RESULT-2026-12-13.md) but the output diverges from the non-MTP
path, so the question this answers is: does the divergence cost correctness?

Method, and why it is built this way:
- 30 items with one unambiguous answer each (arithmetic, capitals, one-word facts). A benchmark with
  paraphrased grading would bury the effect in scorer noise.
- The SAME scoring rule for both arms: does the expected answer appear in the last TAIL characters of
  whatever the model emitted (content, or reasoning_content when the answer was still being thought)?
  A crude rule applied equally is a fair comparison; a clever rule applied once is not.
- Two independent arms, server loads once per arm, one request per item, temperature 0.
- Reports: accuracy per arm, per-item answer agreement, and the list of disagreements so the reader can
  judge whether a disagreement is a wording artifact or a wrong answer.

    bench/mtp-quality.py --port 8100 [--tail 300] [--max-tokens 768] [--json out.json]
"""
import argparse
import json
import os
import re
import subprocess
import sys
import time
import urllib.request

HOME = os.path.expanduser("~")
BIN = os.environ.get("BIN", f"{HOME}/pkgs/src/llama.cpp-p40/build/bin")
MODEL = os.environ.get("MODEL", f"{HOME}/models/qwen4-35b-a3b/Qwen4-35B-A3B-Q2_K-00001-of-00003.gguf")
SIDECAR = os.environ.get("SIDECAR", f"{HOME}/models/qwen4-35b-a3b-mtp/mtp-Qwen4-35B-A3B-Q8_0.gguf")
ARGS = os.environ.get("ENGINE_ARGS", "-ngl 999 -fa on -ot per_layer_token_embd=CPU").split()

ITEMS = [
    ("What is 17 * 23? Answer with the number only.", "391"),
    ("What is 48 * 12? Answer with the number only.", "576"),
    ("What is 7 * 13 * 3? Answer with the number only.", "273"),
    ("What is 144 / 12? Answer with the number only.", "12"),
    ("What is 987 - 459? Answer with the number only.", "528"),
    ("What is 15 squared, plus 44? Answer with the number only.", "269"),
    ("What is 63 * 47? Answer with the number only.", "2961"),
    ("What is 1024 / 8? Answer with the number only.", "128"),
    ("What is 37 * 29? Answer with the number only.", "1073"),
    ("What is 88 + 77 * 2? Answer with the number only.", "242"),
    ("What is the capital of France? Answer with the city name only.", "paris"),
    ("What is the capital of Japan? Answer with the city name only.", "tokyo"),
    ("What is the capital of Australia? Answer with the city name only.", "canberra"),
    ("What is the capital of Canada? Answer with the city name only.", "ottawa"),
    ("What is the capital of Kenya? Answer with the city name only.", "nairobi"),
    ("What is the capital of Norway? Answer with the city name only.", "oslo"),
    ("What is the capital of Peru? Answer with the city name only.", "lima"),
    ("What is the capital of Egypt? Answer with the city name only.", "cairo"),
    ("What is the capital of Switzerland? Answer with the city name only.", "bern"),
    ("What is the capital of Portugal? Answer with the city name only.", "lisbon"),
    ("Reverse the letters of the word 'stressed'. Answer with the word only.", "desserts"),
    ("How many letters are in the word 'mississippi'? Answer with the number only.", "11"),
    ("What is 2 to the power of 10? Answer with the number only.", "1024"),
    ("How many days are in a leap year? Answer with the number only.", "366"),
    ("How many sides does a hexagon have? Answer with the number only.", "6"),
    ("What is the chemical symbol for gold? Answer with the symbol only.", "au"),
    ("What is the smallest prime number? Answer with the number only.", "2"),
    ("What is the square root of 169? Answer with the number only.", "13"),
    ("How many zeroes at the end of 100 factorial? Answer with the number only.", "24"),
    ("Add the letters of the word 'cat' and the word 'dog': how many letters in total? Answer with the number only.", "6"),
]


def start_server(arm, port, log):
    cmd = [f"{BIN}/llama-server", "-m", MODEL] + (["-md", SIDECAR, "--spec-type", "draft-mtp"] if arm == "mtp" else []) \
          + ARGS + ["-c", "4096", "-np", "1", "--host", "127.0.0.1", "--port", str(port)]
    f = open(log, "w")
    proc = subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT,
                            env={**os.environ, "LD_LIBRARY_PATH": BIN})
    for _ in range(120):
        if os.path.exists(log) and "listening on" in open(log, errors="ignore").read():
            return proc
        if proc.poll() is not None:
            raise SystemExit(f"{arm}: server died, see {log}")
        time.sleep(5)
    proc.kill()
    raise SystemExit(f"{arm}: never listened, see {log}")


def ask(port, prompt, max_tokens):
    # ignore_eos must be FALSE for an accuracy gate. With it on, a thinking model is forced to keep
    # generating after it has answered, so the answer sits mid-stream and any 'last N chars' rule scores
    # the rambling that follows. Fine for a fixed-token speed measurement, wrong for correctness.
    body = json.dumps({"messages": [{"role": "user", "content": prompt}],
                       "max_tokens": max_tokens, "temperature": 0,
                       "ignore_eos": False, "cache_prompt": False}).encode()
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", body,
                                 {"content-type": "application/json"})
    with urllib.request.urlopen(req, timeout=900) as r:
        d = json.load(r)
    m = d["choices"][0]["message"]
    # Score the answer, not the thinking: content is the reply once thinking closes. Fall back to the
    # reasoning stream only when the reply is empty (truncated before it finished thinking).
    content = (m.get("content") or "").strip()
    return content if content else (m.get("reasoning_content") or "")


def scored(expected, text, tail):
    """Same rule for both arms: does the answer appear near the end of what the model emitted."""
    # ask() now returns the model's REPLY (content), which is short, so score the whole of it. `tail`
    # is kept as a cap only for the truncated-before-answering case.
    t = text[-tail:] if len(text) > tail else text
    t = t.lower()
    if expected.isdigit():
        # a number answer must appear as its own token, so '3910' cannot satisfy '391'
        return bool(re.search(r"(?<!\d)" + re.escape(expected) + r"(?!\d)", t))
    return expected in t


def extract(expected, text, tail):
    """Best-effort answer for the agreement column; '?' when nothing matched."""
    t = text[-tail:] if len(text) > tail else text
    t = t.lower()
    if expected.isdigit():
        nums = re.findall(r"(?<!\d)\d+(?!\d)", t)
        return nums[-1] if nums else "?"
    return expected if expected in t else t.strip().split()[-1] if t.strip() else "?"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8100)
    ap.add_argument("--tail", type=int, default=300)
    ap.add_argument("--max-tokens", type=int, default=768)
    ap.add_argument("--json", default="results/mtp-quality.json")
    a = ap.parse_args()

    out = {"items": {}, "meta": {"model": MODEL, "sidecar": SIDECAR, "args": ARGS,
                                 "tail": a.tail, "max_tokens": a.max_tokens,
                                 "when": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}}
    for arm in ("base", "mtp"):
        log = f"/tmp/mtp-quality-{arm}.log"
        print(f"== {arm}: starting", flush=True)
        proc = start_server(arm, a.port, log)
        try:
            for i, (p, exp) in enumerate(ITEMS):
                t0 = time.time()
                txt = ask(a.port, p, a.max_tokens)
                dt = time.time() - t0
                row = out["items"].setdefault(i, {"prompt": p, "expected": exp})
                row[arm] = {"ok": scored(exp, txt, a.tail), "answer": extract(exp, txt, a.tail),
                            "chars": len(txt), "sec": round(dt, 2)}
                print(f"   [{i + 1}/{len(ITEMS)}] {arm:4s} {'OK ' if row[arm]['ok'] else 'MISS'} "
                      f"{dt:5.1f}s  ans={row[arm]['answer'][:24]!r}", flush=True)
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                proc.kill()
            time.sleep(3)

    b = sum(1 for r in out["items"].values() if r.get("base", {}).get("ok"))
    m = sum(1 for r in out["items"].values() if r.get("mtp", {}).get("ok"))
    n = len(out["items"])
    agree = sum(1 for r in out["items"].values()
                if r.get("base", {}).get("ok") == r.get("mtp", {}).get("ok"))
    out["summary"] = {"n": n, "base_ok": b, "mtp_ok": m, "same_verdict": agree,
                      "base_acc": round(b / n, 3), "mtp_acc": round(m / n, 3)}
    print(f"\n== {n} items: base {b}/{n} ({b / n:.1%}), mtp {m}/{n} ({m / n:.1%}), "
          f"same verdict on {agree}/{n}")
    print("   disagreements:")
    for i, r in out["items"].items():
        if r.get("base", {}).get("ok") != r.get("mtp", {}).get("ok"):
            print(f"     [{i}] {r['prompt'][:60]!r} expected {r['expected']!r} "
                  f"base={r['base']['ok']}({r['base']['answer']!r}) mtp={r['mtp']['ok']}({r['mtp']['answer']!r})")
    os.makedirs(os.path.dirname(a.json), exist_ok=True)
    json.dump(out, open(a.json, "w"), indent=1)
    print(f"   -> {a.json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
