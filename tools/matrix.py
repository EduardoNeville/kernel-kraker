#!/usr/bin/env python3
"""Render the README matrix table from matrix.yaml (no dependencies, no template)."""
import re
import sys

PATH = "matrix.yaml"


def load(path):
    """Tiny reader for the subset of YAML this file uses: a list of flat maps."""
    combos, cur = [], None
    for line in open(path):
        s = line.rstrip("\n")
        if s.strip().startswith("#") or not s.strip():
            continue
        if s.startswith("  - "):
            if cur:
                combos.append(cur)
            cur = {}
            s = "    " + s[4:]
        if cur is not None and s.startswith("    ") and ":" in s:
            k, v = s.strip().split(":", 1)
            v = v.strip()
            if v and not v.startswith(">"):
                cur[k] = v.strip("'\"[]")
    if cur:
        combos.append(cur)
    return combos


def main():
    combos = [c for c in load(PATH) if c.get("id")]
    rows = ["| model | card | engine | quant | status | t/s | % roofline |",
            "|---|---|---|---|---|---|---|"]
    for c in combos:
        rows.append("| {} | {} | {} | {} | {} | {} | {} |".format(
            c.get("model", "?"), c.get("card", "?"), c.get("engine", "?"),
            c.get("quant") or c.get("quant_plan", "-"), c.get("status", "?"),
            c.get("tps", "-"), c.get("pct_roofline", "-")))
    table = "\n".join(rows)
    if len(sys.argv) > 1 and sys.argv[1] == "--write":
        readme = open("README.md").read()
        new = re.sub(r"(<!-- matrix:begin -->\n).*?(\n<!-- matrix:end -->)",
                     lambda m: m.group(1) + table + m.group(2), readme, flags=re.S)
        open("README.md", "w").write(new)
        print("README.md updated")
    else:
        print(table)


if __name__ == "__main__":
    main()
