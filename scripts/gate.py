"""Design-set gate: stop before the full run when the pipeline is broken, not when the model is weak.

Usage: gate.py RESULTS.jsonl [--min-top1 20] [--max-empty 5]
Exit 1 if top-1 on the design set is under --min-top1 percent (chance is 0.1) or more than
--max-empty percent of answers are not a class name (reasoning cut by max_tokens, parse failure).
Inkling-2-Mini scored 0.4 on the design set on 2026-12-09 and the full run went on anyway.
"""

from __future__ import annotations

import argparse
import collections
import json
import statistics
import sys


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("results")
    ap.add_argument("--min-top1", type=float, default=20.0)
    ap.add_argument("--max-empty", type=float, default=5.0)
    a = ap.parse_args()
    with open(a.results) as fh:
        rows = [r for r in map(json.loads, fh) if r["set"] == "design"]
    if len({r["path"] for r in rows}) != 500:
        print(f"gate: {len(rows)} design rows, expected 500")
        return 1
    top1 = 100 * sum(r["pred"] == r["label"] for r in rows) / len(rows)
    empty = 100 * sum(r["pred"] == -1 for r in rows) / len(rows)
    print(f"design top-1 {top1:.1f} on {len(rows)}; not a class name {empty:.1f}%")
    print("most frequent answers:", collections.Counter(r["answer"] for r in rows).most_common(5))
    if "out_tokens" in rows[0]:
        toks = [r["out_tokens"] for r in rows]
        print("answer match:", dict(collections.Counter(r["match"] for r in rows)))
        print(f"output tokens: median {statistics.median(toks):.0f}, max {max(toks)};",
              "finish:", dict(collections.Counter(r["finish"] for r in rows)))
        for r in rows[:3]:
            print("raw:", r["raw"][:400].replace("\n", " "))
    ok = top1 >= a.min_top1 and empty <= a.max_empty
    print("gate:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
