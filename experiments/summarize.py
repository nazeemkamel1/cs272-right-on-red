"""Turn the per-episode CSVs from experiments.evaluate into a results table.

Usage: python -m experiments.summarize results/confirm/eval_*.csv
Prints a markdown table (mean and standard error per method) and the paired
difference of each planner method against the planner without communication.
"""
import csv
import sys

import numpy as np

BASE = "planner, no communication"


def se(x):
    return x.std(ddof=1) / np.sqrt(len(x))


def main(paths):
    rows = [r for p in paths for r in csv.DictReader(open(p))]
    methods = list(dict.fromkeys(r["method"] for r in rows))

    def col(method, key):
        picked = sorted((int(r["seed"]), float(r[key])) for r in rows if r["method"] == method)
        return np.array([v for _, v in picked])

    print(f"{len(col(BASE, 'return'))} episodes per method, from {len(paths)} files\n")
    print("| Method | Return | Collision | Success | Timeout | Requests | Bits |")
    print("|---|---|---|---|---|---|---|")
    for m in methods:
        ret, crash, ok = col(m, "return"), col(m, "crashed"), col(m, "arrived")
        timeout = ((crash == 0) & (ok == 0)).mean()
        print(f"| {m} | {ret.mean():.3f} ± {se(ret):.3f} | {100 * crash.mean():.1f}% | {100 * ok.mean():.1f}% "
              f"| {100 * timeout:.1f}% | {col(m, 'requests').mean():.1f} | {col(m, 'bits').mean():.1f} |")

    print("\nPaired difference against the planner without communication (same episodes):\n")
    print("| Method | Return | Collision (points) |")
    print("|---|---|---|")
    for m in methods:
        if m == BASE or not m.startswith("planner"):
            continue
        d_ret = col(m, "return") - col(BASE, "return")
        d_crash = 100 * (col(m, "crashed") - col(BASE, "crashed"))
        print(f"| {m} | {d_ret.mean():+.3f} ± {se(d_ret):.3f} | {d_crash.mean():+.1f} ± {se(d_crash):.1f} |")


if __name__ == "__main__":
    main(sys.argv[1:])
