"""Summarize the per-episode CSVs from experiments.evaluate.

Usage: python -m experiments.summarize results/confirm/eval_*.csv > results/confirm/summary.csv
One row per method: mean and standard error over episodes. For the planner rows,
vs_none_* is the paired difference against the planner without communication
on the same episodes. Rates are fractions, not percent.
"""
import csv
import sys

import numpy as np

BASE = "planner, no communication"
FIELDS = ["method", "episodes", "return", "return_se", "collision", "success", "timeout", "requests", "bits",
          "vs_none_return", "vs_none_return_se", "vs_none_collision", "vs_none_collision_se"]


def se(x):
    return x.std(ddof=1) / np.sqrt(len(x))


def main(paths):
    rows = [r for p in paths for r in csv.DictReader(open(p))]
    methods = list(dict.fromkeys(r["method"] for r in rows))

    def col(method, key):
        picked = sorted((int(r["seed"]), float(r[key])) for r in rows if r["method"] == method)
        return np.array([v for _, v in picked])

    out = csv.DictWriter(sys.stdout, FIELDS, lineterminator="\n")
    out.writeheader()
    for m in methods:
        ret, crash, ok = col(m, "return"), col(m, "crashed"), col(m, "arrived")
        row = {"method": m, "episodes": len(ret), "return": ret.mean(), "return_se": se(ret),
               "collision": crash.mean(), "success": ok.mean(), "timeout": ((crash == 0) & (ok == 0)).mean(),
               "requests": col(m, "requests").mean(), "bits": col(m, "bits").mean()}
        if m != BASE and m.startswith("planner"):
            d_ret, d_crash = ret - col(BASE, "return"), crash - col(BASE, "crashed")
            row.update(vs_none_return=d_ret.mean(), vs_none_return_se=se(d_ret),
                       vs_none_collision=d_crash.mean(), vs_none_collision_se=se(d_crash))
        out.writerow({k: round(v, 4) if isinstance(v, float) else v for k, v in row.items()})


if __name__ == "__main__":
    main(sys.argv[1:])
