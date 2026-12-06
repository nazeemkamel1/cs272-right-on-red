"""Plot driving performance against bits per episode from the sweep CSV.

Usage: python -m experiments.plot_tradeoff --csv models/sweep.csv --out models/tradeoff
Writes <out>.png and <out>.pdf. The RL and random-request curves have one point per c (mean and
standard error over policy seeds); no communication and full communication are single points
per c.
"""
import argparse
import csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PANELS = [("success", "success rate"), ("drive_return", "driving return")]
STYLE = {"none": ("no communication", "s"), "full": ("full communication", "^"),
         "random": ("random request", "x"), "rl": ("RL policy", "o")}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    with open(args.csv) as f:
        rows = list(csv.DictReader(f))

    fig, axes = plt.subplots(1, 2, figsize=(7, 3))
    for ax, (col, label) in zip(axes, PANELS):
        for method, (name, marker) in STYLE.items():
            x, y, yerr = [], [], []
            for c in sorted({float(r["c"]) for r in rows if r["method"] == method}):
                d = [r for r in rows if r["method"] == method and float(r["c"]) == c]
                vals = np.array([float(r[col]) for r in d])
                x.append(np.mean([float(r["bits"]) for r in d]))
                y.append(vals.mean())
                # Standard error over policy seeds; with one run, the episode standard error.
                yerr.append(vals.std(ddof=1) / np.sqrt(len(vals)) if len(vals) > 1
                            else float(d[0][col + "_se"]))
            ax.errorbar(x, y, yerr=yerr, marker=marker,
                        linestyle="-" if method in ("rl", "random") else "none", capsize=2, label=name)
        ax.set_xlabel("bits per episode")
        ax.set_ylabel(label)
    axes[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(f"{args.out}.png", dpi=200)
    fig.savefig(f"{args.out}.pdf")
    print(f"wrote {args.out}.png and {args.out}.pdf")


if __name__ == "__main__":
    main()
