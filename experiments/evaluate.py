"""Closed-loop evaluation of the planner on the real environment.

Usage: python -m experiments.evaluate --model models/real_b.pt --episodes 100 --seed 20000
Every method runs on the same episode seeds. Returns do not include any request cost, so
costs can be applied afterwards from the per-episode CSV.
"""
import argparse
import csv

import gymnasium
import numpy as np
import torch

import env  # noqa: F401  (registers right-on-red-v0)
from agent.driving import HORIZON, N_SAMPLES, N_SEQS, ask_at_random, ask_both_regions, never, run_episode
from agent.world_model.dreamer import load
from env.gap_driver import GapDriver
from experiments.gate1 import run_episode as run_gap_episode

FIELDS = ["return", "crashed", "arrived", "time", "violation", "requests", "bits", "decisions", "plan_time",
          "commit_step"]


def run_gap_driver(e, mode, seed):
    driver = GapDriver(mode)
    total, info = run_gap_episode(e, driver, seed)
    return {"return": total, "crashed": float(info["crashed"]), "arrived": float(info["arrived"]),
            "time": info["time"], "violation": float(info["stop_violation"]),
            "requests": len(info["requests"]), "bits": info["bits"], "decisions": 0, "plan_time": 0.0, "commit_step": -1}


def se(x):
    return x.std(ddof=1) / np.sqrt(len(x)) if len(x) > 1 else 0.0


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--episodes", type=int, default=100)
    ap.add_argument("--seed", type=int, default=20000)
    ap.add_argument("--n_seqs", type=int, default=N_SEQS)
    ap.add_argument("--horizon", type=int, default=HORIZON)
    ap.add_argument("--n_samples", type=int, default=N_SAMPLES)
    ap.add_argument("--planner_stop", action="store_true",
                    help="let the planner do the approach too (default: the gap driver's approach "
                         "and stop is used until the stop rule is met)")
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--csv", default=None)
    args = ap.parse_args(argv)

    torch.set_num_threads(args.threads)
    model = load(args.model, "cpu")
    e = gymnasium.make("right-on-red-v0").unwrapped
    seeds = [args.seed + i for i in range(args.episodes)]

    def planner(pick):
        return lambda s: run_episode(e, model, pick, s, args.n_seqs, args.horizon, args.n_samples,
                                     not args.planner_stop)

    methods = {
        "planner, no communication": planner(never),
        "planner, full communication": planner(ask_both_regions),
        "planner, random request": planner(ask_at_random),
        "gap driver, none": lambda s: run_gap_driver(e, "none", s),
        "gap driver, oracle": lambda s: run_gap_driver(e, "oracle", s),
    }
    print(f"model {args.model}  episodes {args.episodes}  seeds {args.seed}..  n_seqs {args.n_seqs}  "
          f"horizon {args.horizon}  n_samples {args.n_samples}  scripted_stop {not args.planner_stop}")
    print(f"{'method':30s} {'return':>14s} {'collision':>9s} {'success':>8s} {'time (s)':>9s} "
          f"{'violation':>9s} {'req/ep':>7s} {'bits/ep':>8s} {'dec/s':>6s}")
    rows = []
    for name, fn in methods.items():
        results = [fn(s) for s in seeds]
        rows += [{"method": name, "seed": s, **r} for s, r in zip(seeds, results)]
        col = {k: np.array([r[k] for r in results], float) for k in FIELDS}
        arrived = col["arrived"] > 0
        t = f"{col['time'][arrived].mean():9.2f}" if arrived.any() else f"{'-':>9s}"
        decisions = col["decisions"].sum()
        dec_s = f"{decisions / col['plan_time'].sum():6.1f}" if decisions else f"{'-':>6s}"
        print(f"{name:30s} {col['return'].mean():7.3f}+-{se(col['return']):.3f} "
              f"{col['crashed'].mean():9.3f} {col['arrived'].mean():8.3f} {t} "
              f"{col['violation'].mean():9.3f} {col['requests'].mean():7.2f} {col['bits'].mean():8.1f} {dec_s}",
              flush=True)

    path = args.csv or args.model.replace(".pt", "_eval.csv")
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, ["method", "seed"] + FIELDS)
        w.writeheader()
        w.writerows(rows)
    print(f"per-episode results in {path}")


if __name__ == "__main__":
    main()
