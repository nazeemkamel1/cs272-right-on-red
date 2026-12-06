"""Driving performance against communication over a grid of request costs.

Usage: python -m experiments.sweep --model models/real_b.pt \
           --policies models/request_seed0.pt models/request_seed1.pt models/request_seed2.pt \
           --episodes 100 --csv models/sweep.csv
Every method runs on the same episode seeds. The CSV has one row per (method, c, policy seed);
the baselines that do not depend on a trained policy have policy_seed -1. "drive_return" does
not include request costs, "net_return" does.
"""
import argparse
import csv

import numpy as np
import torch

from agent.driving import ask_both_regions, run_episode
from agent.request.ppo import load_policy
from agent.request.request_env import RequestEnv
from agent.world_model.dreamer import load

C_GRID = (0.003, 0.01, 0.03, 0.1)


def run_request_env(e, pick, seeds):
    """Episodes on a RequestEnv. pick(obs) returns 0, 1 or 2."""
    out = []
    for s in seeds:
        obs, _ = e.reset(seed=s)
        while True:
            obs, _, term, trunc, info = e.step(pick(obs))
            if term or trunc:
                out.append(info["episode"])
                break
    return out


def se(x):
    return float(np.std(x, ddof=1) / np.sqrt(len(x))) if len(x) > 1 else 0.0


def summarize(method, c, policy_seed, eps):
    """eps: list of dicts with drive_return, requests, bits, success, collision, time."""
    col = lambda k: np.array([ep[k] for ep in eps], float)
    net = col("drive_return") - c * col("requests")
    row = {"method": method, "c": c, "policy_seed": policy_seed, "episodes": len(eps)}
    for name, x in [("drive_return", col("drive_return")), ("net_return", net),
                    ("collision", col("collision")), ("success", col("success")),
                    ("requests", col("requests")), ("bits", col("bits"))]:
        row[name], row[name + "_se"] = float(x.mean()), se(x)
    done = col("success") > 0
    t = col("time")[done]
    row["time"], row["time_se"] = (float(t.mean()), se(t)) if len(t) else (float("nan"), float("nan"))
    return row


def full_comm_episodes(e, model, seeds, args):
    out = []
    for s in seeds:
        r = run_episode(e.sim, model, ask_both_regions, s, args.n_seqs, args.horizon, args.n_samples,
                        args.scripted_stop)
        out.append({"drive_return": r["return"], "requests": r["requests"], "bits": r["bits"],
                    "success": r["arrived"], "collision": r["crashed"], "time": r["time"]})
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--policies", nargs="+", required=True)
    ap.add_argument("--episodes", type=int, default=100)
    ap.add_argument("--seed", type=int, default=20000)
    ap.add_argument("--c_grid", type=float, nargs="+", default=C_GRID)
    ap.add_argument("--n_seqs", type=int, default=64)
    ap.add_argument("--horizon", type=int, default=30)
    ap.add_argument("--n_samples", type=int, default=8)
    ap.add_argument("--scripted_stop", action="store_true")
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--csv", required=True)
    args = ap.parse_args(argv)

    torch.set_num_threads(args.threads)
    model = load(args.model, "cpu")
    policies = [load_policy(p) for p in args.policies]
    seeds = [args.seed + i for i in range(args.episodes)]
    rows = []

    def add(method, c, ps, eps):
        rows.append(summarize(method, c, ps, eps))
        r = rows[-1]
        print(f"c {c:<6} {method:14s} seed {ps:2d}  drive {r['drive_return']:7.3f}  success {r['success']:.2f}"
              f"  collision {r['collision']:.2f}  req/ep {r['requests']:5.2f}  bits/ep {r['bits']:6.1f}", flush=True)

    for c in args.c_grid:
        e = RequestEnv(model, c, args.n_seqs, args.horizon, args.n_samples, args.scripted_stop)
        add("none", c, -1, run_request_env(e, lambda o: 0, seeds))
        add("full", c, -1, full_comm_episodes(e, model, seeds, args))
        for ps, policy in enumerate(policies):
            eps = run_request_env(e, lambda o: policy.act(o, greedy=True), seeds)
            add("rl", c, ps, eps)
            # Random request at the policy's rate: ask with this chance per decision, any region.
            p = sum(ep["requests"] for ep in eps) / max(1, sum(ep["decisions"] for ep in eps))
            rng = np.random.default_rng(ps)
            pick = lambda o: int(rng.integers(1, 3)) if rng.random() < p else 0
            add("random", c, ps, run_request_env(e, pick, seeds))

    with open(args.csv, "w", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {args.csv}")


if __name__ == "__main__":
    main()
