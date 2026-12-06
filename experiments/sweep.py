"""Driving performance against communication over a grid of request costs.

Usage: python -m experiments.sweep --model models/real_b.pt \
           --policies models/request_seed0.pt models/request_seed1.pt models/request_seed2.pt \
           --episodes 100 --csv models/sweep.csv
Every method runs on the same episode seeds. No communication and full communication do not depend on
c or on the policy, so each runs once and the rows for every c are made from the same episodes; only
net_return changes with c. With --workers N the independent jobs run in N processes. The CSV has one row per (method, c, policy seed);
the baselines that do not depend on a trained policy have policy_seed -1. "drive_return" does
not include request costs, "net_return" does.
"""
import argparse
import csv
import multiprocessing as mp

import numpy as np
import torch

from agent.driving import HORIZON, N_SAMPLES, N_SEQS, ask_both_regions, run_episode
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
                        not args.planner_stop)
        out.append({"drive_return": r["return"], "requests": r["requests"], "bits": r["bits"],
                    "success": r["arrived"], "collision": r["crashed"], "time": r["time"]})
    return out


def baseline_rows(method, eps, c_grid):
    """One row per c from a single set of episodes of a baseline that does not depend on c."""
    return [summarize(method, c, -1, eps) for c in c_grid]


_cache = {}


def load_all(args):
    """Each process loads the model and policies once."""
    if not _cache:
        torch.set_num_threads(args.threads)
        _cache["model"] = load(args.model, "cpu")
        _cache["policies"] = [load_policy(p) for p in args.policies]
    return _cache["model"], _cache["policies"]


def run_job(job):
    """job = (args, kind, c, policy_seed). Returns the list of CSV rows for that job."""
    args, kind, c, ps = job
    model, policies = load_all(args)
    seeds = [args.seed + i for i in range(args.episodes)]
    e = RequestEnv(model, c, args.n_seqs, args.horizon, args.n_samples, not args.planner_stop)
    if kind == "none":
        return baseline_rows("none", run_request_env(e, lambda o: 0, seeds), args.c_grid)
    if kind == "full":
        return baseline_rows("full", full_comm_episodes(e, model, seeds, args), args.c_grid)
    policy = policies[ps]
    eps = run_request_env(e, lambda o: policy.act(o, greedy=True), seeds)
    # Random request at the policy's rate: ask with this chance per decision, any region.
    p = sum(ep["requests"] for ep in eps) / max(1, sum(ep["decisions"] for ep in eps))
    rng = np.random.default_rng(ps)
    pick = lambda o: int(rng.integers(1, 3)) if rng.random() < p else 0
    return [summarize("rl", c, ps, eps), summarize("random", c, ps, run_request_env(e, pick, seeds))]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--policies", nargs="+", required=True)
    ap.add_argument("--episodes", type=int, default=100)
    ap.add_argument("--seed", type=int, default=20000)
    ap.add_argument("--c_grid", type=float, nargs="+", default=C_GRID)
    ap.add_argument("--n_seqs", type=int, default=N_SEQS)
    ap.add_argument("--horizon", type=int, default=HORIZON)
    ap.add_argument("--n_samples", type=int, default=N_SAMPLES)
    ap.add_argument("--planner_stop", action="store_true",
                    help="let the planner do the approach too (default: scripted approach and stop)")
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--csv", required=True)
    args = ap.parse_args(argv)
    if args.workers > 1:
        args.threads = 1  # one thread per process

    c0 = args.c_grid[0]
    jobs = [(args, "none", c0, -1), (args, "full", c0, -1)]
    jobs += [(args, "rl", c, ps) for c in args.c_grid for ps in range(len(args.policies))]

    f = open(args.csv, "w", newline="")
    w = None
    n_done = 0

    def finished(rows):
        nonlocal w, n_done
        if w is None:
            w = csv.DictWriter(f, list(rows[0]))
            w.writeheader()
        w.writerows(rows)
        f.flush()
        n_done += 1
        r = rows[0]
        print(f"job {n_done}/{len(jobs)} done: {r['method']} c {r['c']} seed {r['policy_seed']}  "
              f"drive {r['drive_return']:.3f}  success {r['success']:.2f}", flush=True)

    if args.workers > 1:
        with mp.get_context("spawn").Pool(args.workers) as pool:
            for rows in pool.imap_unordered(run_job, jobs):
                finished(rows)
    else:
        for job in jobs:
            finished(run_job(job))
    f.close()
    print(f"wrote {args.csv}")


if __name__ == "__main__":
    main()
