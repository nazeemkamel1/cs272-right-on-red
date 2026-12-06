"""Train the request policy with PPO on top of a frozen world model and planner.

Usage: python -m experiments.train_request_policy --model models/real_b.pt --seed 0 \
           --steps 50000 --out models/request_seed0
Writes <out>.pt (the policy) and <out>_log.csv (one row per update).
"""
import argparse
import csv

import torch

from agent.request.ppo import Policy, save_policy, train
from agent.request.request_env import RequestEnv
from agent.world_model.dreamer import load


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=50000)
    ap.add_argument("--out", required=True)
    ap.add_argument("--envs", type=int, default=4)
    ap.add_argument("--n_steps", type=int, default=64, help="steps per env between updates")
    ap.add_argument("--n_seqs", type=int, default=64)
    ap.add_argument("--horizon", type=int, default=30)
    ap.add_argument("--n_samples", type=int, default=8)
    ap.add_argument("--scripted_stop", action="store_true")
    ap.add_argument("--threads", type=int, default=2)
    args = ap.parse_args(argv)

    torch.set_num_threads(args.threads)
    model = load(args.model, "cpu")
    # Training episodes use seeds far from the evaluation seeds (20000..).
    envs = [RequestEnv(model, None, args.n_seqs, args.horizon, args.n_samples, args.scripted_stop,
                       base_seed=1_000_000 * (args.seed + 1) + 100_000 * i) for i in range(args.envs)]
    torch.manual_seed(args.seed)
    policy = Policy(envs[0].obs_dim)
    f = open(f"{args.out}_log.csv", "w", newline="")
    writer = None

    def log(row):
        nonlocal writer
        if writer is None:
            writer = csv.DictWriter(f, list(row))
            writer.writeheader()
        writer.writerow(row)
        f.flush()
        print(" ".join(f"{k} {v:.3f}" if isinstance(v, float) else f"{k} {v}" for k, v in row.items()),
              flush=True)

    train(envs, policy, args.steps, log, n_steps=args.n_steps, seed=args.seed)
    f.close()
    save_policy(policy, f"{args.out}.pt")
    print(f"saved {args.out}.pt")


if __name__ == "__main__":
    main()
