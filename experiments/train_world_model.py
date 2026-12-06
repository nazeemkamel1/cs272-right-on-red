"""Train the world model on logged episodes.

Usage: python -m experiments.train_world_model --data data/real/v2 --out models/world_model
"""
import argparse
import csv
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from agent.world_model.data import SequenceSampler, load_episodes
from agent.world_model.interface import default_device
from agent.world_model.losses import symlog
from agent.world_model.model import ModelConfig, WorldModelNet

N_EVAL_BATCHES = 20
METRICS = ["loss", "obs", "reward", "term", "msg", "kl", "msg_acc", "n_msg",
           "msg_acc_known", "n_known", "msg_acc_first", "n_first", "msg_acc_empty", "n_empty",
           "reward_baseline"]
CASES = ["known", "first", "empty"]


def evaluate(model, val_eps, args, device, mean_reward):
    """Average the metrics over fixed validation windows."""
    sampler = SequenceSampler(val_eps, args.seq_len, args.batch, seed=12345, device=device)
    sums = dict.fromkeys(METRICS, 0.0)
    hits = dict.fromkeys(CASES, 0.0)
    model.eval()
    with torch.no_grad():
        for _ in range(N_EVAL_BATCHES):
            batch = sampler.sample()
            _, m = model.loss(batch)
            keep = (batch.mask & ~batch.is_first).float()
            err = (symlog(batch.reward) - mean_reward).square()
            m["reward_baseline"] = ((err * keep).sum() / keep.sum().clamp(min=1)).item()
            for k in sums:
                sums[k] += m[k] / N_EVAL_BATCHES
            # Accuracy per case is weighted by how many replies each batch had.
            for c in CASES:
                hits[c] += m[f"msg_acc_{c}"] * m[f"n_{c}"]
    model.train()
    for c in CASES:
        sums[f"msg_acc_{c}"] = hits[c] / max(sums[f"n_{c}"] * N_EVAL_BATCHES, 1)
    return sums


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/real/v2")
    ap.add_argument("--out", default="models/world_model")
    ap.add_argument("--steps", type=int, default=5000)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--seq-len", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "mps"])
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--free-nats", type=float, default=1.0)
    ap.add_argument("--msg-scale", type=float, default=1.0)
    args = ap.parse_args(argv)

    torch.manual_seed(args.seed)
    device = default_device() if args.device == "auto" else torch.device(args.device)
    train_eps = load_episodes(Path(args.data) / "train")
    val_eps = load_episodes(Path(args.data) / "val")
    sampler = SequenceSampler(train_eps, args.seq_len, args.batch, seed=args.seed, device=device)
    mean_reward = float(symlog(torch.from_numpy(np.concatenate([e["reward"] for e in train_eps]))).mean())

    cfg = ModelConfig(free_nats=args.free_nats, msg_scale=args.msg_scale)
    model = WorldModelNet(cfg).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    log_path = out.parent / f"{out.name}_log.csv"
    with open(log_path, "w", newline="") as f:
        csv.writer(f).writerow(["step", "split"] + METRICS)

    def log_eval(step):
        m = evaluate(model, val_eps, args, device, mean_reward)
        print(f"step {step} val " + " ".join(f"{k}={m[k]:.4f}" for k in METRICS), flush=True)
        with open(log_path, "a", newline="") as f:
            csv.writer(f).writerow([step, "val"] + [m[k] for k in METRICS])

    start = time.time()
    log_eval(0)
    for step in range(1, args.steps + 1):
        loss, m = model.loss(sampler.sample())
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 100)
        opt.step()
        if step % 100 == 0:
            rate = step / (time.time() - start)
            print(f"step {step} train loss={m['loss']:.4f} kl={m['kl']:.3f} ({rate:.1f} steps/s)", flush=True)
        if step % args.eval_every == 0 or step == args.steps:
            log_eval(step)

    torch.save({"model": model.state_dict(), "config": asdict(cfg), "step": args.steps},
               f"{args.out}.pt")


if __name__ == "__main__":
    main()
