"""Write toy episodes to DIR/train and DIR/val (disjoint seeds).

Usage: python -m experiments.make_toy_data --out DIR --train N --val M --seed0 S
"""
import argparse
from pathlib import Path

import numpy as np

from agent.world_model.toy_data import write_dataset
from env.intent import EMPTY_CLASS


def summarize(name: str, paths: list[Path]) -> str:
    eps = [dict(np.load(p)) for p in paths]
    steps = sum(len(e["action"]) for e in eps)
    out = np.array([e["outcome"][-1] for e in eps])
    first_int = []  # intent mix: first non-EMPTY true label of each episode
    for e in eps:
        lab = e["true_intent"][e["true_intent"] < EMPTY_CLASS]
        if lab.size:
            first_int.append(int(lab[0]))
    mix = np.bincount(first_int, minlength=3) / max(len(first_int), 1)
    reply = np.mean(np.concatenate([e["req_mask"].any(axis=(1, 2)) for e in eps]))
    return (f"{name}: episodes={len(eps)} steps={steps} arrived={np.mean(out == 1):.2f} "
            f"crashed={np.mean(out == 2):.2f} timeout={np.mean(out == 0):.2f} "
            f"intent_mix(R,S,L)={np.round(mix, 2).tolist()} reply_rate={reply:.2f}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/toy/v1")
    ap.add_argument("--train", type=int, default=2000)
    ap.add_argument("--val", type=int, default=200)
    ap.add_argument("--seed0", type=int, default=0)
    a = ap.parse_args()
    out = Path(a.out)
    train = write_dataset(out / "train", range(a.seed0, a.seed0 + a.train))
    val = write_dataset(out / "val", range(a.seed0 + a.train, a.seed0 + a.train + a.val))
    print(summarize("train", train))
    print(summarize("val", val))


if __name__ == "__main__":
    main()
