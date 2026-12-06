"""Run the world model checks on held-out episodes and save the plots.

Usage: python -m experiments.check_world_model --model models/toy_rssm.pt \
           --data data/toy/v1/val --out models/toy_checks
"""
import argparse
import json
from pathlib import Path

import torch

from agent.world_model import checks
from agent.world_model.data import load_episodes
from agent.world_model.dreamer import load


def fmt(x):
    return "n/a" if x is None else f"{x:.3f}"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="models/toy_rssm.pt")
    ap.add_argument("--data", default="data/toy/v1/val")
    ap.add_argument("--out", default="models/toy_checks")
    ap.add_argument("--device", default="cpu", choices=["cpu", "mps"])
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)

    torch.manual_seed(args.seed)
    model = load(args.model, args.device)
    eps = load_episodes(Path(args.data))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    res = {}
    res["heldout"] = checks.heldout_errors(model, eps)
    res["open_loop"] = checks.open_loop(model, eps, out / "open_loop.png")
    res["futures"] = checks.future_test(model, eps)
    res["messages"] = checks.message_check(model, eps)
    res["belief"] = checks.belief_plot(model, eps, out / "belief.png")
    with open(out / "checks.json", "w") as f:
        json.dump(res, f, indent=2)

    h, o, fu, ms = res["heldout"], res["open_loop"], res["futures"], res["messages"]
    print(f"\n1. Held-out error (symlog, per step; {len(eps)} episodes)")
    print(f"   obs     model {h['obs']:.4f}   mean baseline {h['obs_baseline']:.4f}")
    print(f"   reward  model {h['reward']:.4f}   mean baseline {h['reward_baseline']:.4f}")
    print(f"\n2. Open loop (10 observed, 20 imagined, {o['n_episodes']} episodes): obs error {fmt(o['obs_err'])}")
    print(f"\n3. 200 futures from a hidden car ({fu['n_states']} states)")
    print(f"   true straight share among these states: {fmt(fu['true_straight_share'])}")
    print(f"   data-based target for no reply: {fmt(fu['no_reply_target'])} "
          f"(car seen within the horizon after step {fu['target_step']}, none seen before)")
    print(f"   {'condition':16s} {'P(car appears)':>15s} {'P(straight|car)':>16s} {'(loose rule)':>13s}")
    for name, c in fu["conditions"].items():
        print(f"   {name:16s} {fmt(c['car_share']):>15s} {fmt(c['straight_share']):>16s} "
              f"{fmt(c['straight_share_loose']):>13s}")
    print("\n4. Message head on a repeat intent request")
    print(f"   {'case':8s} {'n':>6s} {'acc4':>7s} {'acc3':>7s} {'mean P(true)':>13s}")
    for name, c in ms.items():
        print(f"   {name:8s} {c['n']:6d} {fmt(c['acc4']):>7s} {fmt(c['acc3']):>7s} {fmt(c['p_true']):>13s}")
    print(f"\nPlots and checks.json written to {out}")


if __name__ == "__main__":
    main()
