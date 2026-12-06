"""Closed-loop evaluation of the planner on the toy simulator.

Usage: python -m experiments.run_planner --model models/toy2_b.pt --episodes 200 --seed 0
"""
import argparse
import time

import numpy as np
import torch

from agent.planner.mpc import plan
from agent.world_model.dreamer import load
from agent.world_model.interface import ACTION_FASTER, ACTION_IDLE, no_message
from agent.world_model.toy_data import ToyEnv
from env.messages import Region
from env.observation import split_obs

WAIT_STEPS = 70  # the wait rule goes only after this many steps (14 s)


def run_planner(model, env, seed, ask, args, gen):
    """One episode with the planner. ask is a list of regions to query every step."""
    obs = env.reset(seed)
    state = model.initial_state()
    ret, requests, decisions, plan_time = 0.0, 0, 0, 0.0
    while True:
        core, _ = split_obs(obs)
        state = model.observe(state, core[None], no_message(1))
        if env.t < args.idle_steps:
            action = ACTION_IDLE
        else:
            for r in ask:
                env.request(Region(r))
                requests += 1
            if ask:
                state = model.update_message(state, env.message[None])
            t0 = time.perf_counter()
            action, _ = plan(model, state, args.n_seqs, args.horizon, args.n_samples, gen)
            plan_time += time.perf_counter() - t0
            decisions += 1
        state = model.record_action(state, action)
        obs, r, term, trunc, outcome = env.step(action)
        ret += r
        if term or trunc:
            return ret, outcome, env.t, requests, decisions, plan_time


def run_rule(env, seed, rule, idle_steps):
    obs = env.reset(seed)
    ret = 0.0
    while True:
        core, _ = split_obs(obs)
        visible = core[4] > 0  # first slot present flag
        if env.t < idle_steps:
            action = ACTION_IDLE
        elif rule == "go":
            action = ACTION_FASTER
        else:  # wait: go when no car is visible and WAIT_STEPS have passed
            action = ACTION_FASTER if (not visible and env.t >= WAIT_STEPS) else ACTION_IDLE
        obs, r, term, trunc, outcome = env.step(action)
        ret += r
        if term or trunc:
            return ret, outcome, env.t, 0, 0, 0.0


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="models/toy2_b.pt")
    ap.add_argument("--episodes", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n_seqs", type=int, default=500)
    ap.add_argument("--horizon", type=int, default=30)
    ap.add_argument("--n_samples", type=int, default=8)
    ap.add_argument("--idle_steps", type=int, default=25,
                    help="steps every method waits before it may act, so the car is close")
    args = ap.parse_args(argv)

    torch.set_num_threads(4)
    model = load(args.model, "cpu")
    env = ToyEnv()
    seeds = [args.seed * 100000 + 900000 + i for i in range(args.episodes)]
    methods = {
        "planner, no requests": lambda s, g: run_planner(model, env, s, [], args, g),
        "planner, ask both regions": lambda s, g: run_planner(model, env, s, [0, 1], args, g),
        "wait rule (no car visible, t>=70)": lambda s, g: run_rule(env, s, "wait", args.idle_steps),
        "always go (after idle)": lambda s, g: run_rule(env, s, "go", args.idle_steps),
    }
    print(f"model {args.model}  episodes {args.episodes}  n_seqs {args.n_seqs}  "
          f"horizon {args.horizon}  n_samples {args.n_samples}  idle_steps {args.idle_steps}")
    print(f"{'method':36s} {'return':>7s} {'crash':>6s} {'success':>8s} {'steps':>6s} "
          f"{'req/ep':>7s} {'dec/s':>7s}")
    for name, fn in methods.items():
        gen = torch.Generator().manual_seed(args.seed)
        rows = np.array([fn(s, gen) for s in seeds], dtype=float)
        dec_s = rows[:, 4].sum() / rows[:, 5].sum() if rows[:, 5].sum() > 0 else float("nan")
        print(f"{name:36s} {rows[:, 0].mean():7.3f} {(rows[:, 1] == 2).mean():6.3f} "
              f"{(rows[:, 1] == 1).mean():8.3f} {rows[:, 2].mean():6.1f} "
              f"{rows[:, 3].mean():7.2f} {dec_s:7.1f}")


if __name__ == "__main__":
    main()
