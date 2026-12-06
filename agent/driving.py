"""Run one driving episode with the planner on the real environment.

The caller passes a function that picks the requests for each planning step, so the same
loop serves the fixed baselines here and the learned request policy later.
"""
import time

import numpy as np
import torch

from agent.planner.mpc import plan
from env.gap_driver import GapDriver
from env.messages import Region, RequestKind
from env.observation import EGO_STOPPED, split_obs


def never(env, state, rng):
    return []


def ask_both_regions(env, state, rng):
    return [(Region.NEAR, RequestKind.INTENT), (Region.FAR, RequestKind.INTENT)]


def ask_at_random(env, state, rng):
    """None, near or far with equal chance."""
    pick = int(rng.integers(3))
    return [] if pick == 0 else [(Region(pick - 1), RequestKind.INTENT)]


def run_episode(env, model, pick_requests, seed, n_seqs=64, horizon=30, n_samples=8,
                scripted_stop=False, wait_actions=(0,)):
    """One episode. pick_requests(env, state, rng) returns the (region, kind) list to ask this step.

    With scripted_stop the gap driver's approach and stop is used until the stop rule is met,
    and requests are only made once the planner is in control.
    Returns a dict of statistics. The return does not include any request cost.
    """
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    rng = np.random.default_rng(seed)
    driver = GapDriver("none")
    obs, _ = env.reset(seed=seed)
    driver.reset()
    state = model.initial_state()
    total, decisions, plan_time = 0.0, 0, 0.0
    while True:
        core, msg = split_obs(obs)
        state = model.observe(state, core[None], msg[None])
        if scripted_stop and obs[EGO_STOPPED] < 0.5:
            action = driver.act(env, obs)
        else:
            requests = pick_requests(env, state, rng)
            for region, kind in requests:
                env.request(region, kind)
            if requests:
                state = model.update_message(state, split_obs(env.observe())[1][None])
            t0 = time.perf_counter()
            action, _ = plan(model, state, n_seqs, horizon, n_samples, gen, wait_actions)
            plan_time += time.perf_counter() - t0
            decisions += 1
        state = model.record_action(state, action)
        obs, reward, terminated, truncated, info = env.step(action)
        total += reward
        if terminated or truncated:
            return {
                "return": total, "crashed": float(info["crashed"]), "arrived": float(info["arrived"]),
                "time": info["time"], "violation": float(info["stop_violation"]),
                "requests": len(info["requests"]), "bits": info["bits"],
                "decisions": decisions, "plan_time": plan_time,
            }
