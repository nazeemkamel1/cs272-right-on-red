"""Run one driving episode with the planner on the real environment.

Driver does one decision at a time (observe, ask, plan, step). run_episode loops it with a
function that picks the requests, and the request environment loops it with the learned
request policy, so the two cannot drift apart.

Once the planner picks FASTER the ego keeps going to the end of the episode. The logged
driver never starts and then stops again inside the intersection, so the world model's
predictions there are not reliable, and replanning every step made the ego creep forward.
"""
import time

import numpy as np
import torch

from agent.planner.mpc import plan
from env.gap_driver import GapDriver
from env.messages import Region, RequestKind
from env.observation import EGO_STOPPED, split_obs
from agent.world_model.interface import ACTION_FASTER

# Planner settings used by evaluate, sweep and request training.
N_SEQS, HORIZON, N_SAMPLES = 32, 50, 16


def never(env, state, rng):
    return []


def ask_both_regions(env, state, rng):
    return [(Region.NEAR, RequestKind.INTENT), (Region.FAR, RequestKind.INTENT)]


def ask_at_random(env, state, rng):
    """None, near or far with equal chance."""
    pick = int(rng.integers(3))
    return [] if pick == 0 else [(Region(pick - 1), RequestKind.INTENT)]


class Driver:
    """One episode, one decision per call to step()."""

    def __init__(self, env, model, n_seqs=N_SEQS, horizon=HORIZON, n_samples=N_SAMPLES,
                 scripted_stop=True, wait_actions=(0,)):
        self.env, self.model = env, model
        self.n_seqs, self.horizon, self.n_samples = n_seqs, horizon, n_samples
        self.scripted_stop, self.wait_actions = scripted_stop, wait_actions
        self.script = GapDriver("none")

    def reset(self, seed):
        torch.manual_seed(seed)
        self.gen = torch.Generator().manual_seed(seed)
        self.script.reset()
        self.state = self.model.initial_state()
        self.committed, self.commit_step, self.steps = False, -1, 0
        self.decisions, self.plan_time = 0, 0.0
        self.last_msg = None
        obs, _ = self.env.reset(seed=seed)
        self._observe(obs)

    def _observe(self, obs):
        self.obs = obs
        self.core, msg = split_obs(obs)
        self.state = self.model.observe(self.state, self.core[None], msg[None])
        if self.last_msg is None:
            self.last_msg = msg

    @property
    def scripted(self):
        """True while the gap driver's approach and stop is still in control."""
        return self.scripted_stop and self.obs[EGO_STOPPED] < 0.5

    @property
    def deciding(self):
        """True when the next step is a planner decision, where requests can be made."""
        return not self.scripted and not self.committed

    def step(self, requests=()):
        """Act once. requests is the list of (region, kind) to ask first; it is only used
        when deciding. Returns reward, terminated, truncated, info."""
        if self.scripted:
            action = self.script.act(self.env, self.obs)
        elif self.committed:
            action = ACTION_FASTER
        else:
            for region, kind in requests:
                self.env.request(region, kind)
            self.last_msg = split_obs(self.env.observe())[1]
            if requests:
                self.state = self.model.update_message(self.state, self.last_msg[None])
            t0 = time.perf_counter()
            action, _ = plan(self.model, self.state, self.n_seqs, self.horizon, self.n_samples,
                             self.gen, self.wait_actions)
            self.plan_time += time.perf_counter() - t0
            self.decisions += 1
            if action == ACTION_FASTER:
                self.committed, self.commit_step = True, self.steps
        self.state = self.model.record_action(self.state, action)
        obs, reward, terminated, truncated, info = self.env.step(action)
        self.steps += 1
        self._observe(obs)
        return reward, terminated, truncated, info


def run_episode(env, model, pick_requests, seed, n_seqs=N_SEQS, horizon=HORIZON,
                n_samples=N_SAMPLES, scripted_stop=False, wait_actions=(0,)):
    """One episode. pick_requests(env, state, rng) returns the (region, kind) list to ask this step.

    With scripted_stop the gap driver's approach and stop is used until the stop rule is met,
    and requests are only made once the planner is in control. After the planner first picks
    FASTER it keeps FASTER and nothing more is asked.
    Returns a dict of statistics. The return does not include any request cost.
    commit_step is the step where the planner went, or -1 if it never did.
    """
    rng = np.random.default_rng(seed)
    d = Driver(env, model, n_seqs, horizon, n_samples, scripted_stop, wait_actions)
    d.reset(seed)
    total = 0.0
    while True:
        requests = pick_requests(env, d.state, rng) if d.deciding else ()
        reward, terminated, truncated, info = d.step(requests)
        total += reward
        if terminated or truncated:
            return {
                "return": total, "crashed": float(info["crashed"]), "arrived": float(info["arrived"]),
                "time": info["time"], "violation": float(info["stop_violation"]),
                "requests": len(info["requests"]), "bits": info["bits"],
                "decisions": d.decisions, "plan_time": d.plan_time, "commit_step": d.commit_step,
            }
