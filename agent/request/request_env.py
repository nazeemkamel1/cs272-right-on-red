"""The request decision as a gymnasium environment.

One step is one waiting-phase decision: ask nobody, the near region or the far region (intent
request); fold the reply into the world model's belief; let the planner pick the driving action;
step the simulator. Reward is the driving reward minus c when a request was made. The world
model and the planner are frozen.

The scripted approach is skipped inside reset. When the planner picks FASTER it stays committed,
so the rest of the episode runs inside that same step call and its rewards are summed in.
The simulator work is done by agent/driving.py Driver, the same code run_episode uses.
"""
import gymnasium
import numpy as np
import torch

from agent.driving import HORIZON, N_SAMPLES, N_SEQS, Driver
from env.messages import Region, RequestKind
from env.observation import EGO_DIM, MSG_DIM
from env.right_on_red_env import RightOnRedEnv

C_MIN, C_MAX = 0.001, 0.3
ACTION_REGIONS = {1: Region.NEAR, 2: Region.FAR}


def scale_log_c(c):
    """log10(c) scaled so that [C_MIN, C_MAX] maps to [-1, 1]."""
    lo, hi = np.log10(C_MIN), np.log10(C_MAX)
    return float((np.log10(c) - (lo + hi) / 2) / ((hi - lo) / 2))


class RequestEnv(gymnasium.Env):
    def __init__(self, model, c=None, n_seqs=N_SEQS, horizon=HORIZON, n_samples=N_SAMPLES,
                 scripted_stop=True, base_seed=0):
        """c=None draws a log-uniform c each episode; a number fixes it."""
        self.model = model
        self.fixed_c = c
        self.base_seed = base_seed
        self.n_resets = 0
        self.sim = RightOnRedEnv()
        self.driver = Driver(self.sim, model, n_seqs, horizon, n_samples, scripted_stop)
        rssm = model.rssm.cfg
        self.obs_dim = rssm.deter + rssm.n_cat * rssm.n_class + EGO_DIM + MSG_DIM + 1
        self.observation_space = gymnasium.spaces.Box(-np.inf, np.inf, (self.obs_dim,), np.float32)
        self.action_space = gymnasium.spaces.Discrete(3)

    def _features(self):
        d = self.driver
        probs = d.state.post_logits.softmax(-1).flatten()
        parts = [d.state.d[0], probs, torch.as_tensor(d.core[:EGO_DIM], dtype=torch.float32),
                 torch.as_tensor(d.last_msg, dtype=torch.float32),
                 torch.tensor([scale_log_c(self.c)], dtype=torch.float32)]
        return torch.cat([p.float().cpu() for p in parts]).numpy()

    def reset(self, seed=None, options=None):
        explicit = seed is not None
        if seed is None:
            seed = self.base_seed + self.n_resets
        self.n_resets += 1
        rng = np.random.default_rng(seed)
        self.c = self.fixed_c if self.fixed_c is not None else float(
            np.exp(rng.uniform(np.log(C_MIN), np.log(C_MAX))))
        self.drive_return, self.requests = 0.0, 0
        # The scripted approach is free. In the rare case it ends the episode (a crash before
        # the stop line), that episode is dropped and the next seed is used.
        while True:
            self.driver.reset(seed)
            ended = False
            while not self.driver.deciding and not ended:
                r, terminated, truncated, _ = self.driver.step()
                self.drive_return += r
                ended = terminated or truncated
            if not ended:
                return self._features(), {}
            seed += 100003
            self.drive_return = 0.0

    def step(self, action):
        action = int(action)
        d = self.driver
        requests = [(ACTION_REGIONS[action], RequestKind.INTENT)] if action else []
        self.requests += len(requests)
        reward, terminated, truncated, info = d.step(requests)
        # After the commit nothing is left to decide: run to the end of the episode.
        while d.committed and not (terminated or truncated):
            r, terminated, truncated, info = d.step()
            reward += r
        self.drive_return += reward
        info = dict(info)
        info["drive_reward"] = reward
        if terminated or truncated:
            info["episode"] = {
                "drive_return": self.drive_return, "return": self.drive_return - self.c * self.requests,
                "requests": self.requests, "bits": info["bits"], "decisions": d.decisions,
                "success": float(info["arrived"]), "collision": float(info["crashed"]),
                "time": info["time"], "c": self.c,
            }
        cost = self.c if action else 0.0
        return self._features(), reward - cost, terminated, truncated, info
