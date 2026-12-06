"""The request decision as a gymnasium environment.

One step: ask nobody, the near region or the far region (intent request); fold the reply into
the world model's belief; let the planner pick the driving action; step the simulator.
Reward is the driving reward minus c when a request was made. The world model and the planner
are frozen.

The step loop repeats what agent/driving.py run_episode does for one decision.
"""
import gymnasium
import numpy as np
import torch

from agent.planner.mpc import plan
from env.gap_driver import GapDriver
from env.messages import Region, RequestKind
from env.observation import EGO_DIM, EGO_STOPPED, MSG_DIM, split_obs
from env.right_on_red_env import RightOnRedEnv

C_MIN, C_MAX = 0.001, 0.3
ACTION_REGIONS = {1: Region.NEAR, 2: Region.FAR}


def scale_log_c(c):
    """log10(c) scaled so that [C_MIN, C_MAX] maps to [-1, 1]."""
    lo, hi = np.log10(C_MIN), np.log10(C_MAX)
    return float((np.log10(c) - (lo + hi) / 2) / ((hi - lo) / 2))


class RequestEnv(gymnasium.Env):
    def __init__(self, model, c=None, n_seqs=64, horizon=30, n_samples=8, scripted_stop=False,
                 base_seed=0):
        """c=None draws a log-uniform c each episode; a number fixes it."""
        self.model = model
        self.fixed_c = c
        self.n_seqs, self.horizon, self.n_samples = n_seqs, horizon, n_samples
        self.scripted_stop = scripted_stop
        self.base_seed = base_seed
        self.n_resets = 0
        self.sim = RightOnRedEnv()
        self.driver = GapDriver("none")
        rssm = model.rssm.cfg
        self.obs_dim = rssm.deter + rssm.n_cat * rssm.n_class + EGO_DIM + MSG_DIM + 1
        self.observation_space = gymnasium.spaces.Box(-np.inf, np.inf, (self.obs_dim,), np.float32)
        self.action_space = gymnasium.spaces.Discrete(3)

    def _features(self):
        probs = self.state.post_logits.softmax(-1).flatten()
        parts = [self.state.d[0], probs, torch.as_tensor(self.core[:EGO_DIM], dtype=torch.float32),
                 torch.as_tensor(self.last_msg, dtype=torch.float32),
                 torch.tensor([scale_log_c(self.c)], dtype=torch.float32)]
        return torch.cat([p.float().cpu() for p in parts]).numpy()

    def _observe(self, obs):
        """Posterior update on a new simulator observation."""
        self.obs = obs
        self.core, msg = split_obs(obs)
        self.state = self.model.observe(self.state, self.core[None], msg[None])

    def _skip_to_stop(self, reward, terminated, truncated, info):
        """With scripted_stop, the gap driver drives until the stop rule is met."""
        while self.scripted_stop and self.obs[EGO_STOPPED] < 0.5 and not (terminated or truncated):
            action = self.driver.act(self.sim, self.obs)
            self.state = self.model.record_action(self.state, action)
            obs, r, terminated, truncated, info = self.sim.step(action)
            reward += r
            self._observe(obs)
        return reward, terminated, truncated, info

    def reset(self, seed=None, options=None):
        if seed is None:
            seed = self.base_seed + self.n_resets
        self.n_resets += 1
        torch.manual_seed(seed)
        self.gen = torch.Generator().manual_seed(seed)
        rng = np.random.default_rng(seed)
        self.c = self.fixed_c if self.fixed_c is not None else float(
            np.exp(rng.uniform(np.log(C_MIN), np.log(C_MAX))))
        self.driver.reset()
        obs, _ = self.sim.reset(seed=seed)
        self.state = self.model.initial_state()
        self.last_msg = split_obs(obs)[1]
        self.drive_return, self.decisions, self.requests = 0.0, 0, 0
        self._observe(obs)
        reward, terminated, truncated, info = self._skip_to_stop(0.0, False, False, {})
        self.drive_return += reward  # the scripted approach is free and cannot end the episode
        return self._features(), {}

    def step(self, action):
        action = int(action)
        if action:
            self.sim.request(ACTION_REGIONS[action], RequestKind.INTENT)
            self.requests += 1
        self.last_msg = split_obs(self.sim.observe())[1]
        if action:
            self.state = self.model.update_message(self.state, self.last_msg[None])
        drive, _ = plan(self.model, self.state, self.n_seqs, self.horizon, self.n_samples, self.gen)
        self.decisions += 1
        self.state = self.model.record_action(self.state, drive)
        obs, reward, terminated, truncated, info = self.sim.step(drive)
        self._observe(obs)
        reward, terminated, truncated, info = self._skip_to_stop(reward, terminated, truncated, info)
        self.drive_return += reward
        cost = self.c if action else 0.0
        info = dict(info)
        info["drive_reward"] = reward
        if terminated or truncated:
            info["episode"] = {
                "drive_return": self.drive_return, "return": self.drive_return - self.c * self.requests,
                "requests": self.requests, "bits": info["bits"], "decisions": self.decisions,
                "success": float(info["arrived"]), "collision": float(info["crashed"]),
                "time": info["time"], "c": self.c,
            }
        return self._features(), reward - cost, terminated, truncated, info
