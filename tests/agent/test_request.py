import numpy as np
import pytest
import torch
import gymnasium

from agent.request.ppo import Policy, load_policy, save_policy, train
from agent.request.request_env import C_MAX, C_MIN, RequestEnv
from agent.world_model.dreamer import DreamerModel
from agent.world_model.model import ModelConfig, WorldModelNet
from agent.world_model.rssm import RSSMConfig
from env.messages import INTENT_BITS

CFG = ModelConfig(rssm=RSSMConfig(deter=32, n_cat=4, n_class=4, hidden=32), head_hidden=32)


def make_env(c=None):
    torch.manual_seed(0)
    model = DreamerModel(WorldModelNet(CFG), "cpu")
    return RequestEnv(model, c, n_seqs=8, horizon=6, n_samples=2)


def test_observation_size_and_reward_of_a_request():
    # The same seed and planner randomness, so the driving reward is identical.
    quiet, asking = make_env(0.05), make_env(0.05)
    obs, _ = quiet.reset(seed=4)
    assert obs.shape == (quiet.obs_dim,) == (32 + 16 + 4 + 58 + 1,)
    asking.reset(seed=4)
    _, r0, *_ = quiet.step(0)
    _, r1, *_ = asking.step(1)
    assert r1 == pytest.approx(r0 - 0.05)


def test_requests_and_bits_are_counted(monkeypatch):
    # An always-wait planner, so the episode lasts for many decisions.
    monkeypatch.setattr("agent.driving.plan", lambda *a, **k: (0, 0.0))
    e = make_env(0.01)
    e.reset(seed=1)
    for a in (1, 0, 2, 2):
        _, _, term, trunc, info = e.step(a)
        assert not (term or trunc)
    assert len(info["requests"]) == 3 and info["bits"] == 3 * INTENT_BITS
    while not (term or trunc):
        _, _, term, trunc, info = e.step(1)
    ep = info["episode"]
    assert ep["requests"] == len(info["requests"]) and ep["bits"] == info["bits"]


def test_fixed_c_is_kept_and_drawn_c_is_in_range():
    fixed = make_env(0.02)
    for s in range(3):
        fixed.reset(seed=s)
        assert fixed.c == 0.02
    drawn = make_env(None)
    cs = []
    for s in range(20):
        drawn.reset(seed=s)
        cs.append(drawn.c)
    assert C_MIN <= min(cs) and max(cs) <= C_MAX and len(set(cs)) > 1


class FakeEnv(gymnasium.Env):
    """Ask (action 1) on the first step to get +1; episodes last 5 steps."""
    def __init__(self):
        self.t = 0

    def reset(self, seed=None, options=None):
        self.t = 0
        return np.zeros(6, np.float32), {}

    def step(self, a):
        self.t += 1
        done = self.t >= 5
        info = {"episode": {"return": 1.0, "requests": 1, "success": 1.0, "collision": 0.0}} if done else {}
        return np.full(6, self.t, np.float32), float(a == 1), done, False, info


def test_ppo_runs_updates_with_finite_loss():
    policy = Policy(6)
    rows = []
    train([FakeEnv(), FakeEnv()], policy, 64, rows.append, n_steps=16, minibatches=2)
    assert len(rows) == 2 and all(np.isfinite(r["loss"]) for r in rows)


def test_policy_save_and_load(tmp_path):
    policy = Policy(6)
    save_policy(policy, tmp_path / "p.pt")
    again = load_policy(tmp_path / "p.pt")
    obs = torch.randn(6)
    assert torch.equal(policy.actor(obs), again.actor(obs))


def test_request_env_with_no_requests_matches_run_episode_never():
    from agent.driving import never, run_episode
    from env.right_on_red_env import RightOnRedEnv
    torch.manual_seed(0)
    model = DreamerModel(WorldModelNet(CFG), "cpu")
    e = RequestEnv(model, 0.05, n_seqs=8, horizon=6, n_samples=2)
    e.reset(seed=7)
    term = trunc = False
    while not (term or trunc):
        _, _, term, trunc, info = e.step(0)
    ref = run_episode(RightOnRedEnv(), model, never, 7, 8, 6, 2, scripted_stop=True)
    assert info["episode"]["drive_return"] == pytest.approx(ref["return"])
    assert info["episode"]["decisions"] == ref["decisions"]
