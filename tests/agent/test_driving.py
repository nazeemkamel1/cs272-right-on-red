import math

import torch

from agent.driving import Driver, ask_at_random, ask_both_regions, never, run_episode
from agent.world_model.dreamer import DreamerModel
from agent.world_model.model import ModelConfig, WorldModelNet
from agent.world_model.rssm import RSSMConfig
from agent.world_model.interface import ACTION_FASTER
from env.messages import INTENT_BITS, Region, RequestKind
from env.right_on_red_env import RightOnRedEnv

CFG = ModelConfig(rssm=RSSMConfig(deter=32, n_cat=4, n_class=4, hidden=32), head_hidden=32)


def make_model():
    torch.manual_seed(0)
    return DreamerModel(WorldModelNet(CFG), "cpu")


def run(pick, seed=3, **kwargs):
    return run_episode(RightOnRedEnv(), make_model(), pick, seed, n_seqs=8, horizon=6,
                       n_samples=2, **kwargs)


def test_episode_runs_and_returns_finite_statistics():
    stats = run(never, scripted_stop=True)
    assert all(math.isfinite(v) for v in stats.values())
    assert stats["decisions"] > 0


def test_no_communication_makes_no_requests_and_full_makes_two_per_decision():
    quiet = run(never)
    assert quiet["requests"] == 0 and quiet["bits"] == 0
    full = run(ask_both_regions)
    assert full["requests"] == 2 * full["decisions"]


def test_request_bits_are_counted():
    full = run(ask_both_regions)
    assert full["bits"] == INTENT_BITS * full["requests"] > 0


def test_same_seed_gives_the_same_episode():
    a, b = run(ask_at_random, seed=5), run(ask_at_random, seed=5)
    for key in ("return", "time", "requests", "bits", "decisions"):
        assert a[key] == b[key]


def test_after_the_first_faster_the_ego_keeps_going_and_asks_nothing(monkeypatch):
    # A planner that always goes; the world model is not used for the decision.
    monkeypatch.setattr("agent.driving.plan", lambda *a, **k: (ACTION_FASTER, 0.0))
    env = RightOnRedEnv()
    asked, actions = [], []
    env_request, env_step = env.request, env.step
    env.request = lambda *a: asked.append(a) or env_request(*a)
    env.step = lambda a: actions.append(a) or env_step(a)
    d = Driver(env, make_model(), 8, 6, 2, scripted_stop=True)
    d.reset(3)
    while not d.deciding:
        d.step()
    first = len(actions)
    done = False
    while not done:
        _, term, trunc, _ = d.step([(Region.NEAR, RequestKind.INTENT)])
        done = term or trunc
    assert len(asked) == 1  # only the request made at the deciding step
    assert set(actions[first:]) == {ACTION_FASTER}
    assert d.commit_step >= 0 and d.decisions == 1
