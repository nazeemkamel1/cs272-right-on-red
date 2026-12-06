import numpy as np
import torch

from agent.planner.mpc import plan, sample_sequences
from agent.world_model.interface import ACTION_FASTER, ACTION_IDLE, ACTION_SLOWER
from agent.world_model.toy_data import ToyEnv, generate_episode
from env.messages import Region


class FakeModel:
    """imagine returns 3 minus the first action, so SLOWER is best with score 3."""
    device = torch.device("cpu")

    def imagine(self, state, action_seqs, n_samples):
        r = 3.0 - action_seqs[:, 0].float()
        return r[None, :, None].expand(1, -1, n_samples).clone()


def test_plan_picks_best_first_action_and_score():
    action, score = plan(FakeModel(), None, n_seqs=50, horizon=10, n_samples=4,
                         generator=torch.Generator().manual_seed(0))
    assert action == ACTION_SLOWER
    assert score == 3.0


def test_sequences_shape_range_and_constants():
    seqs = sample_sequences(100, 30, torch.Generator().manual_seed(0))
    assert seqs.shape == (100, 30) and seqs.dtype == torch.int64
    assert seqs.min() >= 0 and seqs.max() <= 2
    for a in (ACTION_SLOWER, ACTION_IDLE, ACTION_FASTER):
        assert (seqs == a).all(1).any()


def test_plan_is_deterministic_given_generator():
    a = sample_sequences(100, 30, torch.Generator().manual_seed(3))
    b = sample_sequences(100, 30, torch.Generator().manual_seed(3))
    c = sample_sequences(100, 30, torch.Generator().manual_seed(4))
    assert torch.equal(a, b) and not torch.equal(a, c)


def test_env_reproduces_generated_episode():
    env = ToyEnv()
    n_requests = 0
    for seed in range(40):
        ep = generate_episode(seed)
        env.reset(seed)
        T = len(ep["action"])
        for t in range(T + 1):
            for r in range(2):
                if ep["req_mask"][t, r, 0]:
                    env.request(Region(r))
                    n_requests += 1
            assert np.array_equal(env.obs(), ep["obs"][t]), (seed, t)
            if t == T:
                break
            obs, reward, term, trunc, outcome = env.step(int(ep["action"][t]))
            assert reward == ep["reward"][t] and term == ep["terminated"][t]
            assert trunc == ep["truncated"][t] and outcome == ep["outcome"][t]
    assert n_requests > 0


def test_env_replies_by_region():
    from agent.world_model.toy_data import ToyConfig
    from env.intent import Intent
    from env.messages import Status
    from agent.world_model.toy_data import ToySim
    sim = ToySim(ToyConfig(), (60.0, 8.0, Intent.LEFT))
    assert sim.reply(Region.FAR).status == Status.CONTENT and sim.reply(Region.FAR).intent == Intent.LEFT
    assert sim.reply(Region.NEAR).status == Status.EMPTY
