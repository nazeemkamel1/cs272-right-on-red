import torch

from agent.planner.mpc import plan, sample_sequences
from agent.world_model.interface import ACTION_FASTER, ACTION_IDLE, ACTION_SLOWER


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
