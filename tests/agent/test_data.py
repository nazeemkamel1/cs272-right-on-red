import numpy as np
import torch

from agent.world_model.data import SequenceSampler, load_episodes
from agent.world_model.interface import ACTION_IDLE
from agent.world_model.toy_data import generate_episode, write_dataset
from env.observation import CORE_DIM, MSG_DIM, N_REGIONS


def _eps(n=6):
    return [generate_episode(s) for s in range(n)]


def test_load_episodes(tmp_path):
    write_dataset(tmp_path, range(3))
    eps = load_episodes(tmp_path)
    assert len(eps) == 3 and eps[0]["obs"].dtype == np.float32


def test_batch_shapes_and_dtypes():
    b = SequenceSampler(_eps(), seq_len=12, batch_size=4, seed=0, device=torch.device("cpu")).sample()
    B, L = 4, 12
    assert b.obs.shape == (B, L, CORE_DIM) and b.obs.dtype == torch.float32
    assert b.msg.shape == (B, L, MSG_DIM) and b.msg.dtype == torch.float32
    assert b.prev_action.dtype == torch.int64 and b.reward.dtype == torch.float32
    for t in (b.terminated, b.is_first, b.mask):
        assert t.shape == (B, L) and t.dtype == torch.bool
    assert b.labels["true_intent"].shape == (B, L, N_REGIONS) and b.labels["true_intent"].dtype == torch.int64
    assert b.labels["msg_intent"].shape == (B, L, N_REGIONS)
    assert b.labels["outcome"].shape == (B, L)
    assert b.is_first[:, 0].all() and not b.is_first[:, 1:].any()
    assert (b.prev_action[:, 0] == ACTION_IDLE).all() and (b.reward[:, 0] == 0).all()


def test_alignment_and_padding():
    eps = [generate_episode(1)]
    T = len(eps[0]["action"])
    s = SequenceSampler(eps, seq_len=T + 10, batch_size=64, seed=0, device=torch.device("cpu"))
    b = s.sample()
    ep = eps[0]
    checked = 0
    for i in range(64):
        n = int(b.mask[i].sum())
        start = T + 1 - n
        assert b.mask[i, :n].all() and not b.mask[i, n:].any()
        assert not b.obs[i, n:].any() and not b.msg[i, n:].any() and not b.reward[i, n:].any()
        assert torch.equal(b.obs[i, :n], torch.from_numpy(ep["obs"][start:, :CORE_DIM]))
        if start > 0 and n > 1:
            assert b.prev_action[i, 1] == ep["action"][start]
            assert b.reward[i, 1] == ep["reward"][start]
            checked += 1
        if start + n - 1 == T:
            assert b.terminated[i, n - 1] == ep["terminated"][-1]
    assert checked > 0 and (b.mask.sum(1) < T + 10).all()


def test_reproducible():
    a = SequenceSampler(_eps(), 16, 8, seed=3, device=torch.device("cpu")).sample()
    b = SequenceSampler(_eps(), 16, 8, seed=3, device=torch.device("cpu")).sample()
    assert torch.equal(a.obs, b.obs) and torch.equal(a.prev_action, b.prev_action)


def test_inputs_never_use_privileged_arrays():
    clean, dirty = _eps(), _eps()
    rng = np.random.default_rng(0)
    for e in dirty:
        for k in ("true_intent", "true_intent_slots", "lead_id"):
            e[k] = rng.integers(-5, 50, e[k].shape).astype(e[k].dtype)
    a = SequenceSampler(clean, 20, 8, seed=1, device=torch.device("cpu")).sample()
    b = SequenceSampler(dirty, 20, 8, seed=1, device=torch.device("cpu")).sample()
    for f in ("obs", "msg", "prev_action", "reward", "terminated", "is_first", "mask"):
        assert torch.equal(getattr(a, f), getattr(b, f)), f


def test_padded_labels_are_minus_one():
    eps = [generate_episode(1)]
    T = len(eps[0]["action"])
    b = SequenceSampler(eps, seq_len=T + 10, batch_size=64, seed=0, device=torch.device("cpu")).sample()
    pad = ~b.mask
    assert pad.any()
    assert (b.labels["true_intent"][pad] == -1).all()
    assert (b.labels["msg_intent"][pad] == -1).all()
    assert (b.labels["outcome"][pad] == 0).all()


def test_windows_never_start_on_last_observation():
    s = SequenceSampler(_eps(), seq_len=16, batch_size=64, seed=0, device=torch.device("cpu"))
    for _ in range(50):
        b = s.sample()
        assert not b.terminated[:, 0].any()
        assert (b.mask.sum(1) >= 2).all()
