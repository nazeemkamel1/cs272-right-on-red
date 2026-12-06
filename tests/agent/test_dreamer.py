import torch

from agent.world_model.data import SequenceSampler
from agent.world_model.dreamer import DreamerModel, load
from agent.world_model.interface import GAMMA, encode_message, no_message
from agent.world_model.model import ModelConfig, WorldModelNet
from agent.world_model.rssm import RSSMConfig
from agent.world_model.toy_data import generate_episode
from env.intent import N_INTENT_CLASSES, Intent
from env.messages import Region, Reply, RequestKind, Status
from env.observation import CORE_DIM, N_REGIONS

CFG = ModelConfig(rssm=RSSMConfig(deter=32, n_cat=4, n_class=4, hidden=32), head_hidden=32)
B = 5


def make_model(seed=0):
    torch.manual_seed(seed)
    return DreamerModel(WorldModelNet(CFG), "cpu")


def make_batch():
    eps = [generate_episode(s) for s in range(20)]
    return SequenceSampler(eps, seq_len=12, batch_size=B, seed=0, device="cpu").sample()


def reply_block():
    rep = Reply(status=Status.CONTENT, intent=Intent.STRAIGHT)
    return torch.from_numpy(encode_message({(Region.NEAR, RequestKind.INTENT): rep}))[None].repeat(B, 1)


def test_observe_matches_observe_sequence():
    m, b = make_model(), make_batch()
    torch.manual_seed(4)
    roll = m.rssm.observe_sequence(b)
    torch.manual_seed(4)
    state = m.initial_state(B)
    for t in range(b.obs.shape[1]):
        if t > 0:
            state = m.record_action(state, b.prev_action[:, t])
        state = m.observe(state, b.obs[:, t], b.msg[:, t])
        assert torch.allclose(state.d, roll.d[:, t], atol=1e-6), t
        assert torch.equal(state.s, roll.s[:, t])
        assert torch.equal(state.post_logits, roll.post_logits[:, t])


def test_observe_accepts_numpy_and_keeps_shapes():
    m = make_model()
    state = m.observe(m.initial_state(B), torch.zeros(B, CORE_DIM).numpy(), no_message(B).numpy())
    assert state.d.shape == (B, 32) and state.s.shape == (B, 4, 4)
    assert state.obs.shape == (B, CORE_DIM) and not state.first.any()


def test_update_message_with_no_message_changes_nothing():
    m, b = make_model(), make_batch()
    state = m.observe(m.initial_state(B), b.obs[:, 0], no_message(B))
    again = m.update_message(state, no_message(B))
    assert torch.equal(again.post_logits, state.post_logits)
    assert torch.equal(again.d, state.d)


def test_update_message_changes_posterior_but_not_time():
    m, b = make_model(), make_batch()
    with torch.no_grad():
        m.rssm.post_net[0].weight[:, -32:] *= 30
    state = m.observe(m.initial_state(B), b.obs[:, 0], no_message(B))
    new = m.update_message(state, reply_block())
    assert not torch.equal(new.post_logits, state.post_logits)
    assert torch.equal(new.d, state.d) and torch.equal(new.s_nomsg, state.s_nomsg)


def test_message_probs_ignore_the_current_reply():
    m, b = make_model(), make_batch()
    state = m.observe(m.initial_state(B), b.obs[:, 0], no_message(B))
    p = m.message_probs(state)
    assert p.shape == (B, N_REGIONS, N_INTENT_CLASSES)
    assert torch.allclose(p.sum(-1), torch.ones(B, N_REGIONS))
    assert torch.equal(p, m.message_probs(m.update_message(state, reply_block())))


def test_imagine_trajectory_shapes():
    m, b = make_model(), make_batch()
    state = m.observe(m.initial_state(B), b.obs[:, 0], no_message(B))
    N, K, H = 6, 3, 7
    out = m.imagine_trajectory(state, torch.randint(0, 3, (B, N, H)), K)
    assert out["obs"].shape == (B, N, K, H, CORE_DIM)
    assert out["reward"].shape == out["term_prob"].shape == (B, N, K, H)


def test_imagine_is_finite_and_follows_the_return_formula():
    m, b = make_model(), make_batch()
    state = m.observe(m.initial_state(B), b.obs[:, 0], no_message(B))
    seqs = torch.randint(0, 3, (6, 7))
    ret = m.imagine(state, seqs, 3)
    assert ret.shape == (B, 6, 3) and ret.dtype == torch.float32 and torch.isfinite(ret).all()

    # Replace the heads with fixed outputs: reward 1 each step, end certain at step 2.
    # Steps 0, 1 and 2 count (the ending step too), nothing after.
    m.imagine_trajectory = lambda st, a, k, keys=None: {
        "reward": torch.ones(B, 6, k, 7),
        "term_prob": torch.tensor([0, 0, 1.0, 0, 0, 0, 0]).expand(B, 6, k, 7)}
    ret = m.imagine(state, seqs, 3)
    assert torch.allclose(ret, torch.full_like(ret, 1 + GAMMA + GAMMA ** 2))


def test_load_reads_the_training_checkpoint(tmp_path):
    from dataclasses import asdict
    net = WorldModelNet(CFG)
    torch.save({"model": net.state_dict(), "config": asdict(CFG), "step": 0}, tmp_path / "m.pt")
    m = load(tmp_path / "m.pt", "cpu")
    assert m.rssm.cfg == CFG.rssm
