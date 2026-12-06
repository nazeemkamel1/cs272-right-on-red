import dataclasses

import torch

from agent.world_model.data import SequenceSampler
from agent.world_model.model import ModelConfig, WorldModelNet
from agent.world_model.rssm import RSSMConfig
from agent.world_model.toy_data import generate_episode
from env.intent import Intent
from env.messages import Region, Reply, RequestKind, Status
from env.observation import CORE_DIM, N_REGIONS
from agent.world_model.interface import encode_message
from env.intent import N_INTENT_CLASSES

CFG = ModelConfig(rssm=RSSMConfig(deter=32, n_cat=4, n_class=4, hidden=32), head_hidden=32)
KEYS = {"loss", "obs", "reward", "term", "msg", "kl", "msg_acc", "n_msg",
        "msg_acc_known", "n_known", "msg_acc_first", "n_first", "msg_acc_empty", "n_empty"}


def episodes(n=30):
    return [generate_episode(s) for s in range(n)]


def make_batch(seed=0, n=8):
    return SequenceSampler(episodes(n), seq_len=16, batch_size=8, seed=seed, device="cpu").sample()


def make_model(seed=0):
    torch.manual_seed(seed)
    return WorldModelNet(CFG)


def run_loss(model, batch, seed=1):
    torch.manual_seed(seed)
    return model.loss(batch)


def padded_batch():
    batch = make_batch()
    assert not batch.mask.all()
    return batch


def test_loss_is_finite_with_all_metrics():
    loss, m = run_loss(make_model(), make_batch())
    assert loss.ndim == 0 and torch.isfinite(loss)
    assert set(m) == KEYS
    assert all(isinstance(v, float) and v == v for v in m.values())


def test_gradients_reach_every_parameter():
    model = make_model()
    loss, _ = run_loss(model, make_batch())
    loss.backward()
    for name, p in model.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), name


def test_padded_steps_are_ignored():
    model, batch = make_model(), padded_batch()
    base, _ = run_loss(model, batch)
    pad = ~batch.mask
    obs, msg = batch.obs.clone(), batch.msg.clone()
    reward, term = batch.reward.clone(), batch.terminated.clone()
    obs[pad] = 50.0
    msg[pad] = 7.0
    reward[pad] = 99.0
    term[pad] = True
    garbage = dataclasses.replace(batch, obs=obs, msg=msg, reward=reward, terminated=term)
    other, _ = run_loss(model, garbage)
    assert torch.allclose(base, other)


def test_first_step_reward_is_ignored():
    model, batch = make_model(), make_batch()
    _, m1 = run_loss(model, batch)
    reward = batch.reward.clone()
    reward[:, 0] = 5.0
    _, m2 = run_loss(model, dataclasses.replace(batch, reward=reward))
    assert m1["reward"] == m2["reward"]


def test_no_intent_replies_gives_zero_message_loss():
    model, batch = make_model(), make_batch()
    labels = dict(batch.labels, msg_intent=torch.full_like(batch.labels["msg_intent"], -1))
    loss, m = run_loss(model, dataclasses.replace(batch, labels=labels))
    assert m["msg"] == 0.0 and m["n_msg"] == 0 and m["msg_acc"] == 0.0
    assert torch.isfinite(loss)
    loss.backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters())


def test_message_head_reads_the_state_before_the_reply():
    model, batch = make_model(), make_batch()
    t = 4
    reply = Reply(status=Status.CONTENT, intent=Intent.LEFT)
    block = torch.from_numpy(encode_message({(Region.NEAR, RequestKind.INTENT): reply}))
    msg = batch.msg.clone()
    msg[:, t] = block
    other = dataclasses.replace(batch, msg=msg)

    def logits_at_t(b):
        torch.manual_seed(3)
        roll = model.rssm.observe_sequence(b)
        return model.message_logits(roll.d, roll.s_nomsg)[:, t]

    assert not torch.equal(batch.msg[:, t], msg[:, t])
    assert torch.allclose(logits_at_t(batch), logits_at_t(other))


def test_message_accuracy_is_split_by_case():
    model, batch = make_model(), make_batch()
    target = torch.full_like(batch.labels["msg_intent"], -1)
    target[:, 2, 0] = 1            # first CONTENT reply
    target[:, 3, 0] = 3            # EMPTY reply
    target[:, 5, 1] = 0            # CONTENT reply after an earlier one
    labels = dict(batch.labels, msg_intent=target)
    _, m = run_loss(model, dataclasses.replace(batch, labels=labels, mask=torch.ones_like(batch.mask)))
    assert (m["n_first"], m["n_empty"], m["n_known"]) == (8, 8, 8)
    assert m["n_msg"] == 24


def test_message_logits_shape_and_predict_keys():
    model, batch = make_model(), make_batch()
    roll = model.rssm.observe_sequence(batch)
    assert model.message_logits(roll.d, roll.s_nomsg).shape == (8, 16, N_REGIONS, N_INTENT_CLASSES)
    out = model.predict(roll.d, roll.s)
    assert out["obs"].shape == (8, 16, CORE_DIM)
    assert out["reward"].shape == (8, 16)
    assert ((out["term_prob"] >= 0) & (out["term_prob"] <= 1)).all()


def test_training_lowers_the_loss():
    # Seen: loss falls to about 0.55 of its start. Accuracy on content replies stays at 0
    # this early (the model only learns to say EMPTY), so only the loss is checked here.
    model = make_model()
    sampler = SequenceSampler(episodes(30), seq_len=16, batch_size=16, seed=0, device="cpu")
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    history = []
    for _ in range(300):
        loss, m = model.loss(sampler.sample())
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 100)
        opt.step()
        history.append(m)
    first = sum(m["loss"] for m in history[:10]) / 10
    last = sum(m["loss"] for m in history[-10:]) / 10
    print(f"loss {first:.3f} -> {last:.3f}")
    assert last < 0.65 * first


def test_msg_scale_changes_total_but_not_msg_metric():
    batch = make_batch()
    base = make_model()
    scaled = make_model()
    scaled.cfg = dataclasses.replace(CFG, msg_scale=5.0)
    t1, m1 = run_loss(base, batch)
    t2, m2 = run_loss(scaled, batch)
    assert m1["msg"] > 0
    assert m1["msg"] == m2["msg"]
    assert t1.item() != t2.item()
