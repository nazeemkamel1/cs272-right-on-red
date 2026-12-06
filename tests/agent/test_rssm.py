import dataclasses

import numpy as np
import pytest
import torch

from agent.world_model.data import Batch
from agent.world_model.interface import N_ACTIONS, encode_message, no_message
from agent.world_model.rssm import RSSM, RSSMConfig
from env.intent import Intent
from env.messages import Region, Reply, RequestKind, Status
from env.observation import CORE_DIM, MSG_DIM

CFG = RSSMConfig(deter=32, n_cat=4, n_class=4, hidden=32)
B, L = 3, 6


def make_model(seed=0):
    torch.manual_seed(seed)
    return RSSM(CFG)


def make_batch(seed=0):
    g = torch.Generator().manual_seed(seed)
    is_first = torch.zeros(B, L, dtype=torch.bool)
    is_first[:, 0] = True
    return Batch(
        obs=torch.randn(B, L, CORE_DIM, generator=g),
        msg=no_message(B * L).reshape(B, L, MSG_DIM).clone(),
        prev_action=torch.randint(0, N_ACTIONS, (B, L), generator=g),
        reward=torch.zeros(B, L),
        terminated=torch.zeros(B, L, dtype=torch.bool),
        is_first=is_first,
        mask=torch.ones(B, L, dtype=torch.bool),
        labels={},
    )


def run(model, batch, seed=1):
    torch.manual_seed(seed)
    return model.observe_sequence(batch)


def replace(batch, **kw):
    return dataclasses.replace(batch, **kw)


def intent_reply():
    rep = Reply(status=Status.CONTENT, intent=Intent.LEFT)
    return torch.from_numpy(encode_message({(Region.NEAR, RequestKind.INTENT): rep}))


def test_shapes():
    m = make_model()
    r = run(m, make_batch())
    assert r.d.shape == (B, L, CFG.deter)
    for x in (r.s, r.s_nomsg, r.prior_logits, r.post_logits):
        assert x.shape == (B, L, CFG.n_cat, CFG.n_class)
    assert m.features(r.d, r.s).shape == (B, L, m.feat_dim)
    assert m.feat_dim == CFG.deter + CFG.n_cat * CFG.n_class


def test_sample_is_one_hot_with_gradient():
    m = make_model()
    logits = torch.randn(5, CFG.n_cat, CFG.n_class, requires_grad=True)
    s = m.sample(logits)
    d = s.detach()
    assert torch.equal(d.sum(-1), torch.ones(5, CFG.n_cat))
    assert set(d.unique().tolist()) <= {0.0, 1.0}
    (s * torch.randn_like(s)).sum().backward()
    assert logits.grad.abs().sum() > 0


def test_probs_floor():
    m = make_model()
    logits = torch.tensor([[[1e4, -1e4, 0.0, -1e4]] * CFG.n_cat])
    p = m.probs(logits)
    assert p.min() >= CFG.unimix / CFG.n_class - 1e-9
    assert torch.allclose(p.sum(-1), torch.ones(1, CFG.n_cat))


def test_is_first_resets_state():
    m = make_model()
    b = make_batch()
    other = b.prev_action.clone()
    other[:, 0] = (other[:, 0] + 1) % N_ACTIONS
    assert torch.equal(run(m, b).d[:, 0], run(m, replace(b, prev_action=other)).d[:, 0])

    k = 3
    first = b.is_first.clone()
    first[:, k] = True
    r = run(m, replace(b, is_first=first))
    # a reset step is the GRU run on all-zero inputs, whatever came before
    fresh = m.gru(m.gru_in(torch.zeros(B, CFG.n_cat * CFG.n_class + N_ACTIONS)),
                  torch.zeros(B, CFG.deter))
    assert torch.allclose(r.d[:, k], fresh, atol=1e-6)
    b2 = replace(b, obs=torch.randn_like(b.obs), is_first=first)
    assert torch.equal(run(m, b2).d[:, k], r.d[:, k])


def test_prior_never_sees_current_obs_or_msg():
    m = make_model()
    b = make_batch()
    t = 3
    base = run(m, b)
    obs = b.obs.clone()
    obs[:, t] += 1.0
    msg = b.msg.clone()
    msg[:, t] = intent_reply()
    for other in (replace(b, obs=obs), replace(b, msg=msg)):
        r = run(m, other)
        assert torch.equal(r.d[:, :t + 1], base.d[:, :t + 1])
        assert torch.equal(r.prior_logits[:, :t + 1], base.prior_logits[:, :t + 1])
        assert not torch.equal(r.post_logits[:, t], base.post_logits[:, t])


def test_message_reaches_posterior_but_not_nomsg():
    m = make_model()
    b = make_batch()
    t = 2
    msg = b.msg.clone()
    msg[:, t] = intent_reply()
    base, rep = run(m, b), run(m, replace(b, msg=msg))
    assert not torch.equal(base.post_logits[:, t], rep.post_logits[:, t])
    # the no-message posterior at t is just post_logits with an empty block
    direct = m.post_logits(rep.d[:, t], b.obs[:, t], no_message(B))
    same = m.post_logits(base.d[:, t], b.obs[:, t], no_message(B))
    assert torch.equal(direct, same)
    assert torch.equal(rep.d[:, t], base.d[:, t])
    # same seed gives the same sample, so s_nomsg only depends on those logits
    assert torch.equal(rep.s_nomsg[:, t], base.s_nomsg[:, t])


def test_message_is_remembered():
    m = make_model()
    b = make_batch()
    t = 2
    msg = b.msg.clone()
    msg[:, t] = intent_reply()
    # a fresh model only nudges the logits, so the sampled class can match by chance
    with torch.no_grad():
        m.post_net[0].weight[:, -CFG.hidden:] *= 30
    differs = [not torch.equal(run(m, b, k).d[:, t + 1], run(m, replace(b, msg=msg), k).d[:, t + 1])
               for k in range(10)]
    assert any(differs)


def test_imagine_step_ignores_encoders():
    m = make_model()
    d, s = torch.randn(B, CFG.deter), m.sample(torch.randn(B, CFG.n_cat, CFG.n_class))
    a = torch.randint(0, N_ACTIONS, (B,))
    torch.manual_seed(5)
    d1, s1 = m.imagine_step(d, s, a)
    assert d1.shape == (B, CFG.deter) and s1.shape == (B, CFG.n_cat, CFG.n_class)
    with torch.no_grad():
        for p in list(m.obs_enc.parameters()) + list(m.msg_enc.parameters()):
            p.zero_()
    torch.manual_seed(5)
    d2, s2 = m.imagine_step(d, s, a)
    assert torch.equal(d1, d2) and torch.equal(s1, s2)


def test_determinism():
    m = make_model()
    b = make_batch()
    a, a2, c = run(m, b, 7), run(m, b, 7), run(m, b, 8)
    assert torch.equal(a.s, a2.s) and torch.equal(a.s_nomsg, a2.s_nomsg)
    assert not torch.equal(a.s, c.s)


def test_backward_is_finite_everywhere():
    m = make_model()
    r = run(m, make_batch())
    loss = m.features(r.d, r.s).sum() + r.prior_logits.sum() + r.post_logits.sum() + r.s_nomsg.sum()
    loss.backward()
    for name, p in m.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), name
    assert m.gru.weight_hh.grad.abs().sum() > 0
    assert m.prior_net[0].weight.grad.abs().sum() > 0
