import math

import torch

from agent.world_model.losses import balanced_kl, kl_categorical, symexp, symlog


def probs_from(logits):
    return logits.softmax(-1)


def test_symexp_inverts_symlog():
    x = torch.tensor([-1000.0, -5.0, -0.3, 0.0, 0.3, 5.0, 1000.0])
    assert torch.allclose(symexp(symlog(x)), x, rtol=1e-4, atol=1e-4)


def test_kl_zero_for_same_distribution():
    p = probs_from(torch.randn(3, 4, 5))
    assert torch.allclose(kl_categorical(p, p), torch.zeros(3), atol=1e-6)


def test_kl_positive_and_matches_hand_value():
    p = torch.tensor([[[0.5, 0.5]]])
    q = torch.tensor([[[0.9, 0.1]]])
    expected = 0.5 * math.log(0.5 / 0.9) + 0.5 * math.log(0.5 / 0.1)
    out = kl_categorical(p, q)
    assert out.shape == (1,)
    assert abs(out.item() - expected) < 1e-6
    assert out.item() > 0


def grads(post_logits, prior_logits, **kw):
    loss, _ = balanced_kl(probs_from(post_logits), probs_from(prior_logits), **kw)
    loss.sum().backward()
    return post_logits.grad, prior_logits.grad


def make_logits():
    return (torch.randn(2, 3, 4, requires_grad=True), torch.randn(2, 3, 4, requires_grad=True))


def test_dyn_part_only_trains_prior():
    post, prior = make_logits()
    g_post, g_prior = grads(post, prior, free_nats=0.0, dyn_scale=1.0, rep_scale=0.0)
    assert g_post is None or g_post.abs().max() == 0
    assert g_prior.abs().max() > 0


def test_rep_part_only_trains_posterior():
    post, prior = make_logits()
    g_post, g_prior = grads(post, prior, free_nats=0.0, dyn_scale=0.0, rep_scale=1.0)
    assert g_prior is None or g_prior.abs().max() == 0
    assert g_post.abs().max() > 0


def test_free_nats_floor_has_no_gradient():
    post, prior = make_logits()
    loss, kl = balanced_kl(probs_from(post), probs_from(prior), free_nats=100.0)
    assert torch.allclose(loss, torch.full_like(loss, 100.0))
    assert kl.requires_grad is False and (kl < 100).all()
    loss.sum().backward()
    assert post.grad.abs().max() == 0 and prior.grad.abs().max() == 0
