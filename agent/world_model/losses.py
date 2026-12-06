"""Small loss helpers for the world model."""
import torch
from torch import Tensor


def symlog(x: Tensor) -> Tensor:
    return torch.sign(x) * torch.log1p(x.abs())


def symexp(x: Tensor) -> Tensor:
    return torch.sign(x) * torch.expm1(x.abs())


def kl_categorical(p: Tensor, q: Tensor) -> Tensor:
    """KL(p || q) in nats. Inputs are probabilities [..., n_cat, n_class]; returns [...]."""
    return (p * (p.log() - q.log())).sum((-2, -1))


def balanced_kl(post: Tensor, prior: Tensor, free_nats: float,
                dyn_scale: float = 0.8, rep_scale: float = 0.2) -> tuple[Tensor, Tensor]:
    """KL balancing with free nats. Returns (loss, plain kl for logging), both [...]."""
    dyn = kl_categorical(post.detach(), prior)
    rep = kl_categorical(post, prior.detach())
    loss = dyn_scale * dyn.clamp(min=free_nats) + rep_scale * rep.clamp(min=free_nats)
    return loss, kl_categorical(post, prior).detach()
