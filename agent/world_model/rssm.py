"""Recurrent state-space model core: a GRU memory plus a categorical latent per step.

No heads or losses here. Training and planning code import this file.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from agent.world_model.data import Batch
from agent.world_model.interface import N_ACTIONS, no_message
from env.observation import CORE_DIM, MSG_DIM


@dataclass(frozen=True)
class RSSMConfig:
    deter: int = 256        # GRU size
    n_cat: int = 16         # number of categorical latents
    n_class: int = 16       # classes per categorical
    hidden: int = 256       # MLP width
    unimix: float = 0.01    # uniform mixing so no class has probability 0


@dataclass(frozen=True)
class Rollout:
    d: Tensor             # [B, L, deter]
    s: Tensor             # [B, L, n_cat, n_class]  posterior sample
    s_nomsg: Tensor       # [B, L, n_cat, n_class]  posterior sample without this step's message
    prior_logits: Tensor  # [B, L, n_cat, n_class]
    post_logits: Tensor   # [B, L, n_cat, n_class]


def mlp(sizes: list[int]) -> nn.Sequential:
    layers = []
    for i, (a, b) in enumerate(zip(sizes[:-1], sizes[1:])):
        layers.append(nn.Linear(a, b))
        if i < len(sizes) - 2:
            layers.append(nn.SiLU())
    return nn.Sequential(*layers)


class RSSM(nn.Module):
    def __init__(self, cfg: RSSMConfig = RSSMConfig()):
        super().__init__()
        self.cfg = cfg
        h, z = cfg.hidden, cfg.n_cat * cfg.n_class
        self.feat_dim = cfg.deter + z
        self.obs_enc = nn.Sequential(mlp([CORE_DIM, h, h]), nn.SiLU())
        # The NOT_ASKED status bits inside the block already say "no message".
        self.msg_enc = nn.Sequential(nn.Linear(MSG_DIM, h), nn.SiLU())
        self.gru_in = nn.Sequential(nn.Linear(z + N_ACTIONS, h), nn.SiLU())
        self.gru = nn.GRUCell(h, cfg.deter)
        self.prior_net = mlp([cfg.deter, h, z])
        self.post_net = mlp([cfg.deter + h + h, h, z])

    def step_deter(self, d_prev: Tensor, s_prev: Tensor, action_prev: Tensor,
                   first: Tensor | None = None) -> Tensor:
        """One GRU step. Where `first` is True the previous d, s and action are zeroed,
        which marks an episode start."""
        a = F.one_hot(action_prev, N_ACTIONS).float()
        if first is not None:
            keep = (~first).float()
            d_prev, s_prev = d_prev * keep[:, None], s_prev * keep[:, None, None]
            a = a * keep[:, None]
        x = self.gru_in(torch.cat([s_prev.flatten(-2), a], -1))
        return self.gru(x, d_prev)

    def prior_logits(self, d: Tensor) -> Tensor:
        return self.prior_net(d).unflatten(-1, (self.cfg.n_cat, self.cfg.n_class))

    def post_logits(self, d: Tensor, obs: Tensor, msg: Tensor) -> Tensor:
        x = torch.cat([d, self.obs_enc(obs), self.msg_enc(msg)], -1)
        return self.post_net(x).unflatten(-1, (self.cfg.n_cat, self.cfg.n_class))

    def probs(self, logits: Tensor) -> Tensor:
        u = self.cfg.unimix
        return (1 - u) * logits.softmax(-1) + u / self.cfg.n_class

    def sample(self, logits: Tensor) -> Tensor:
        p = self.probs(logits)
        # Inverse-CDF sampling; much faster on CPU than torch.multinomial for big batches.
        u = torch.rand(*p.shape[:-1], 1, device=p.device)
        idx = (p.detach().cumsum(-1) < u).sum(-1).clamp(max=self.cfg.n_class - 1)
        one_hot = F.one_hot(idx, self.cfg.n_class).to(p.dtype)
        return one_hot + (p - p.detach())

    def features(self, d: Tensor, s: Tensor) -> Tensor:
        return torch.cat([d, s.flatten(-2)], -1)

    def observe_sequence(self, batch: Batch) -> Rollout:
        B, L = batch.obs.shape[:2]
        dev = batch.obs.device
        cfg = self.cfg
        d = torch.zeros(B, cfg.deter, device=dev)
        s = torch.zeros(B, cfg.n_cat, cfg.n_class, device=dev)
        empty = no_message(B, dev)
        out = {k: [] for k in ("d", "s", "s_nomsg", "prior", "post")}
        for t in range(L):
            d = self.step_deter(d, s, batch.prev_action[:, t], batch.is_first[:, t])
            post = self.post_logits(d, batch.obs[:, t], batch.msg[:, t])
            post_nomsg = self.post_logits(d, batch.obs[:, t], empty)
            s = self.sample(post)
            out["d"].append(d)
            out["s"].append(s)
            out["s_nomsg"].append(self.sample(post_nomsg))
            out["prior"].append(self.prior_logits(d))
            out["post"].append(post)
        stack = {k: torch.stack(v, 1) for k, v in out.items()}
        return Rollout(stack["d"], stack["s"], stack["s_nomsg"], stack["prior"], stack["post"])

    def imagine_step(self, d: Tensor, s: Tensor, action: Tensor) -> tuple[Tensor, Tensor]:
        d_next = self.step_deter(d, s, action)
        return d_next, self.sample(self.prior_logits(d_next))
