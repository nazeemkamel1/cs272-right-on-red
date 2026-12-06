"""The trained RSSM behind the WorldModel interface: one step at a time, plus imagination."""
from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import torch
from torch import Tensor

from agent.world_model.interface import ACTION_IDLE, GAMMA, default_device, no_message
from agent.world_model.model import ModelConfig, WorldModelNet
from agent.world_model.rssm import RSSMConfig
from env.observation import CORE_DIM


@dataclass(frozen=True)
class State:
    d: Tensor            # [B, deter]
    s: Tensor            # [B, n_cat, n_class]  posterior sample, includes this step's message
    s_nomsg: Tensor      # [B, n_cat, n_class]  posterior sample without this step's message
    post_logits: Tensor  # [B, n_cat, n_class]
    obs: Tensor          # [B, CORE_DIM]  this step's observation, kept to redo the posterior
    last_action: Tensor  # [B] int64, the action taken after this step
    first: Tensor        # [B] bool, True until the first observe


def load(path, device=None) -> "DreamerModel":
    """Load a checkpoint written by experiments/train_world_model.py."""
    device = device or default_device()
    ckpt = torch.load(path, map_location="cpu")
    cfg = ckpt["config"]
    net = WorldModelNet(ModelConfig(**{**cfg, "rssm": RSSMConfig(**cfg["rssm"])}))
    net.load_state_dict(ckpt["model"])
    return DreamerModel(net, device)


class DreamerModel:
    def __init__(self, net: WorldModelNet, device=None):
        self.device = torch.device(device or default_device())
        self.net = net.to(self.device).eval()
        self.rssm = net.rssm

    def _tensor(self, x) -> Tensor:
        return torch.as_tensor(np.asarray(x) if not torch.is_tensor(x) else x,
                               dtype=torch.float32, device=self.device)

    @torch.no_grad()
    def initial_state(self, batch_size: int = 1) -> State:
        cfg, dev = self.rssm.cfg, self.device
        z = torch.zeros(batch_size, cfg.n_cat, cfg.n_class, device=dev)
        return State(
            d=torch.zeros(batch_size, cfg.deter, device=dev), s=z, s_nomsg=z, post_logits=z,
            obs=torch.zeros(batch_size, CORE_DIM, device=dev),
            last_action=torch.full((batch_size,), ACTION_IDLE, dtype=torch.long, device=dev),
            first=torch.ones(batch_size, dtype=torch.bool, device=dev))

    @torch.no_grad()
    def observe(self, state: State, obs, msg) -> State:
        obs, msg = self._tensor(obs), self._tensor(msg)
        d = self.rssm.step_deter(state.d, state.s, state.last_action, state.first)
        post = self.rssm.post_logits(d, obs, msg)
        post_nomsg = self.rssm.post_logits(d, obs, no_message(len(obs), self.device))
        # Same sampling order as observe_sequence.
        s = self.rssm.sample(post)
        s_nomsg = self.rssm.sample(post_nomsg)
        return State(d, s, s_nomsg, post, obs, torch.full_like(state.last_action, ACTION_IDLE),
                     torch.zeros_like(state.first))

    @torch.no_grad()
    def update_message(self, state: State, msg) -> State:
        post = self.rssm.post_logits(state.d, state.obs, self._tensor(msg))
        return replace(state, s=self.rssm.sample(post), post_logits=post)

    def record_action(self, state: State, action) -> State:
        action = torch.as_tensor(action, dtype=torch.long, device=self.device)
        return replace(state, last_action=action.expand_as(state.last_action).clone())

    @torch.no_grad()
    def message_probs(self, state: State) -> Tensor:
        return self.net.message_logits(state.d, state.s_nomsg).softmax(-1)

    @torch.no_grad()
    def imagine_trajectory(self, state: State, actions: Tensor, n_samples: int,
                           keys=("obs", "reward", "term_prob")) -> dict[str, Tensor]:
        """Roll the prior forward from the current posterior, K sampled futures per sequence.

        actions is int64 [B, N, H]. Entry h of the outputs is the step after action h.
        Returns obs [B, N, K, H, CORE_DIM], reward [B, N, K, H], term_prob [B, N, K, H]
        (only the heads named in keys).
        """
        actions = torch.as_tensor(actions, dtype=torch.long, device=self.device)
        B, N, H = actions.shape
        K = n_samples
        d = state.d[:, None, None].expand(B, N, K, -1).reshape(B * N * K, -1)
        # Each future starts from its own sample of the posterior, so the futures cover what
        # the model still does not know (for example a hidden car's intent).
        logits = state.post_logits[:, None, None].expand(B, N, K, *state.s.shape[1:])
        s = self.rssm.sample(logits.reshape(B * N * K, *state.s.shape[1:]))
        a = actions[:, :, None].expand(B, N, K, H).reshape(B * N * K, H)
        ds, ss = [], []
        for h in range(H):
            d, s = self.rssm.imagine_step(d, s, a[:, h])
            ds.append(d)
            ss.append(s)
        # The heads run once on all steps together.
        out = self.net.predict(torch.stack(ds, 1), torch.stack(ss, 1), keys)
        return {k: v.reshape(B, N, K, H, *v.shape[2:]) for k, v in out.items()}

    @torch.no_grad()
    def imagine(self, state: State, action_seqs, n_samples: int) -> Tensor:
        """Discounted imagined return, float32 [B, N, K].

        sum_h gamma^h * prod_{j<h}(1 - p_term_j) * r_h. The reward at the step that ends the
        episode counts and nothing after it does, so a predicted crash (about -5) and a
        predicted arrival (about +1) are told apart by the reward alone.
        """
        seqs = torch.as_tensor(action_seqs, dtype=torch.long, device=self.device)
        B = state.d.shape[0]
        out = self.imagine_trajectory(state, seqs[None].expand(B, -1, -1), n_samples,
                                      ("reward", "term_prob"))
        reward, term = out["reward"], out["term_prob"]
        alive = torch.cumprod(1 - term, dim=-1)
        alive = torch.cat([torch.ones_like(alive[..., :1]), alive[..., :-1]], -1)
        gamma = GAMMA ** torch.arange(reward.shape[-1], device=self.device)
        return (gamma * alive * reward).sum(-1).float()
