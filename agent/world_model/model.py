"""World model: the RSSM plus prediction heads, and the training loss."""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from agent.world_model.data import Batch
from agent.world_model.losses import balanced_kl, symexp, symlog
from agent.world_model.rssm import RSSM, RSSMConfig, mlp
from env.intent import N_INTENT_CLASSES
from env.observation import CORE_DIM, N_REGIONS


@dataclass(frozen=True)
class ModelConfig:
    rssm: RSSMConfig = RSSMConfig()
    head_hidden: int = 256
    free_nats: float = 1.0
    kl_scale: float = 1.0


class WorldModelNet(nn.Module):
    def __init__(self, cfg: ModelConfig = ModelConfig()):
        super().__init__()
        self.cfg = cfg
        self.rssm = RSSM(cfg.rssm)
        f, h = self.rssm.feat_dim, cfg.head_hidden
        self.obs_head = mlp([f, h, h, CORE_DIM])
        self.reward_head = mlp([f, h, h, 1])
        self.term_head = mlp([f, h, h, 1])
        self.msg_head = mlp([f, h, h, N_REGIONS * N_INTENT_CLASSES])

    def message_logits(self, d: Tensor, s_nomsg: Tensor) -> Tensor:
        # Uses the state from before this step's reply, otherwise it would copy the reply.
        out = self.msg_head(self.rssm.features(d, s_nomsg))
        return out.unflatten(-1, (N_REGIONS, N_INTENT_CLASSES))

    def predict(self, d: Tensor, s: Tensor) -> dict[str, Tensor]:
        feat = self.rssm.features(d, s)
        return {
            "obs": symexp(self.obs_head(feat)),
            "reward": symexp(self.reward_head(feat).squeeze(-1)),
            "term_prob": torch.sigmoid(self.term_head(feat).squeeze(-1)),
        }

    def loss(self, batch: Batch) -> tuple[Tensor, dict[str, float]]:
        roll = self.rssm.observe_sequence(batch)
        feat = self.rssm.features(roll.d, roll.s)
        valid = batch.mask.float()
        n_valid = valid.sum().clamp(min=1)
        not_first = valid * (~batch.is_first).float()
        n_not_first = not_first.sum().clamp(min=1)

        obs_err = (self.obs_head(feat) - symlog(batch.obs)).square().sum(-1)
        obs = (obs_err * valid).sum() / n_valid

        reward_err = (self.reward_head(feat).squeeze(-1) - symlog(batch.reward)).square()
        reward = (reward_err * not_first).sum() / n_not_first

        term_err = F.binary_cross_entropy_with_logits(
            self.term_head(feat).squeeze(-1), batch.terminated.float(), reduction="none")
        term = (term_err * not_first).sum() / n_not_first

        logits = self.message_logits(roll.d, roll.s_nomsg)
        target = torch.where(batch.mask[..., None], batch.labels["msg_intent"], -1)
        n_msg = (target >= 0).sum()
        # Summing and dividing by the count keeps the loss at 0 when nothing is supervised.
        msg = F.cross_entropy(logits.reshape(-1, N_INTENT_CLASSES), target.reshape(-1),
                              ignore_index=-1, reduction="sum") / n_msg.clamp(min=1)
        correct = ((logits.argmax(-1) == target) & (target >= 0)).sum()

        kl_loss, kl_value = balanced_kl(
            self.rssm.probs(roll.post_logits), self.rssm.probs(roll.prior_logits),
            self.cfg.free_nats)
        kl = (kl_loss * valid).sum() / n_valid

        total = obs + reward + term + msg + self.cfg.kl_scale * kl
        metrics = {
            "loss": total.item(), "obs": obs.item(), "reward": reward.item(),
            "term": term.item(), "msg": msg.item(),
            "kl": ((kl_value * valid).sum() / n_valid).item(),
            "msg_acc": (correct / n_msg.clamp(min=1)).item(), "n_msg": float(n_msg.item()),
        }
        return total, metrics
