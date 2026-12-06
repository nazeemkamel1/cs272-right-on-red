"""Episode loader and sequence sampler for world-model training."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from agent.world_model.interface import ACTION_IDLE, default_device
from env.observation import split_obs


def load_episodes(split_dir: Path) -> list[dict[str, np.ndarray]]:
    """Load every ep_*.npz file in a folder."""
    out = []
    for p in sorted(Path(split_dir).glob("ep_*.npz")):
        with np.load(p) as z:
            out.append({k: z[k] for k in z.files})
    return out


@dataclass(frozen=True)
class Batch:
    """Index t is observation t of the window. prev_action and reward are what led to obs t."""
    obs: torch.Tensor          # [B, L, CORE_DIM] float32
    msg: torch.Tensor          # [B, L, MSG_DIM] float32
    prev_action: torch.Tensor  # [B, L] int64, IDLE where is_first
    reward: torch.Tensor       # [B, L] float32, 0 where is_first
    terminated: torch.Tensor   # [B, L] bool, obs t is terminal
    is_first: torch.Tensor     # [B, L] bool, only window index 0
    mask: torch.Tensor         # [B, L] bool, valid (non-padded) steps
    labels: dict               # privileged/eval only: true_intent, msg_intent, outcome


def _shift_right(a, first_value):
    """Put first_value in front of a, so entry t of the result is what led to obs t."""
    first = np.array([first_value], a.dtype)
    return np.concatenate([first, a])


def _aligned(ep: dict) -> dict[str, np.ndarray]:
    """Per-observation arrays (length T+1).

    An episode has T steps and T+1 observations. Action, reward, terminated and outcome
    belong to steps, so they are shifted by one to line up with the observation they led to.
    """
    core, msg = split_obs(ep["obs"])
    return {
        "obs": core,
        "msg": msg,
        "prev_action": _shift_right(ep["action"], ACTION_IDLE),
        "reward": _shift_right(ep["reward"], 0),
        "terminated": _shift_right(ep["terminated"], False),
        "outcome": _shift_right(ep["outcome"], 0),
        "true_intent": ep["true_intent"],
        "msg_intent": ep["msg_intent"],
    }


class SequenceSampler:
    def __init__(self, episodes, seq_len: int = 32, batch_size: int = 16, seed: int = 0,
                 device=None):
        self.eps = [_aligned(e) for e in episodes]
        self.L = seq_len
        self.B = batch_size
        self.rng = np.random.default_rng(seed)
        self.device = device or default_device()

    def sample(self) -> Batch:
        B, L = self.B, self.L
        out = {k: [] for k in self.eps[0]}
        mask = np.zeros((B, L), bool)
        for b in range(B):
            ep = self.eps[int(self.rng.integers(len(self.eps)))]
            n_obs = len(ep["obs"])
            # Never start on the last observation: that gives a one-step window that is terminal.
            start = int(self.rng.integers(n_obs - 1))
            # Windows that run past the end of the episode are padded. Inputs get zeros, labels get -1.
            n = min(L, n_obs - start)
            mask[b, :n] = True
            for k, a in ep.items():
                fill = -1 if k in ("true_intent", "msg_intent") else 0
                window = np.full((L,) + a.shape[1:], fill, a.dtype)
                window[:n] = a[start:start + n]
                out[k].append(window)
        t = {k: torch.from_numpy(np.stack(v)) for k, v in out.items()}

        is_first = torch.zeros(B, L, dtype=torch.bool)
        is_first[:, 0] = True
        # The first step of a window has no known previous action or reward.
        t["prev_action"] = t["prev_action"].long()
        t["prev_action"][:, 0] = ACTION_IDLE
        t["reward"][:, 0] = 0

        dev = self.device
        labels = {
            "true_intent": t["true_intent"].long().to(dev),
            "msg_intent": t["msg_intent"].long().to(dev),
            "outcome": t["outcome"].long().to(dev),
        }
        return Batch(
            obs=t["obs"].to(dev),
            msg=t["msg"].to(dev),
            prev_action=t["prev_action"].to(dev),
            reward=t["reward"].to(dev),
            terminated=t["terminated"].to(dev),
            is_first=is_first.to(dev),
            mask=torch.from_numpy(mask).to(dev),
            labels=labels,
        )
