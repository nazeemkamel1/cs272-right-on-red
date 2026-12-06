"""Random-shooting MPC over the WorldModel interface."""
from __future__ import annotations

import torch

from agent.world_model.interface import ACTION_FASTER, ACTION_IDLE, ACTION_SLOWER, N_ACTIONS

SWITCH_PROB = 0.2  # a random sequence picks a new action with this chance each step (holds ~5 steps)


def sample_sequences(n_seqs: int, horizon: int, generator=None, device="cpu") -> torch.Tensor:
    """int64 [n_seqs, horizon] of speed actions.

    Random sequences hold an action for a few steps before switching. The first rows are always
    the three constant sequences, then "idle for k steps, then faster" for every k, so a plan that
    waits and then goes is always among the candidates.
    """
    fixed = [torch.full((horizon,), a) for a in (ACTION_SLOWER, ACTION_IDLE, ACTION_FASTER)]
    for k in range(horizon):
        seq = torch.full((horizon,), ACTION_FASTER)
        seq[:k] = ACTION_IDLE
        fixed.append(seq)
    fixed = torch.stack(fixed)[:n_seqs]
    n_rand = n_seqs - len(fixed)
    if n_rand <= 0:
        return fixed.to(device)
    picks = torch.randint(N_ACTIONS, (n_rand, horizon), generator=generator)
    switch = torch.rand(n_rand, horizon, generator=generator) < SWITCH_PROB
    switch[:, 0] = True
    # Each step takes the action drawn at the most recent switch.
    last = torch.cummax(torch.where(switch, torch.arange(horizon), 0), dim=1).values
    rand = picks.gather(1, last)
    return torch.cat([fixed, rand]).to(device)


def plan(model, state, n_seqs: int = 500, horizon: int = 30, n_samples: int = 8, generator=None):
    """Pick the best sequence by mean imagined return. Returns (first action, score).

    The score is the best mean return, so it can be used as V(state).
    """
    seqs = sample_sequences(n_seqs, horizon, generator, model.device)
    returns = model.imagine(state, seqs, n_samples)  # [B, N, K]
    scores = returns[0].mean(-1)
    best = int(scores.argmax())
    return int(seqs[best, 0]), float(scores[best])
