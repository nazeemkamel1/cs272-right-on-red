"""Random-shooting MPC over the WorldModel interface."""
from __future__ import annotations

import torch

from agent.world_model.interface import ACTION_FASTER, ACTION_IDLE, ACTION_SLOWER, N_ACTIONS

SWITCH_PROB = 0.2  # while waiting, a sequence picks a new action with this chance each step


def sample_sequences(n_seqs: int, horizon: int, generator=None, device="cpu",
                     wait_actions=(ACTION_SLOWER, ACTION_IDLE)) -> torch.Tensor:
    """int64 [n_seqs, horizon] of speed actions.

    Every sequence is "wait, then go": a waiting part of SLOWER/IDLE actions held for a few steps,
    then FASTER until the end. wait_actions are the actions allowed while waiting (the last one is
    used for the "idle for k steps" rows). This matches the toy, where the turn cannot be undone once it
    starts, and it keeps the plans in the kind of action sequences the model was trained on.
    The first rows are the constant sequences (all SLOWER, all IDLE, all FASTER) and "idle for k
    steps, then FASTER" for every k, so the main candidates are always tried.
    """
    fixed = [torch.full((horizon,), a) for a in (ACTION_SLOWER, ACTION_IDLE, ACTION_FASTER)]
    for k in range(1, horizon):
        seq = torch.full((horizon,), ACTION_FASTER)
        seq[:k] = wait_actions[-1]
        fixed.append(seq)
    fixed = torch.stack(fixed)[:n_seqs]
    n_rand = n_seqs - len(fixed)
    if n_rand <= 0:
        return fixed.to(device)
    # Waiting actions, held until a switch.
    picks = torch.tensor(wait_actions)[torch.randint(len(wait_actions), (n_rand, horizon),
                                                     generator=generator)]
    switch = torch.rand(n_rand, horizon, generator=generator) < SWITCH_PROB
    switch[:, 0] = True
    last = torch.cummax(torch.where(switch, torch.arange(horizon), 0), dim=1).values
    rand = picks.gather(1, last)
    go_at = torch.randint(horizon, (n_rand, 1), generator=generator)
    rand = torch.where(torch.arange(horizon) >= go_at, ACTION_FASTER, rand)
    return torch.cat([fixed, rand]).to(device)


def plan(model, state, n_seqs: int = 500, horizon: int = 30, n_samples: int = 8, generator=None,
         wait_actions=(ACTION_SLOWER, ACTION_IDLE)):
    """Pick the best sequence by mean imagined return. Returns (first action, score).

    The score is the best mean return, so it can be used as V(state).
    """
    seqs = sample_sequences(n_seqs, horizon, generator, model.device, wait_actions)
    returns = model.imagine(state, seqs, n_samples)  # [B, N, K]
    scores = returns[0].mean(-1)
    best = int(scores.argmax())
    return int(seqs[best, 0]), float(scores[best])
