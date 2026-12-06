"""WorldModel interface, shared by the RSSM, the intent-belief model and the simulator stand-in."""
from __future__ import annotations

from typing import Any, Protocol

import numpy as np
import torch
from torch import Tensor

from env.intent import Intent
from env.messages import Region, Reply, RequestKind, Status
from env.observation import (
    MSG_DIM, MSG_INTENT, MSG_INTENT_STATUS, MSG_VIEW, MSG_VIEW_STATUS, REGION_MSG_DIM, VIEW_DIM,
)

GAMMA = 0.99
N_ACTIONS = 3
ACTION_SLOWER, ACTION_IDLE, ACTION_FASTER = 0, 1, 2


def default_device() -> torch.device:
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


class WorldModel(Protocol):
    """States are immutable; every method returns a new state.

    Shapes: obs [B, CORE_DIM] (np or torch); msg [B, MSG_DIM] (all-NOT_ASKED = no message);
    action_seqs int64 [N, H] in {0,1,2}, shared across the state batch.
    """

    device: torch.device

    def initial_state(self, batch_size: int = 1) -> Any:
        """Fresh state for `batch_size` episodes."""

    def observe(self, state: Any, obs, msg) -> Any:
        """Advance one env step (posterior update)."""

    def update_message(self, state: Any, msg) -> Any:
        """Fold in replies within the same step; no time advance.

        msg is the full message block for this step (all replies so far), not just the newest one.
        It replaces the earlier block."""

    def record_action(self, state: Any, action) -> Any:
        """Store a_t for the next `observe`."""

    def imagine(self, state: Any, action_seqs: Tensor, n_samples: int) -> Tensor:
        """float32 [B, N, K]: discounted imagined return per (state, sequence, sample), gamma=0.99."""

    def message_probs(self, state: Any) -> Tensor:
        """float32 [B, N_REGIONS, N_INTENT_CLASSES]: p(reply) over {RIGHT, STRAIGHT, LEFT, EMPTY}.

        Predicted from the state before this step's message is folded in. Its target is the reply
        received at this step. Each region's prediction is made before any reply this step, so it
        is not conditioned on a reply to the other region in the same step."""


def _set_not_asked(blk: np.ndarray) -> None:
    blk[MSG_INTENT_STATUS] = (1.0, 0.0, 0.0)
    blk[MSG_VIEW_STATUS] = (1.0, 0.0, 0.0)


def no_message(batch_size: int = 1, device=None) -> Tensor:
    arr = np.zeros((batch_size, MSG_DIM), dtype=np.float32)
    for b in range(batch_size):
        for r in Region:
            _set_not_asked(arr[b, r * REGION_MSG_DIM:(r + 1) * REGION_MSG_DIM])
    return torch.from_numpy(arr).to(device) if device is not None else torch.from_numpy(arr)


def encode_message(replies: dict[tuple[Region, RequestKind], Reply]) -> np.ndarray:
    """Turn Reply objects into the message block (missing keys = NOT_ASKED)."""
    out = no_message(1)[0].numpy().copy()
    for (region, kind), rep in replies.items():
        blk = out[int(region) * REGION_MSG_DIM:(int(region) + 1) * REGION_MSG_DIM]
        status_sl, payload_sl = ((MSG_INTENT_STATUS, MSG_INTENT) if kind == RequestKind.INTENT
                                 else (MSG_VIEW_STATUS, MSG_VIEW))
        blk[status_sl] = 0.0
        blk[payload_sl] = 0.0
        blk[status_sl.start + int(rep.status)] = 1.0
        if rep.status == Status.CONTENT:
            if kind == RequestKind.INTENT:
                blk[MSG_INTENT.start + int(rep.intent)] = 1.0
            else:
                blk[payload_sl] = np.asarray(rep.view, dtype=np.float32).reshape(VIEW_DIM)
    return out
