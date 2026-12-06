"""Sizes and indices of the observation vector. Shared between the environment and the
world model. See docs/design.md.
"""
from env.messages import FLOAT_BITS, Region

N_SLOTS = 4
EGO_DIM = 4
SLOT_DIM = 5
CORE_DIM = EGO_DIM + N_SLOTS * SLOT_DIM
N_REGIONS = len(Region)
VIEW_DIM = N_SLOTS * SLOT_DIM
REGION_MSG_DIM = 9 + VIEW_DIM
MSG_DIM = N_REGIONS * REGION_MSG_DIM
OBS_DIM = CORE_DIM + MSG_DIM
VIEW_BITS = FLOAT_BITS * VIEW_DIM

OBS_CORE = slice(0, CORE_DIM)
OBS_MSG = slice(CORE_DIM, OBS_DIM)

# Ego block indices.
EGO_DIST, EGO_PROGRESS, EGO_SPEED, EGO_STOPPED = 0, 1, 2, 3
# Offsets within one slot.
SLOT_PRESENT, SLOT_DIST, SLOT_SPEED, SLOT_APPROACH, SLOT_TTC = 0, 1, 2, 3, 4
# Slices relative to one region's message block.
MSG_INTENT_STATUS = slice(0, 3)
MSG_INTENT = slice(3, 6)
MSG_VIEW_STATUS = slice(6, 9)
MSG_VIEW = slice(9, 9 + VIEW_DIM)


def split_obs(obs):
    """Split into (core, msg) along the last axis; works for batched arrays/tensors."""
    return obs[..., OBS_CORE], obs[..., OBS_MSG]


def region_msg_slice(region: Region) -> slice:
    start = CORE_DIM + int(region) * REGION_MSG_DIM
    return slice(start, start + REGION_MSG_DIM)
