"""Intent labels. Shared between the environment and the world model. See docs/design.md."""
from enum import IntEnum


class Intent(IntEnum):
    RIGHT = 0
    STRAIGHT = 1
    LEFT = 2


EMPTY_CLASS = 3  # 4th class of region-level labels/predictions: "no car there"
N_INTENT_CLASSES = 4
