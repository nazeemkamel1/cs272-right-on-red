"""Intent labels. Shared between the environment and the world model. See docs/design.md."""
from enum import IntEnum


class Intent(IntEnum):
    RIGHT = 0
    STRAIGHT = 1
    LEFT = 2


EMPTY_CLASS = 3  # 4th class of region-level labels/predictions: "no car there"
N_INTENT_CLASSES = 4


def intent_from_corners(entry: int, exit: int) -> Intent:
    """Intent of a car that enters at corner `entry` and leaves at corner `exit`."""
    d = (exit - entry) % 4
    if d == 0:
        raise ValueError("entry and exit corner are the same")
    return {1: Intent.LEFT, 2: Intent.STRAIGHT, 3: Intent.RIGHT}[d]


def exit_corner_for(entry: int, intent: Intent) -> int:
    """Corner a car leaves at, given where it entered and what it intends to do."""
    return (entry + {Intent.LEFT: 1, Intent.STRAIGHT: 2, Intent.RIGHT: 3}[intent]) % 4
