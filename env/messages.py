"""Request and reply types. Shared between the environment and the world model.

See docs/design.md.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum

import numpy as np

from env.intent import Intent


class Region(IntEnum):
    NEAR = 0
    FAR = 1


class RequestKind(IntEnum):
    INTENT = 0
    VIEW = 1


class Status(IntEnum):
    NOT_ASKED = 0
    EMPTY = 1
    CONTENT = 2


INTENT_BITS = 2
FLOAT_BITS = 32


@dataclass(frozen=True)
class Reply:
    status: Status = Status.NOT_ASKED
    intent: Intent | None = None
    view: np.ndarray | None = None
    bits: int = 0
