import dataclasses

import numpy as np
import pytest

from env import messages, observation
from env.intent import EMPTY_CLASS, N_INTENT_CLASSES, Intent
from env.messages import FLOAT_BITS, INTENT_BITS, Region, Reply, RequestKind, Status
from env.observation import (
    CORE_DIM, EGO_DIM, MSG_DIM, MSG_INTENT, MSG_INTENT_STATUS, MSG_VIEW,
    MSG_VIEW_STATUS, N_REGIONS, N_SLOTS, OBS_CORE, OBS_DIM, OBS_MSG,
    REGION_MSG_DIM, SLOT_DIM, VIEW_BITS, VIEW_DIM, region_msg_slice, split_obs,
)


def _idx(s):
    return list(range(s.start, s.stop))


def test_enum_values():
    assert [Intent.RIGHT, Intent.STRAIGHT, Intent.LEFT] == [0, 1, 2]
    assert [Region.NEAR, Region.FAR] == [0, 1]
    assert [RequestKind.INTENT, RequestKind.VIEW] == [0, 1]
    assert [Status.NOT_ASKED, Status.EMPTY, Status.CONTENT] == [0, 1, 2]
    assert (INTENT_BITS, FLOAT_BITS) == (2, 32)


def test_intent_classes():
    assert EMPTY_CLASS == 3
    assert N_INTENT_CLASSES == len(Intent) + 1


def test_constants():
    assert (OBS_DIM, CORE_DIM, MSG_DIM, REGION_MSG_DIM) == (82, 24, 58, 29)
    assert (VIEW_DIM, VIEW_BITS, N_SLOTS, EGO_DIM, SLOT_DIM, N_REGIONS) == (20, 640, 4, 4, 5, 2)
    assert observation.SLOT_DIM * N_SLOTS == VIEW_DIM


def test_core_msg_tile_obs():
    assert _idx(OBS_CORE) + _idx(OBS_MSG) == list(range(OBS_DIM))


def test_split_obs_1d_and_batched():
    x = np.arange(82, dtype=np.float32)
    core, msg = split_obs(x)
    assert core.shape == (24,) and msg.shape == (58,)
    assert np.array_equal(core, x[:24]) and np.array_equal(msg, x[24:])
    b = np.arange(3 * 82, dtype=np.float32).reshape(3, 82)
    core, msg = split_obs(b)
    assert core.shape == (3, 24) and msg.shape == (3, 58)
    assert np.array_equal(core, b[:, :24]) and np.array_equal(msg, b[:, 24:])


def test_region_msg_slices():
    near, far = region_msg_slice(Region.NEAR), region_msg_slice(Region.FAR)
    assert (near, far) == (slice(24, 53), slice(53, 82))
    assert len(_idx(near)) == len(_idx(far)) == REGION_MSG_DIM
    assert not set(_idx(near)) & set(_idx(far))
    assert _idx(near) + _idx(far) == _idx(OBS_MSG)


def test_region_block_offsets_tile():
    parts = [MSG_INTENT_STATUS, MSG_INTENT, MSG_VIEW_STATUS, MSG_VIEW]
    assert sum((_idx(p) for p in parts), []) == list(range(REGION_MSG_DIM))
    assert len(_idx(MSG_VIEW)) == VIEW_DIM


def test_field_offsets():
    assert [observation.EGO_DIST, observation.EGO_PROGRESS,
            observation.EGO_SPEED, observation.EGO_STOPPED] == [0, 1, 2, 3]
    assert [observation.SLOT_PRESENT, observation.SLOT_DIST, observation.SLOT_SPEED,
            observation.SLOT_APPROACH, observation.SLOT_TTC] == [0, 1, 2, 3, 4]


def test_reply_default_and_frozen():
    r = Reply()
    assert r.status is Status.NOT_ASKED and r.bits == 0
    assert r.intent is None and r.view is None
    with pytest.raises(dataclasses.FrozenInstanceError):
        r.bits = 2
