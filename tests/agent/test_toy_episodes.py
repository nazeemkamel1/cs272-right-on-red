import json

import numpy as np

from env.observation import N_SLOTS, OBS_DIM, REGION_MSG_DIM, VIEW_DIM, split_obs
from tests.agent.toy_episodes import ToyConfig, generate_episode, write_dataset

SCHEMA = {
    "obs": (np.float32, lambda T: (T + 1, OBS_DIM)), "action": (np.int8, lambda T: (T,)),
    "reward": (np.float32, lambda T: (T,)), "terminated": (np.bool_, lambda T: (T,)),
    "outcome": (np.int8, lambda T: (T,)), "truncated": (np.bool_, lambda T: (T,)),
    "req_mask": (np.bool_, lambda T: (T + 1, 2, 2)), "msg_status": (np.int8, lambda T: (T + 1, 2, 2)),
    "msg_intent": (np.int8, lambda T: (T + 1, 2)), "msg_view": (np.float32, lambda T: (T + 1, 2, VIEW_DIM)),
    "bits": (np.int32, lambda T: (T + 1,)), "true_intent": (np.int8, lambda T: (T + 1, 2)),
    "true_intent_slots": (np.int8, lambda T: (T + 1, N_SLOTS)), "lead_id": (np.int32, lambda T: (T + 1, 2)),
    "ego_xy": (np.float32, lambda T: (T + 1, 2)),
}


def test_schema():
    ep = generate_episode(3)
    T = ep["action"].shape[0]
    assert set(ep) == set(SCHEMA) | {"meta"}
    for k, (dt, shp) in SCHEMA.items():
        assert ep[k].dtype == dt and ep[k].shape == shp(T), k
    meta = json.loads(str(ep["meta"]))
    assert meta["seed"] == 3 and meta["source"] == "toy"


def test_determinism():
    a, b, c = generate_episode(5), generate_episode(5), generate_episode(6)
    assert all(np.array_equal(a[k], b[k]) for k in a)
    assert not np.array_equal(a["obs"].shape, c["obs"].shape) or not np.array_equal(a["obs"], c["obs"])


def test_replies_last_one_step_and_empty_is_not_not_asked():
    ep = generate_episode(1, ToyConfig(reveal_ps=(1.0,), p_car=0.0))
    assert (ep["req_mask"][:, :, 0].sum(axis=1) == 1).all()
    st = ep["msg_status"][:, :, 0]
    assert (st.max(axis=1) == 1).all()  # EMPTY, never NOT_ASKED in the asked region
    assert (ep["msg_status"][:, :, 1] == 0).all() and not ep["msg_view"].any()
    assert (ep["bits"] == 2).all()
    ep = generate_episode(2, ToyConfig(reveal_ps=(0.4,)))
    _, msg = split_obs(ep["obs"])
    asked = ep["req_mask"].any(axis=(1, 2))
    assert ((msg.reshape(len(msg), 2, REGION_MSG_DIM)[:, :, [1, 2]].sum(axis=(1, 2)) > 0) == asked).all()
    assert (ep["bits"] == 2 * ep["req_mask"].sum(axis=(1, 2))).all()


def test_write_dataset(tmp_path):
    paths = write_dataset(tmp_path, [4, 5])
    assert [p.name for p in paths] == ["ep_000004.npz", "ep_000005.npz"]
    with np.load(paths[0]) as z:
        assert z["obs"].shape[1] == OBS_DIM
