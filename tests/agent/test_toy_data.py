import json

import numpy as np

from agent.world_model.toy_data import (
    R_CRASH, R_STEP, R_SUCCESS, ToyConfig, generate_episode, rollout, write_dataset,
)
from env.intent import EMPTY_CLASS, Intent
from env.observation import (
    CORE_DIM, EGO_DIM, N_SLOTS, OBS_DIM, REGION_MSG_DIM, SLOT_DIM, SLOT_DIST, SLOT_PRESENT, VIEW_DIM,
    split_obs,
)

CFG = ToyConfig()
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


def test_visible_slots_match_distance():
    for seed in range(200):
        ep = generate_episode(seed)
        core, _ = split_obs(ep["obs"])
        for t in range(len(core)):
            slots = core[t, EGO_DIM:].reshape(N_SLOTS, SLOT_DIM)
            present = slots[:, SLOT_PRESENT] == 1
            assert present.sum() <= 1
            if present.any():
                assert slots[present][0, SLOT_DIST] * 100 < CFG.visible_dist + 1e-3
            else:
                assert not slots.any()


def test_hidden_car_has_no_core_trace_but_reply_reveals_it():
    # car at 60 m is hidden; intent request to FAR still answers truthfully
    ep = rollout(CFG, np.random.default_rng(0), (60.0, 8.0, Intent.LEFT), go_step=50)
    core, _ = split_obs(ep["obs"])
    assert not core[0, EGO_DIM:].any()
    hits = np.where(ep["msg_intent"][:, 1] >= 0)[0]
    assert all(ep["msg_intent"][t, 1] == Intent.LEFT for t in hits if ep["true_intent"][t, 1] != EMPTY_CLASS)


def test_intent_unobservable_before_turn_off():
    straight = ToyConfig(intent_probs=(0, 1, 0))
    right = ToyConfig(intent_probs=(1, 0, 0))
    checked = 0
    for seed in range(60):
        a, b = generate_episode(seed, straight), generate_episode(seed, right)
        ca, cb = split_obs(a["obs"])[0], split_obs(b["obs"])[0]
        for t in range(min(len(ca), len(cb))):
            if (ca[t, EGO_DIM + SLOT_DIST] * 100 < CFG.turn_off_dist) and ca[t, EGO_DIM]:
                break
            assert np.array_equal(ca[t], cb[t]), (seed, t)
            checked += 1
    assert checked > 100


def test_rewards_and_outcomes():
    seen = set()
    for seed in range(300):
        ep = generate_episode(seed)
        T = len(ep["action"])
        o = ep["outcome"]
        assert (o[:-1] == 0).all()
        ret = ep["reward"].sum()
        if o[-1] == 1:
            assert ep["terminated"][-1] and np.isclose(ret, R_SUCCESS + R_STEP * T, atol=1e-5)
        elif o[-1] == 2:
            assert ep["terminated"][-1] and np.isclose(ret, R_CRASH + R_STEP * T, atol=1e-5)
        else:
            assert ep["truncated"][-1] and not ep["terminated"][-1] and T == 100
            assert np.isclose(ret, -1.0, atol=1e-5)
        assert not ep["terminated"][:-1].any()
        seen.add(int(o[-1]))
    assert seen == {0, 1, 2}


def test_crash_vs_safe_scenario():
    crash = rollout(CFG, np.random.default_rng(0), (13.0, 8.0, Intent.STRAIGHT), go_step=0)
    safe = rollout(CFG, np.random.default_rng(0), (13.0, 8.0, Intent.RIGHT), go_step=0)
    assert crash["outcome"][-1] == 2 and crash["reward"][-1] < R_CRASH + 0.1
    assert safe["outcome"][-1] == 1 and len(safe["action"]) == CFG.turn_steps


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


def test_reveal_rate_varies_by_episode():
    rates = {json.loads(str(generate_episode(s)["meta"]))["reveal_p"] for s in range(30)}
    assert rates == {0.0, 0.1, 0.4}
