import copy
import subprocess
import sys

import numpy as np
import pytest

from env.intent import Intent, exit_corner_for, intent_from_corners
from env.messages import Region, RequestKind, Status
from env.observation import (
    CORE_DIM, EGO_DIM, MSG_DIM, OBS_DIM, SLOT_DIM, VIEW_BITS, region_msg_slice, split_obs,
)
from env.vehicles import BackgroundVehicle

# Positions along the west approach lane (conflict distance = 122 - s). With the ego at the
# stop line, cars past s = 90 are in the open and cars before about s = 80 are behind the building.
NEAR_S = 96
MID_S = 92
HIDDEN_S = 70


def add_car(env, intent, s, entry=1, speed=10.0):
    v = BackgroundVehicle.make_on_lane(env.road, (f"o{entry}", f"ir{entry}", 0), s, speed)
    v.plan_route_to(f"o{exit_corner_for(entry, intent)}")
    v.uid, v.intent, v.entry_corner = env.next_uid, intent, entry
    env.next_uid += 1
    env.road.vehicles.append(v)
    return v


def empty_env(make_env, at_line=True, seed=0, **config):
    """An env with no traffic. The ego is placed just before the stop line unless at_line is False."""
    env = make_env(seed, spawn_probability=0.0, **config)
    env.road.vehicles = [env.vehicle]
    if at_line:
        env.vehicle.position = env.vehicle.lane.position(99.0, 0)
        env.vehicle.speed = 0.0
    return env


def drive(env, stop=True, max_steps=150):
    """Approach, make a rolling stop at the line, then go. Returns (total reward, info)."""
    total, info = 0.0, {}
    for _ in range(max_steps):
        if not stop or env.stopped_yet:
            action = 2
        else:
            action = 1 if env.vehicle.position[1] > 26 else 0
        _, r, term, trunc, info = env.step(action)
        total += r
        if term or trunc:
            break
    return total, info


def test_reset_and_step(make_env):
    env = make_env()
    obs, info = env.reset(seed=3)
    assert obs.shape == (OBS_DIM,) and obs.dtype == np.float32
    assert env.observation_space.contains(obs)
    obs, r, term, trunc, info = env.step(1)
    assert obs.shape == (OBS_DIM,) and isinstance(r, float)
    assert {"crashed", "arrived", "stop_violation", "time", "requests", "bits",
            "true_intents"} <= set(info)


def test_ego_route_is_the_right_turn(make_env):
    env = make_env()
    assert env.vehicle.route == [("o0", "ir0", 0), ("ir0", "il3", None), ("il3", "o3", None)]
    assert env.vehicle.position[1] > 11  # starts on the south arm, below the stop line


def test_building_is_clear_of_every_lane(make_env):
    from shapely.geometry import Point
    env = make_env()
    for from_node in env.road.network.graph.values():
        for to_node in from_node.values():
            for lane in to_node:
                for s in np.linspace(0, lane.length, 50):
                    assert not env.building.contains(Point(*lane.position(s, 0)))


def test_only_west_and_east_cars_are_spawned(make_env):
    env = make_env(5)
    seen = set()
    for _ in range(150):
        _, _, term, trunc, _ = env.step(1)
        seen |= {v.entry_corner for v in env.background_vehicles()}
        if term or trunc:
            env.reset()
    assert seen == {1, 3}


def test_recorded_intent_matches_route(make_env):
    env = make_env(2)
    for _ in range(100):
        for v in env.background_vehicles():
            exit_corner = int(v.route[-1][0][2])
            assert v.intent == intent_from_corners(v.entry_corner, exit_corner)
        _, _, term, trunc, _ = env.step(1)
        if term or trunc:
            env.reset()


def test_same_seed_same_observations(make_env):
    a, b = make_env(7), make_env(7)
    for _ in range(40):
        oa, *_ = a.step(1)
        ob, *_ = b.step(1)
        assert np.array_equal(oa, ob)


def test_hidden_car_is_not_visible_and_open_car_is(make_env):
    env = empty_env(make_env)
    hidden = add_car(env, Intent.STRAIGHT, HIDDEN_S)
    seen = add_car(env, Intent.STRAIGHT, NEAR_S)
    assert env.visible_vehicles() == [seen] and hidden not in env.visible_vehicles()


def test_slots_hold_only_visible_cars_sorted_by_time_to_conflict(make_env):
    env = empty_env(make_env)
    add_car(env, Intent.STRAIGHT, HIDDEN_S)
    far = add_car(env, Intent.STRAIGHT, MID_S)
    near = add_car(env, Intent.RIGHT, NEAR_S)
    obs = env.observe()
    slots = obs[EGO_DIM:CORE_DIM].reshape(-1, SLOT_DIM)
    assert env.slot_vehicles() == [near, far]
    assert list(slots[:, 0]) == [1, 1, 0, 0]  # two present flags, the hidden car is absent
    assert slots[0, 1] < slots[1, 1]  # nearer car first
    assert np.all(slots[2:] == 0)


def test_removing_hidden_cars_leaves_the_observation_unchanged(make_env):
    n_checked = 0
    for seed in range(8):
        env = make_env(seed)
        for _ in range(40):
            hidden = [v for v in env.background_vehicles() if v not in env.visible_vehicles()]
            if hidden:
                other = copy.deepcopy(env)
                other.road.vehicles = [v for v in other.road.vehicles
                                       if not (isinstance(v, BackgroundVehicle)
                                               and v.uid in {h.uid for h in hidden})]
                assert np.array_equal(env.observe(), other.observe())
                n_checked += 1
            _, _, term, trunc, _ = env.step(1)
            if term or trunc:
                break
    assert n_checked > 50


def test_observation_has_no_intent_without_a_request(make_env):
    env = empty_env(make_env)
    car = add_car(env, Intent.STRAIGHT, NEAR_S)
    before = env.observe()
    car.intent = Intent.LEFT
    assert np.array_equal(before, env.observe())
    msg = split_obs(before)[1]
    for region in Region:  # every block says not asked, with nothing else set
        block = before[region_msg_slice(region)]
        assert list(block[:3]) == [1, 0, 0] and list(block[6:9]) == [1, 0, 0]
        assert block[3:6].sum() == 0 and block[9:].sum() == 0
    assert msg.shape == (MSG_DIM,)


def test_intent_reply_comes_from_the_lead_car_even_if_hidden(make_env):
    env = empty_env(make_env)
    add_car(env, Intent.LEFT, HIDDEN_S)  # far region, hidden
    add_car(env, Intent.RIGHT, NEAR_S)  # near region, visible
    near = env.request(Region.NEAR, RequestKind.INTENT)
    far = env.request(Region.FAR, RequestKind.INTENT)
    assert (near.status, near.intent, near.bits) == (Status.CONTENT, Intent.RIGHT, 2)
    assert (far.status, far.intent, far.bits) == (Status.CONTENT, Intent.LEFT, 2)


def test_lead_car_is_the_one_closest_to_the_conflict_point(make_env):
    env = empty_env(make_env)
    add_car(env, Intent.LEFT, 60)
    add_car(env, Intent.STRAIGHT, HIDDEN_S)
    assert env.request(Region.FAR, RequestKind.INTENT).intent == Intent.STRAIGHT


def test_empty_region_gives_an_explicit_empty_reply(make_env):
    env = empty_env(make_env)
    add_car(env, Intent.STRAIGHT, 3, entry=3)  # east cars are never asked
    reply = env.request(Region.NEAR, RequestKind.INTENT)
    assert (reply.status, reply.intent, reply.bits) == (Status.EMPTY, None, 2)
    empty_obs = env.observe()
    add_car(env, Intent.RIGHT, NEAR_S)
    env.request(Region.NEAR, RequestKind.INTENT)
    content_obs = env.observe()
    env.replies = {}
    not_asked_obs = env.observe()
    blocks = [o[region_msg_slice(Region.NEAR)] for o in (not_asked_obs, empty_obs, content_obs)]
    assert [list(b[:3]) for b in blocks] == [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
    assert list(blocks[2][3:6]) == [1, 0, 0]  # RIGHT


def test_request_does_not_advance_time(make_env):
    env = make_env(1)
    t, positions = env.time, [v.position.copy() for v in env.road.vehicles]
    env.request(Region.NEAR, RequestKind.INTENT)
    env.request(Region.FAR, RequestKind.VIEW)
    assert env.time == t
    assert all(np.array_equal(p, v.position) for p, v in zip(positions, env.road.vehicles))


def test_bits_requests_and_expiry(make_env):
    env = empty_env(make_env)
    add_car(env, Intent.STRAIGHT, NEAR_S)
    env.request(Region.NEAR, RequestKind.INTENT)
    env.request(Region.FAR, RequestKind.INTENT)
    env.request(Region.NEAR, RequestKind.VIEW)
    obs, _, _, _, info = env.step(1)
    assert info["bits"] == 2 + 2 + VIEW_BITS
    assert info["requests"] == [(Region.NEAR, RequestKind.INTENT), (Region.FAR, RequestKind.INTENT),
                                (Region.NEAR, RequestKind.VIEW)]
    assert np.all(obs[region_msg_slice(Region.NEAR)][:3] == [1, 0, 0])  # the reply is gone


def test_view_reply_shows_what_the_neighbor_sees(make_env):
    env = empty_env(make_env)
    lead = add_car(env, Intent.STRAIGHT, HIDDEN_S)  # hidden from the ego
    behind = add_car(env, Intent.RIGHT, 60)  # behind the lead car, also hidden
    assert env.visible_vehicles() == []
    reply = env.request(Region.FAR, RequestKind.VIEW)
    assert (reply.status, reply.bits) == (Status.CONTENT, VIEW_BITS)
    assert reply.view.shape == (4 * SLOT_DIM,)
    assert reply.view[0] == 1 and reply.view[SLOT_DIM] == 0  # one car in the view
    assert env.slot_vehicles() == [] and lead is not behind


def test_success_after_a_rolling_stop(make_env):
    env = empty_env(make_env, at_line=False)
    total, info = drive(env)
    assert info["arrived"] and not info["crashed"] and not info["stop_violation"]
    assert total > 0


def test_stop_violation_is_penalized_once(make_env):
    env = empty_env(make_env, at_line=False)
    rewards = []
    for _ in range(60):
        _, r, term, trunc, info = env.step(2)
        rewards.append(r)
        if term or trunc:
            break
    assert info["stop_violation"]
    assert sum(1 for r in rewards if r < -0.4) == 1
    assert min(rewards) == pytest.approx(-0.51)


def test_crash_ends_the_episode_with_the_crash_penalty(make_env):
    env = empty_env(make_env)
    car = add_car(env, Intent.STRAIGHT, 50)
    car.position = env.vehicle.position.copy()
    _, r, term, trunc, info = env.step(1)
    assert term and info["crashed"]
    assert r == pytest.approx(-5.01)


def test_waiting_until_timeout_scores_worse_than_a_safe_turn(make_env):
    wait = empty_env(make_env, at_line=False)
    total_wait, steps = 0.0, 0
    for steps in range(1, 200):
        _, r, term, trunc, _ = wait.step(0)
        total_wait += r
        if term or trunc:
            break
    assert trunc and steps == 100
    assert total_wait == pytest.approx(-1.0)
    total_go, _ = drive(empty_env(make_env, at_line=False))
    assert total_go > total_wait


def test_background_car_does_not_brake_for_the_ego(make_env):
    env = empty_env(make_env)
    env.vehicle.position = env.road.network.get_lane(("il3", "o3", 0)).position(5, 0)
    env.vehicle.speed = 0.0
    env.vehicle.crashed = False
    car = add_car(env, Intent.STRAIGHT, 100, speed=10.0)  # 20 m before the ego's spot
    for _ in range(15):  # one second
        env.road.act()
        env.road.step(1 / 15)
    assert car.speed > 9.5


def test_driving_into_cross_traffic_is_a_crash(make_env):
    env = empty_env(make_env, at_line=False)
    add_car(env, Intent.STRAIGHT, 60)  # arrives at the exit lane just as the ego does
    total = 0.0
    for _ in range(80):
        action = 2 if env.stopped_yet else (1 if env.vehicle.position[1] > 26 else 0)
        _, r, term, trunc, info = env.step(action)
        total += r
        if term or trunc:
            break
    assert term and info["crashed"] and not info["arrived"]
    assert total < -5


def test_registered_with_gymnasium():
    # Run in a fresh interpreter: under pytest, tests/env shadows the env package, so its
    # __init__ (where the registration lives) is not the one that gets imported here.
    code = ("import gymnasium, env; e = gymnasium.make('right-on-red-v0'); "
            "obs, _ = e.reset(seed=0); assert obs.shape == (82,); assert hasattr(e.unwrapped, 'request')")
    subprocess.run([sys.executable, "-c", code], check=True)


def test_building_is_not_solid(make_env):
    env = empty_env(make_env)
    env.vehicle.position = np.array([-20.0, 20.0])  # inside the building
    _, _, _, _, info = env.step(1)
    assert not info["crashed"]
