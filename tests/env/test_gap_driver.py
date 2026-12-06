import json

import numpy as np

from agent.world_model.data import SequenceSampler, load_episodes
from agent.world_model.toy_data import generate_episode
from env.gap_driver import FASTER, SLOWER, GapDriver
from env.intent import Intent, exit_corner_for
from env.vehicles import BackgroundVehicle
from experiments.collect_data import collect_episode, write_split

# Positions along the west approach lane, with the ego at the stop line (conflict distance
# = 122 - s). A car at s = 96 is in the open; a car at s = 84 is behind the building.
OPEN_S = 96
HIDDEN_S = 84


def at_the_line(make_env):
    env = make_env(0, spawn_probability=0.0)
    env.road.vehicles = [env.vehicle]
    env.vehicle.position = env.vehicle.lane.position(99.0, 0)
    env.vehicle.speed = 0.0
    env.stopped_yet = True
    return env


def add_car(env, intent, s):
    v = BackgroundVehicle.make_on_lane(env.road, ("o1", "ir1", 0), s, 10.0)
    v.plan_route_to(f"o{exit_corner_for(1, intent)}")
    v.uid, v.intent, v.entry_corner = env.next_uid, intent, 1
    env.next_uid += 1
    env.road.vehicles.append(v)
    return v


def test_driver_stops_before_going_on_an_empty_road(make_env):
    env = make_env(0, spawn_probability=0.0)
    driver = GapDriver("none")
    obs, _ = env.reset(seed=0)
    while True:
        obs, _, term, trunc, info = env.step(driver.act(env, obs))
        if term or trunc:
            break
    assert info["arrived"] and not info["crashed"] and not info["stop_violation"]


def test_none_mode_waits_for_a_visible_straight_car(make_env):
    env = at_the_line(make_env)
    car = add_car(env, Intent.STRAIGHT, OPEN_S)
    assert car in env.visible_vehicles()
    assert GapDriver("none").act(env, env.observe()) == SLOWER


def test_none_mode_goes_when_nothing_is_visible(make_env):
    env = at_the_line(make_env)
    car = add_car(env, Intent.STRAIGHT, HIDDEN_S)
    assert car not in env.visible_vehicles()
    assert GapDriver("none").act(env, env.observe()) == FASTER


def test_intent_mode_goes_when_the_only_car_is_known_to_turn(make_env):
    env = at_the_line(make_env)
    add_car(env, Intent.RIGHT, OPEN_S)
    assert GapDriver("none").act(env, env.observe()) == SLOWER
    assert GapDriver("intent").act(env, env.observe()) == FASTER
    assert len(env.requests) == 2


def test_intent_mode_waits_for_a_hidden_straight_car(make_env):
    env = at_the_line(make_env)
    add_car(env, Intent.STRAIGHT, HIDDEN_S)
    assert GapDriver("intent").act(env, env.observe()) == SLOWER


def test_oracle_reads_the_true_intents_of_hidden_cars(make_env):
    env = at_the_line(make_env)
    car = add_car(env, Intent.STRAIGHT, HIDDEN_S)
    assert GapDriver("oracle").act(env, env.observe()) == SLOWER
    car.intent = Intent.LEFT
    assert GapDriver("oracle").act(env, env.observe()) == FASTER


def test_full_noise_gives_random_actions(make_env):
    env = at_the_line(make_env)
    driver = GapDriver("none", noise=1.0)
    obs = env.observe()
    assert len({driver.act(env, obs) for _ in range(40)}) == 3


def test_collected_episodes_load_like_toy_episodes(make_env, tmp_path):
    env = make_env(0)
    ep = collect_episode(env, 5)
    toy = generate_episode(0)
    assert ep.keys() == toy.keys()
    for k in toy:
        assert ep[k].shape[1:] == toy[k].shape[1:], k
        if k != "meta":
            assert ep[k].dtype == toy[k].dtype, k
    assert ep["req_mask"][:, :, 1].sum() == 0  # intent requests only
    assert json.loads(str(ep["meta"]))["reveal_p"] in (0.0, 0.1, 0.4)

    line = write_split(env, tmp_path / "train", range(6))
    assert "episodes=6" in line
    batch = SequenceSampler(load_episodes(tmp_path / "train"), seq_len=8, batch_size=4,
                            device="cpu").sample()
    assert batch.obs.shape[:2] == (4, 8) and np.isfinite(batch.obs.numpy()).all()
