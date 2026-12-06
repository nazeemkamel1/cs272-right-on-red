"""Toy hidden-intent world: one west-arm car, an ego waiting to turn.

Writes episodes in the npz format described in docs/design.md.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

import numpy as np

from agent.world_model.interface import ACTION_FASTER, ACTION_IDLE, ACTION_SLOWER, encode_message
from env.intent import EMPTY_CLASS, Intent
from env.messages import INTENT_BITS, Region, Reply, RequestKind, Status
from env.observation import N_REGIONS, N_SLOTS, SLOT_DIM, VIEW_DIM

DT = 0.2
R_SUCCESS = 1.0
R_CRASH = -5.0
R_STEP = -0.01


@dataclass(frozen=True)
class ToyConfig:
    intent_probs: tuple = (1 / 3, 1 / 3, 1 / 3)
    p_car: float = 0.85
    car_speed_range: tuple = (7.0, 10.0)
    start_dist_range: tuple = (50.0, 100.0)
    visible_dist: float = 25.0
    turn_off_dist: float = 11.0
    near_far_split: float = 40.0
    reveal_ps: tuple = (0.0, 0.1, 0.4)  # one is drawn per episode
    turn_steps: int = 15
    conflict_window: tuple = (0.2, 1.0)
    max_steps: int = 100
    go_hazard: float = 0.05


def _region(dist: float, cfg: ToyConfig) -> Region:
    return Region.NEAR if dist < cfg.near_far_split else Region.FAR


def rollout(cfg: ToyConfig, rng, car, go_step=None, reveal_p=0.4) -> dict:
    """Simulate one episode.

    car is (dist, speed, Intent) or None for an empty road. go_step fixes the step on
    which the ego starts turning (otherwise it starts at random). reveal_p is the chance per
    step that one region reports on its lead car.
    """
    if car:
        dist, speed, intent = car
    else:
        dist, speed, intent = 0.0, 0.0, None
    alive = car is not None
    progress = 0.0
    going = False
    n_go = 0

    obs_rows, req_rows, status_rows, msg_intent_rows = [], [], [], []
    bits_rows, true_intent_rows, slot_intent_rows, lead_rows = [], [], [], []
    actions, rewards, terms, outcomes = [], [], [], []

    def snapshot():
        ego = np.array([0, progress, min(0.9, 0.3 * n_go), 1], np.float32)
        slots = np.zeros((N_SLOTS, SLOT_DIM), np.float32)
        visible = alive and dist < cfg.visible_dist
        if visible:
            ttc = max(dist, 0.0) / speed / 20
            slots[0] = (1, dist / 100, speed / 10, 0, ttc)

        # With some probability, one random region reports on its lead car.
        req = np.zeros((2, 2), bool)
        status = np.zeros((2, 2), np.int8)
        msg_intent = np.full(2, -1, np.int8)
        replies = {}
        if rng.random() < reveal_p:
            r = Region(int(rng.integers(2)))
            has_car = alive and _region(dist, cfg) == r
            if has_car:
                reply = Reply(Status.CONTENT, intent=intent)
            else:
                reply = Reply(Status.EMPTY)
            replies[(r, RequestKind.INTENT)] = reply
            req[r, 0] = True
            status[r, 0] = reply.status
            msg_intent[r] = int(intent) if has_car else EMPTY_CLASS

        # Privileged labels: the true intent of the car in each region.
        true_intent = np.full(2, EMPTY_CLASS, np.int8)
        lead = np.full(2, -1, np.int32)
        if alive:
            true_intent[_region(dist, cfg)] = int(intent)
            lead[_region(dist, cfg)] = 0
        slot_intent = np.full(N_SLOTS, -1, np.int8)
        if visible:
            slot_intent[0] = int(intent)

        obs_rows.append(np.concatenate([ego, slots.ravel(), encode_message(replies)]))
        req_rows.append(req)
        status_rows.append(status)
        msg_intent_rows.append(msg_intent)
        bits_rows.append(INTENT_BITS * req.sum())
        true_intent_rows.append(true_intent)
        slot_intent_rows.append(slot_intent)
        lead_rows.append(lead)

    snapshot()
    for t in range(cfg.max_steps):
        go = rng.random() < cfg.go_hazard
        slow = rng.random() < 0.5
        if go_step is not None:
            go = t == go_step
        if not going and go:
            going = True
        if going:
            actions.append(ACTION_FASTER)
        elif slow:
            actions.append(ACTION_SLOWER)
        else:
            actions.append(ACTION_IDLE)

        prev_dist = dist
        if going:
            progress += 1 / cfg.turn_steps
            n_go += 1
        if alive:
            dist -= speed * DT
            # Turning cars leave the straight path; straight cars drive on past the ego.
            turned_off = intent != Intent.STRAIGHT and dist < cfg.turn_off_dist
            if turned_off or dist < -15.0:
                alive = False

        # Crash: a straight car passes the conflict point (dist goes from positive to
        # zero or below) while the ego is partway through its turn.
        in_window = cfg.conflict_window[0] <= progress <= cfg.conflict_window[1]
        crash = alive and intent == Intent.STRAIGHT and prev_dist > 0 >= dist and in_window
        arrived = not crash and progress >= 1 - 1e-9

        reward = R_STEP
        if arrived:
            reward += R_SUCCESS
        elif crash:
            reward += R_CRASH
        rewards.append(np.float32(reward))
        terms.append(crash or arrived)
        outcomes.append(2 if crash else 1 if arrived else 0)
        snapshot()
        if crash or arrived:
            break

    T = len(actions)
    # Only the last step can be a timeout, and only if the episode did not end.
    truncated = np.array([False] * (T - 1) + [not terms[-1]])
    return {
        "obs": np.stack(obs_rows).astype(np.float32),
        "action": np.array(actions, np.int8),
        "reward": np.array(rewards, np.float32),
        "terminated": np.array(terms, bool),
        "outcome": np.array(outcomes, np.int8),
        "truncated": truncated,
        "req_mask": np.stack(req_rows),
        "msg_status": np.stack(status_rows),
        "msg_intent": np.stack(msg_intent_rows),
        "msg_view": np.zeros((T + 1, N_REGIONS, VIEW_DIM), np.float32),
        "bits": np.array(bits_rows, np.int32),
        "true_intent": np.stack(true_intent_rows),
        "true_intent_slots": np.stack(slot_intent_rows),
        "lead_id": np.stack(lead_rows),
        "ego_xy": np.zeros((T + 1, 2), np.float32),
    }


def generate_episode(seed: int, cfg: ToyConfig = ToyConfig()) -> dict:
    rng = np.random.default_rng(seed)
    # Draw order matters for reproducibility: has_car, u, dist, speed.
    has_car = rng.random() < cfg.p_car
    u = rng.random()
    dist = rng.uniform(*cfg.start_dist_range)
    speed = rng.uniform(*cfg.car_speed_range)
    intent_index = np.searchsorted(np.cumsum(cfg.intent_probs), u, side="right").clip(0, 2)
    intent = Intent(int(intent_index))
    car = (dist, speed, intent) if has_car else None
    reveal_p = float(cfg.reveal_ps[rng.integers(len(cfg.reveal_ps))])
    ep = rollout(cfg, rng, car, reveal_p=reveal_p)
    meta = {"seed": seed, "source": "toy", "config": asdict(cfg),
            "reveal_p": reveal_p, "outcome": int(ep["outcome"][-1])}
    ep["meta"] = np.array(json.dumps(meta))
    return ep


def write_dataset(out_dir: Path, seeds: Iterable[int], cfg: ToyConfig = ToyConfig()) -> list[Path]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for s in seeds:
        paths.append(out_dir / f"ep_{s:06d}.npz")
        np.savez_compressed(paths[-1], **generate_episode(s, cfg))
    return paths
