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


class ToySim:
    """The toy dynamics for one episode. `rollout` and `ToyEnv` both step this."""

    def __init__(self, cfg: ToyConfig, car):
        self.cfg = cfg
        if car:
            self.dist, self.speed, self.intent = car
        else:
            self.dist, self.speed, self.intent = 0.0, 0.0, None
        self.alive = car is not None
        self.progress = 0.0
        self.going = False
        self.n_go = 0

    @property
    def visible(self) -> bool:
        return self.alive and self.dist < self.cfg.visible_dist

    def core_obs(self) -> np.ndarray:
        ego = np.array([0, self.progress, min(0.9, 0.3 * self.n_go), 1], np.float32)
        slots = np.zeros((N_SLOTS, SLOT_DIM), np.float32)
        if self.visible:
            ttc = max(self.dist, 0.0) / self.speed / 20
            slots[0] = (1, self.dist / 100, self.speed / 10, 0, ttc)
        return np.concatenate([ego, slots.ravel()])

    def reply(self, region: Region) -> Reply:
        """What the lead car in this region says when asked for its intent."""
        if self.alive and _region(self.dist, self.cfg) == region:
            return Reply(Status.CONTENT, intent=self.intent)
        return Reply(Status.EMPTY)

    def step(self, go: bool):
        """One env step. go=True starts (or keeps) the turn. Returns reward, terminated, outcome."""
        cfg = self.cfg
        if go:
            self.going = True
        prev_dist = self.dist
        if self.going:
            self.progress += 1 / cfg.turn_steps
            self.n_go += 1
        if self.alive:
            self.dist -= self.speed * DT
            # Turning cars leave the straight path; straight cars drive on past the ego.
            turned_off = self.intent != Intent.STRAIGHT and self.dist < cfg.turn_off_dist
            if turned_off or self.dist < -15.0:
                self.alive = False

        # Crash: a straight car passes the conflict point (dist goes from positive to
        # zero or below) while the ego is partway through its turn.
        in_window = cfg.conflict_window[0] <= self.progress <= cfg.conflict_window[1]
        crash = (self.alive and self.intent == Intent.STRAIGHT and prev_dist > 0 >= self.dist
                 and in_window)
        arrived = not crash and self.progress >= 1 - 1e-9

        reward = R_STEP
        if arrived:
            reward += R_SUCCESS
        elif crash:
            reward += R_CRASH
        return reward, crash or arrived, 2 if crash else 1 if arrived else 0


class ToyEnv:
    """Step-wise toy simulator: reset from a seed, ask for replies, step with an action.

    Draws the episode the same way generate_episode does. The observation returned by
    reset/step has no message; call request() and read `message` for the replies of this step.
    """

    def __init__(self, cfg: ToyConfig = ToyConfig()):
        self.cfg = cfg

    def reset(self, seed: int) -> np.ndarray:
        rng = np.random.default_rng(seed)
        cfg = self.cfg
        has_car = rng.random() < cfg.p_car
        u = rng.random()
        dist = rng.uniform(*cfg.start_dist_range)
        speed = rng.uniform(*cfg.car_speed_range)
        intent = Intent(int(np.searchsorted(np.cumsum(cfg.intent_probs), u, side="right").clip(0, 2)))
        self.sim = ToySim(cfg, (dist, speed, intent) if has_car else None)
        self.t = 0
        self.replies = {}
        return self.obs()

    def obs(self) -> np.ndarray:
        return np.concatenate([self.sim.core_obs(), self.message])

    @property
    def message(self) -> np.ndarray:
        return encode_message(self.replies)

    def request(self, region: Region) -> Reply:
        """Ask a region for its lead car's intent. No time passes."""
        self.replies[(Region(region), RequestKind.INTENT)] = self.sim.reply(Region(region))
        return self.replies[(Region(region), RequestKind.INTENT)]

    def step(self, action: int):
        """Returns obs, reward, terminated, truncated, outcome. Replies last one step."""
        reward, terminated, outcome = self.sim.step(action == ACTION_FASTER)
        self.t += 1
        self.replies = {}
        truncated = not terminated and self.t >= self.cfg.max_steps
        return self.obs(), reward, terminated, truncated, outcome


def rollout(cfg: ToyConfig, rng, car, go_step=None, reveal_p=0.4) -> dict:
    """Simulate one episode.

    car is (dist, speed, Intent) or None for an empty road. go_step fixes the step on
    which the ego starts turning (otherwise it starts at random). reveal_p is the chance per
    step that one region reports on its lead car.
    """
    sim = ToySim(cfg, car)

    obs_rows, req_rows, status_rows, msg_intent_rows = [], [], [], []
    bits_rows, true_intent_rows, slot_intent_rows, lead_rows = [], [], [], []
    actions, rewards, terms, outcomes = [], [], [], []

    def snapshot():
        # With some probability, one random region reports on its lead car.
        req = np.zeros((2, 2), bool)
        status = np.zeros((2, 2), np.int8)
        msg_intent = np.full(2, -1, np.int8)
        replies = {}
        if rng.random() < reveal_p:
            r = Region(int(rng.integers(2)))
            reply = sim.reply(r)
            replies[(r, RequestKind.INTENT)] = reply
            req[r, 0] = True
            status[r, 0] = reply.status
            msg_intent[r] = int(sim.intent) if reply.status == Status.CONTENT else EMPTY_CLASS

        # Privileged labels: the true intent of the car in each region.
        true_intent = np.full(2, EMPTY_CLASS, np.int8)
        lead = np.full(2, -1, np.int32)
        if sim.alive:
            true_intent[_region(sim.dist, cfg)] = int(sim.intent)
            lead[_region(sim.dist, cfg)] = 0
        slot_intent = np.full(N_SLOTS, -1, np.int8)
        if sim.visible:
            slot_intent[0] = int(sim.intent)

        obs_rows.append(np.concatenate([sim.core_obs(), encode_message(replies)]))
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
        if not sim.going and go:
            sim.going = True
        if sim.going:
            actions.append(ACTION_FASTER)
        elif slow:
            actions.append(ACTION_SLOWER)
        else:
            actions.append(ACTION_IDLE)

        reward, terminated, outcome = sim.step(False)
        rewards.append(np.float32(reward))
        terms.append(terminated)
        outcomes.append(outcome)
        snapshot()
        if terminated:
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
