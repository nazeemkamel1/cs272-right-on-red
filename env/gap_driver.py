"""Hand-coded gap-acceptance driver for the right turn on red. See docs/design.md.

It drives to the stop line, brakes so that its speed drops below the stop threshold in the
last few meters, then waits for a gap. Once it decides to go it keeps going.

mode "none":   only the cars in the observation count, and every visible car is relevant.
mode "intent": asks both regions for the lead car's intent each waiting step. A car known
               to turn is skipped, an EMPTY reply clears the region, and a CONTENT reply
               with no visible car in that region means a hidden car is there.
mode "oracle": reads the true positions and intents of all cars from the simulator.
               For evaluation only.
"""
import numpy as np

from env.intent import Intent
from env.messages import Region, RequestKind, Status
from env.observation import (
    EGO_DIST, EGO_DIM, EGO_STOPPED, MSG_INTENT, MSG_INTENT_STATUS, N_SLOTS, SLOT_APPROACH,
    SLOT_DIM, SLOT_DIST, SLOT_PRESENT, SLOT_SPEED, region_msg_slice,
)

SLOWER, IDLE, FASTER = 0, 1, 2
HIDDEN_SPEED = 10.0  # speed limit, used for a car we only know is there
HIDDEN_NEAR_DIST = 24.0  # a car farther than this from the conflict point is behind the building when the ego is at the line


class GapDriver:
    def __init__(self, mode="none", gap=4.0, noise=0.0, brake_distance=14.0, min_speed=8.0, seed=0):
        assert mode in ("none", "intent", "oracle")
        self.mode, self.gap, self.noise, self.brake_distance = mode, gap, noise, brake_distance
        self.min_speed = min_speed  # a slow car near the point is assumed to speed up
        self.rng = np.random.default_rng(seed)
        self.committed = False

    def reset(self):
        self.committed = False

    def act(self, env, obs) -> int:
        if self.noise and self.rng.random() < self.noise:
            return int(self.rng.integers(3))
        if self.committed:
            return FASTER
        if obs[EGO_STOPPED] < 0.5:
            return SLOWER if obs[EGO_DIST] * 100 <= self.brake_distance else IDLE
        if self.mode == "intent":
            for region in Region:
                env.request(region, RequestKind.INTENT)
            obs = env.observe()
        if self.time_to_conflict(env, obs) > self.gap:
            self.committed = True
            return FASTER
        return SLOWER

    def time_to_conflict(self, env, obs) -> float:
        """Smallest time to the conflict point over the cars that count."""
        if self.mode == "oracle":
            times = [env.conflict_distance(v) / max(v.speed, self.min_speed) for v in env.background_vehicles()
                     if v.intent == Intent.STRAIGHT]
            return min(times, default=np.inf)

        split = env.config["near_far_split"]
        cars = []  # [distance, ttc] of visible cars
        for i in range(N_SLOTS):
            slot = obs[EGO_DIM + i * SLOT_DIM:EGO_DIM + (i + 1) * SLOT_DIM]
            if slot[SLOT_PRESENT] > 0.5:
                dist, speed = slot[SLOT_DIST] * 100, slot[SLOT_SPEED] * 10
                cars.append([dist, dist / max(speed, self.min_speed), slot[SLOT_APPROACH]])
        if self.mode == "none":
            return min((c[1] for c in cars), default=np.inf)

        times = []
        skipped = []
        for region in Region:
            block = obs[region_msg_slice(region)]
            status = Status(int(np.argmax(block[MSG_INTENT_STATUS])))
            intent = Intent(int(np.argmax(block[MSG_INTENT])))
            west = [c for c in cars if c[2] < 0.5 and (c[0] <= split) == (region == Region.NEAR)]
            if status != Status.CONTENT:
                continue
            if west and intent != Intent.STRAIGHT:
                skipped.append(min(west, key=lambda c: c[0]))
            elif not west and intent == Intent.STRAIGHT:
                dist = HIDDEN_NEAR_DIST if region == Region.NEAR else split
                times.append(dist / HIDDEN_SPEED)
        times += [c[1] for c in cars if not any(c is s for s in skipped)]
        return min(times, default=np.inf)
