"""Right turn on red with a building that hides the cross traffic. See docs/design.md.

Corners: 0 south, 1 west, 2 north, 3 east. Screen y points down, so south is +y.
The ego starts on the south arm and turns right onto the east arm. Road A carries all the
background traffic, and it comes from the west arm. Road B (the ego's road) is red all episode.
"""
import numpy as np
from gymnasium import spaces
from highway_env.envs.common.action import action_factory
from highway_env.envs.common.observation import ObservationType
from highway_env.envs.intersection_env import IntersectionEnv

from env.intent import Intent, exit_corner_for
from env.messages import INTENT_BITS, Region, Reply, RequestKind, Status
from env.observation import (
    CORE_DIM, EGO_DIM, EGO_DIST, EGO_PROGRESS, EGO_SPEED, EGO_STOPPED, MSG_INTENT,
    MSG_INTENT_STATUS, MSG_VIEW, MSG_VIEW_STATUS, N_SLOTS, OBS_DIM, SLOT_DIM, VIEW_BITS,
    region_msg_slice,
)
from env.occlusion import building_polygon, is_visible
from env.vehicles import BackgroundVehicle, Building

STOP_LINE_Y = 11.0


class _VectorObservation(ObservationType):
    def space(self):
        return spaces.Box(-1.0, 20.0, (OBS_DIM,), np.float32)

    def observe(self):
        return self.env.observe()


class RightOnRedEnv(IntersectionEnv):
    @classmethod
    def default_config(cls) -> dict:
        config = super().default_config()
        config.update({
            "destination": "o3",
            "policy_frequency": 5,
            "simulation_frequency": 15,
            "duration": 20,
            "neighbour_vehicles_connected_lanes": True,
            "other_vehicles_type": "env.vehicles.BackgroundVehicle",
            "spawn_probability": 0.6,
            "spawn_arms": [1],
            "spawn_speed": 10.0,
            "intent_probs": {"right": 0.2, "straight": 0.6, "left": 0.2},
            "lanes_per_direction": 1,
            "building": {"x_min": -40, "x_max": -6, "y_min": 6, "y_max": 40},
            "sensor_range": 60,
            "near_far_split": 40,
            "arrival_distance": 15,
            "stop_speed_threshold": 2.0,
            "stop_zone_length": 8,
            "success_reward": 1.0,
            "collision_reward": -5.0,
            "step_reward": -0.01,
            "stop_violation_reward": -0.5,
        })
        return config

    # ---- reset, road, spawning ----

    def define_spaces(self) -> None:
        self.action_type = action_factory(self, self.config["action"])
        self.action_space = self.action_type.space()
        self.observation_type = _VectorObservation(self)
        self.observation_space = self.observation_type.space()

    def _reset(self) -> None:
        assert self.config["lanes_per_direction"] == 1
        self.next_uid = 0
        self.replies = {}
        self.requests = []
        self.bits = 0
        self.stopped_yet = False
        self.stop_violation = False
        self.new_violation = False
        super()._reset()

    def _make_road(self) -> None:
        super()._make_road()
        cfg = self.config["building"]
        self.building = building_polygon(cfg)
        self.road.objects.append(Building(self.road, cfg))
        self.straight_length = self.road.network.get_lane(("ir1", "il3", 0)).length

    def _spawn_vehicle(self, longitudinal=0.0, position_deviation=1.0, speed_deviation=1.0,
                       spawn_probability=0.6, go_straight=False):
        """Same as the stock method, but only on road A and with a recorded intent.

        The stock challenger (go_straight=True) is put on the west arm, since that is
        the only stream that can hit the ego.
        """
        rng = self.np_random
        if rng.uniform() > spawn_probability:
            return
        if go_straight:
            entry, intent = 1, Intent.STRAIGHT
        else:
            entry = int(rng.choice(self.config["spawn_arms"]))
            p = np.array([self.config["intent_probs"][k] for k in ("right", "straight", "left")])
            intent = Intent(rng.choice(3, p=p / p.sum()))
        vehicle = BackgroundVehicle.make_on_lane(
            self.road, (f"o{entry}", f"ir{entry}", 0),
            longitudinal=longitudinal + 5.0 + rng.normal() * position_deviation,
            speed=self.config["spawn_speed"] + rng.normal() * speed_deviation)
        for v in self.road.vehicles:
            if np.linalg.norm(v.position - vehicle.position) < 15:
                return
        vehicle.plan_route_to(f"o{exit_corner_for(entry, intent)}")
        vehicle.randomize_behavior()
        vehicle.uid = self.next_uid
        vehicle.intent = intent
        vehicle.entry_corner = entry
        self.next_uid += 1
        self.road.vehicles.append(vehicle)
        return vehicle

    def background_vehicles(self) -> list:
        return [v for v in self.road.vehicles if isinstance(v, BackgroundVehicle)]

    def conflict_distance(self, vehicle) -> float:
        """Distance along the lane to the conflict point (where the west straight lane
        ends), for a car that came from the west and is still before it. Else inf."""
        if vehicle.entry_corner != 1:
            return np.inf
        s = vehicle.lane.local_coordinates(vehicle.position)[0]
        if vehicle.lane_index[:2] == ("o1", "ir1"):
            return vehicle.lane.length - s + self.straight_length
        if vehicle.lane_index[:2] == ("ir1", "il3"):
            return vehicle.lane.length - s
        return np.inf

    # ---- visibility and observation ----

    @staticmethod
    def sensor_origin(vehicle):
        return vehicle.position + vehicle.LENGTH / 2 * vehicle.direction

    def _sees(self, observer, others) -> list:
        origin = self.sensor_origin(observer)
        rng = self.config["sensor_range"]
        return [v for v in others if v is not observer
                and is_visible(origin, v.polygon(), self.building, rng)]

    def _slot_order(self, vehicles) -> list:
        def key(v):
            d = min(self.conflict_distance(v), 100.0)
            return (min(d / max(v.speed, 0.1), 20.0), d)
        return sorted(vehicles, key=key)[:N_SLOTS]

    def _slot_vector(self, v) -> np.ndarray:
        d = min(self.conflict_distance(v), 100.0)
        ttc = min(d / max(v.speed, 0.1), 20.0)
        return np.array([1.0, d / 100, v.speed / 10, float(v.entry_corner == 3), ttc / 20],
                        dtype=np.float32)

    def _slots(self, vehicles) -> np.ndarray:
        out = np.zeros(N_SLOTS * SLOT_DIM, np.float32)
        for i, v in enumerate(self._slot_order(vehicles)):
            out[i * SLOT_DIM:(i + 1) * SLOT_DIM] = self._slot_vector(v)
        return out

    def visible_vehicles(self) -> list:
        return self._sees(self.vehicle, self.background_vehicles())

    def slot_vehicles(self) -> list:
        """The cars in the observation slots, in slot order. For labels only."""
        return self._slot_order(self.visible_vehicles())

    def observe(self) -> np.ndarray:
        obs = np.zeros(OBS_DIM, np.float32)
        ego = self.vehicle
        obs[EGO_DIST] = (ego.position[1] - STOP_LINE_Y) / 100
        if ego.lane_index[:2] == ("ir0", "il3"):
            obs[EGO_PROGRESS] = ego.lane.local_coordinates(ego.position)[0] / ego.lane.length
        elif ego.lane_index[:2] != ("o0", "ir0"):
            obs[EGO_PROGRESS] = 1.0
        obs[EGO_SPEED] = ego.speed / 10
        obs[EGO_STOPPED] = float(self.stopped_yet)
        obs[EGO_DIM:CORE_DIM] = self._slots(self.visible_vehicles())
        for region in Region:
            block = obs[region_msg_slice(region)]
            for kind, status_slice in ((RequestKind.INTENT, MSG_INTENT_STATUS),
                                       (RequestKind.VIEW, MSG_VIEW_STATUS)):
                reply = self.replies.get((region, kind), Reply())
                block[status_slice.start + int(reply.status)] = 1.0
                if reply.status == Status.CONTENT and kind == RequestKind.INTENT:
                    block[MSG_INTENT.start + int(reply.intent)] = 1.0
                if reply.status == Status.CONTENT and kind == RequestKind.VIEW:
                    block[MSG_VIEW] = reply.view
        return obs

    # ---- requests ----

    def region_lead(self, region: Region):
        """The car that would answer a request: the one closest to the conflict point
        in the region, seen or not. For labels only."""
        split = self.config["near_far_split"]
        best, best_d = None, np.inf
        for v in self.background_vehicles():
            d = self.conflict_distance(v)
            if (d <= split) == (region == Region.NEAR) and d < best_d:
                best, best_d = v, d
        return best

    def request(self, region: Region, kind: RequestKind) -> Reply:
        """Ask the lead car of a region on the west arm. No simulation time passes."""
        lead = self.region_lead(region)
        if kind == RequestKind.INTENT:
            bits = INTENT_BITS
            reply = Reply(Status.EMPTY, bits=bits) if lead is None else \
                Reply(Status.CONTENT, intent=lead.intent, bits=bits)
        else:
            bits = VIEW_BITS
            reply = Reply(Status.EMPTY, bits=bits) if lead is None else \
                Reply(Status.CONTENT, view=self._slots(self._sees(lead, self.background_vehicles())),
                      bits=bits)
        self.replies[(region, kind)] = reply
        self.requests.append((region, kind))
        self.bits += reply.bits
        return reply

    # ---- stepping, stop rule, reward ----

    def _simulate(self, action=None) -> None:
        super()._simulate(action)
        self.replies = {}  # a reply only lasts one step
        self._update_stop_state()

    def _update_stop_state(self) -> None:
        """Rolling stop: speed must drop below the threshold in the last few meters
        before the line. Leaving the approach lane without doing so is a violation."""
        ego = self.vehicle
        self.new_violation = False
        if ego.lane_index[:2] == ("o0", "ir0"):
            s = ego.lane.local_coordinates(ego.position)[0]
            if s >= ego.lane.length - self.config["stop_zone_length"] \
                    and ego.speed < self.config["stop_speed_threshold"]:
                self.stopped_yet = True
        elif not self.stopped_yet and not self.stop_violation:
            self.stop_violation = self.new_violation = True

    def has_arrived(self, vehicle, exit_distance=None) -> bool:
        distance = self.config["arrival_distance"] if exit_distance is None else exit_distance
        return (vehicle.lane_index[:2] == ("il3", "o3")
                and vehicle.lane.local_coordinates(vehicle.position)[0] >= distance)

    def _reward(self, action) -> float:
        c = self.config
        reward = c["step_reward"]
        if self.vehicle.crashed:
            reward += c["collision_reward"]
        if self.has_arrived(self.vehicle):
            reward += c["success_reward"]
        if self.new_violation:
            reward += c["stop_violation_reward"]
        return reward

    def _is_terminated(self) -> bool:
        return self.vehicle.crashed or self.has_arrived(self.vehicle)

    def _is_truncated(self) -> bool:
        return self.time >= self.config["duration"] - 1e-6

    def _info(self, obs, action=None) -> dict:
        return {
            "speed": self.vehicle.speed,
            "action": action,
            "crashed": self.vehicle.crashed,
            "arrived": self.has_arrived(self.vehicle),
            "stop_violation": self.stop_violation,
            "time": self.time,
            "requests": list(self.requests),
            "bits": self.bits,
            # Labels only. Never use these as policy input.
            "true_intents": {v.uid: int(v.intent) for v in self.background_vehicles()},
        }
