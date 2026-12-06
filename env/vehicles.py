"""Cross-traffic cars and the building."""
from highway_env.vehicle.behavior import IDMVehicle
from highway_env.vehicle.objects import Obstacle


class BackgroundVehicle(IDMVehicle):
    """IDM car on road A. The intent is recorded when the car is spawned.

    It never brakes for the ego car (it still follows other background cars), so
    knowing its intent is worth something to the ego.
    """

    uid = -1
    intent = None
    entry_corner = -1

    def acceleration(self, ego_vehicle, front_vehicle=None, rear_vehicle=None):
        if not isinstance(front_vehicle, BackgroundVehicle):
            front_vehicle = None
        return super().acceleration(ego_vehicle, front_vehicle, rear_vehicle)


class Building(Obstacle):
    """Drawn in the render only. It is not collidable."""

    def __init__(self, road, cfg: dict):
        center = ((cfg["x_min"] + cfg["x_max"]) / 2, (cfg["y_min"] + cfg["y_max"]) / 2)
        super().__init__(road, center)
        self.LENGTH = cfg["x_max"] - cfg["x_min"]
        self.WIDTH = cfg["y_max"] - cfg["y_min"]
        self.diagonal = (self.LENGTH ** 2 + self.WIDTH ** 2) ** 0.5
        self.collidable = False
