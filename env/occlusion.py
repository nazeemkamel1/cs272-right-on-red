"""Line of sight against the corner building."""
import numpy as np
from shapely.geometry import LineString, Polygon, box


def building_polygon(cfg: dict) -> Polygon:
    return box(cfg["x_min"], cfg["y_min"], cfg["x_max"], cfg["y_max"])


def is_visible(origin, corners, building: Polygon, sensor_range: float) -> bool:
    """True if a straight segment from `origin` to some corner of the target misses the
    building and that corner is within `sensor_range`.

    `corners` is an (n, 2) array of the target polygon's corners.
    """
    for corner in corners:
        if np.hypot(corner[0] - origin[0], corner[1] - origin[1]) > sensor_range:
            continue
        segment = LineString([tuple(origin), tuple(corner)])
        if not building.intersects(segment) or building.touches(segment):
            return True
    return False
