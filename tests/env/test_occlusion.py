import numpy as np
from shapely.geometry import Polygon

from env.intent import Intent, exit_corner_for, intent_from_corners
from env.occlusion import building_polygon, is_visible

BUILDING = building_polygon({"x_min": -40, "x_max": -6, "y_min": 6, "y_max": 40})
EGO_BUMPER = (2.0, 8.5)


def rect(cx, cy, length=5.0, width=2.0):
    return np.array([[cx - length / 2, cy - width / 2], [cx - length / 2, cy + width / 2],
                     [cx + length / 2, cy + width / 2], [cx + length / 2, cy - width / 2]])


def test_intent_from_corners():
    assert intent_from_corners(1, 3) == Intent.STRAIGHT
    assert intent_from_corners(1, 0) == Intent.RIGHT
    assert intent_from_corners(1, 2) == Intent.LEFT
    assert intent_from_corners(3, 2) == Intent.RIGHT


def test_exit_corner_roundtrip():
    for entry in range(4):
        for intent in Intent:
            assert intent_from_corners(entry, exit_corner_for(entry, intent)) == intent


def test_car_behind_building_is_hidden():
    assert not is_visible(EGO_BUMPER, rect(-30, 2), BUILDING, 60)


def test_same_car_visible_without_building():
    assert is_visible(EGO_BUMPER, rect(-30, 2), Polygon(), 60)


def test_car_near_the_corner_is_visible():
    assert is_visible(EGO_BUMPER, rect(-11, 2), BUILDING, 60)


def test_out_of_range_is_not_visible():
    assert not is_visible(EGO_BUMPER, rect(-100, 2), Polygon(), 60)
