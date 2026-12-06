import numpy as np

from experiments.sweep import baseline_rows


def test_baseline_rows_share_driving_return():
    eps = [{"drive_return": 0.5, "requests": 4, "bits": 8, "success": 1, "collision": 0, "time": 7.0},
           {"drive_return": -1.0, "requests": 2, "bits": 4, "success": 0, "collision": 1, "time": 9.0}]
    a, b = baseline_rows("full", eps, [0.01, 0.1])
    assert a["drive_return"] == b["drive_return"]
    assert np.isclose(a["net_return"] - b["net_return"], (0.1 - 0.01) * a["requests"])
