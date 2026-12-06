def test_packages_importable():
    import env, agent  # noqa: F401


def test_stock_intersection_runs():
    import gymnasium as gym, highway_env  # noqa: F401
    e = gym.make("intersection-v2")
    obs, info = e.reset(seed=0)
    for _ in range(5):
        obs, r, term, trunc, info = e.step(e.action_space.sample())
    assert e.unwrapped.config["neighbour_vehicles_connected_lanes"] is True
