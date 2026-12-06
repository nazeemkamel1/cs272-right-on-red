import pytest


@pytest.fixture
def make_env():
    def _make(seed: int = 0, **config):
        from env.right_on_red_env import RightOnRedEnv
        e = RightOnRedEnv(config=config)
        e.reset(seed=seed)
        return e
    return _make
