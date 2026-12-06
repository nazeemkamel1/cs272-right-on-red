import json
import math
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path

import torch

from agent.world_model.model import ModelConfig, WorldModelNet
from agent.world_model.rssm import RSSMConfig
from agent.world_model.toy_data import write_dataset

ROOT = Path(__file__).resolve().parents[2]
CFG = ModelConfig(rssm=RSSMConfig(deter=32, n_cat=4, n_class=4, hidden=32), head_hidden=32)


def numbers(x):
    if isinstance(x, dict):
        for v in x.values():
            yield from numbers(v)
    elif isinstance(x, (int, float)):
        yield x


def test_checks_run_on_an_untrained_model(tmp_path):
    write_dataset(tmp_path / "val", range(200, 224))
    torch.manual_seed(0)
    torch.save({"model": WorldModelNet(CFG).state_dict(), "config": asdict(CFG), "step": 0},
               tmp_path / "m.pt")
    out = tmp_path / "checks"
    # Run it the way a user would. Importing it here would clash with this test folder's name.
    subprocess.run(
        [sys.executable, "-m", "experiments.check_world_model", "--model", str(tmp_path / "m.pt"),
         "--data", str(tmp_path / "val"), "--out", str(out)],
        cwd=ROOT, check=True, capture_output=True)

    assert (out / "open_loop.png").stat().st_size > 0
    assert (out / "belief.png").stat().st_size > 0
    res = json.loads((out / "checks.json").read_text())
    assert res["futures"]["n_states"] > 0
    assert all(math.isfinite(v) for v in numbers(res))


def test_reply_block_marks_the_region_the_car_is_in():
    from agent.world_model.checks import reply_block
    from agent.world_model.toy_data import ToyConfig
    from env.intent import Intent
    from env.messages import Region, Status
    from env.observation import REGION_MSG_DIM, MSG_INTENT_STATUS

    # A car at 60 m is past the near/far split, so it is in the FAR region.
    assert 60.0 >= ToyConfig().near_far_split
    blk = reply_block(Intent.STRAIGHT, Region.FAR)[0]

    def status(r):
        sl = blk[r * REGION_MSG_DIM:(r + 1) * REGION_MSG_DIM][MSG_INTENT_STATUS]
        return int(sl.argmax())

    assert status(Region.FAR) == int(Status.CONTENT)
    assert status(Region.NEAR) == int(Status.NOT_ASKED)
