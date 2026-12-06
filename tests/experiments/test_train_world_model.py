import csv
import subprocess
import sys
from pathlib import Path

import torch

from agent.world_model.model import ModelConfig, WorldModelNet
from agent.world_model.rssm import RSSMConfig
from agent.world_model.toy_data import write_dataset

ROOT = Path(__file__).resolve().parents[2]


def test_training_script_writes_checkpoint_and_log(tmp_path):
    write_dataset(tmp_path / "data" / "train", range(8))
    write_dataset(tmp_path / "data" / "val", range(100, 104))
    out = tmp_path / "run"
    # Run it the way a user would. Importing it here would clash with this test folder's name.
    subprocess.run(
        [sys.executable, "-m", "experiments.train_world_model", "--data", str(tmp_path / "data"),
         "--out", str(out), "--steps", "20", "--batch", "4", "--seq-len", "16",
         "--eval-every", "10", "--device", "cpu"],
        cwd=ROOT, check=True, capture_output=True)

    ckpt = torch.load(f"{out}.pt")
    assert ckpt["step"] == 20
    cfg = ckpt["config"]
    net = WorldModelNet(ModelConfig(**{**cfg, "rssm": RSSMConfig(**cfg["rssm"])}))
    net.load_state_dict(ckpt["model"])

    with open(f"{out}_log.csv") as f:
        rows = list(csv.reader(f))
    assert rows[0][:2] == ["step", "split"] and "reward_baseline" in rows[0]
    assert len(rows) >= 3
