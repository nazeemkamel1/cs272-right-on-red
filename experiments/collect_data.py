"""Log episodes from the noisy gap driver, in the npz format of docs/design.md.

Usage: python -m experiments.collect_data --out data/real/v1 --train 3000 --val 300

The driver runs in mode "none" (it ignores the replies). Replies are logged for the world
model: before each observation one random region is asked for its intent with a
per-episode probability drawn from REVEAL_PS. Only intent requests are made.
"""
import argparse
import json
from pathlib import Path

import gymnasium
import numpy as np

import env  # noqa: F401  (registers right-on-red-v0)
from env.gap_driver import GapDriver
from env.intent import EMPTY_CLASS
from env.messages import Region, RequestKind, Status
from env.observation import N_REGIONS, N_SLOTS, VIEW_DIM

REVEAL_PS = (0.0, 0.1, 0.4)
NOISES = (0.0, 0.05, 0.15)


def collect_episode(e, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    reveal_p = float(REVEAL_PS[rng.integers(len(REVEAL_PS))])
    gap = float(rng.uniform(0.5, 6.0))
    noise = float(NOISES[rng.integers(len(NOISES))])
    driver = GapDriver("none", gap=gap, noise=noise, seed=seed)

    obs, _ = e.reset(seed=seed)
    driver.reset()
    rows = {k: [] for k in ("obs", "req_mask", "msg_status", "msg_intent", "bits", "true_intent",
                            "true_intent_slots", "lead_id", "ego_xy")}
    actions, rewards, terminated, truncated, outcome = [], [], [], [], []

    def snapshot(obs):
        """Possibly ask one region, then log everything about this observation."""
        req = np.zeros((N_REGIONS, 2), bool)
        status = np.zeros((N_REGIONS, 2), np.int8)
        msg_intent = np.full(N_REGIONS, -1, np.int8)
        bits = 0
        if rng.random() < reveal_p:
            region = Region(int(rng.integers(N_REGIONS)))
            reply = e.request(region, RequestKind.INTENT)
            req[region, 0] = True
            status[region, 0] = reply.status
            msg_intent[region] = int(reply.intent) if reply.status == Status.CONTENT else EMPTY_CLASS
            bits = reply.bits
            obs = e.observe()
        true_intent = np.full(N_REGIONS, EMPTY_CLASS, np.int8)
        lead_id = np.full(N_REGIONS, -1, np.int32)
        for region in Region:
            lead = e.region_lead(region)
            if lead is not None:
                true_intent[region], lead_id[region] = int(lead.intent), lead.uid
        slot_intent = np.full(N_SLOTS, -1, np.int8)
        for i, v in enumerate(e.slot_vehicles()):
            slot_intent[i] = int(v.intent)
        for k, v in zip(rows, (obs, req, status, msg_intent, bits, true_intent, slot_intent,
                               lead_id, e.vehicle.position)):
            rows[k].append(v)
        return obs

    obs = snapshot(obs)
    while True:
        action = driver.act(e, obs)
        obs, reward, term, trunc, info = e.step(action)
        actions.append(action)
        rewards.append(reward)
        terminated.append(term)
        truncated.append(trunc)
        outcome.append(2 if info["crashed"] else 1 if info["arrived"] else 0)
        obs = snapshot(obs)
        if term or trunc:
            break

    T = len(actions)
    meta = {"seed": seed, "source": "gap driver", "behavior": {"gap": gap, "noise": noise},
            "reveal_p": reveal_p, "outcome": outcome[-1],
            "stop_violation": bool(info["stop_violation"])}
    return {
        "obs": np.stack(rows["obs"]).astype(np.float32),
        "action": np.array(actions, np.int8),
        "reward": np.array(rewards, np.float32),
        "terminated": np.array(terminated, bool),
        "outcome": np.array(outcome, np.int8),
        "truncated": np.array(truncated, bool),
        "req_mask": np.stack(rows["req_mask"]),
        "msg_status": np.stack(rows["msg_status"]),
        "msg_intent": np.stack(rows["msg_intent"]),
        "msg_view": np.zeros((T + 1, N_REGIONS, VIEW_DIM), np.float32),
        "bits": np.array(rows["bits"], np.int32),
        "true_intent": np.stack(rows["true_intent"]),
        "true_intent_slots": np.stack(rows["true_intent_slots"]),
        "lead_id": np.stack(rows["lead_id"]),
        "ego_xy": np.stack(rows["ego_xy"]).astype(np.float32),
        "meta": np.array(json.dumps(meta)),
    }


def write_split(e, out_dir: Path, seeds) -> str:
    out_dir.mkdir(parents=True, exist_ok=True)
    steps, outcomes, violations, reply_steps = 0, [], 0, 0
    for seed in seeds:
        ep = collect_episode(e, seed)
        np.savez_compressed(out_dir / f"ep_{seed:06d}.npz", **ep)
        steps += len(ep["action"])
        outcomes.append(int(ep["outcome"][-1]))
        violations += json.loads(str(ep["meta"]))["stop_violation"]
        reply_steps += int(ep["req_mask"].any(axis=(1, 2)).sum())
    counts = np.bincount(outcomes, minlength=3)
    return (f"{out_dir.name}: episodes={len(outcomes)} steps={steps} arrived={counts[1]} "
            f"crashed={counts[2]} timeout={counts[0]} stop_violations={violations} "
            f"reply_share={reply_steps / (steps + len(outcomes)):.3f}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/real/v1")
    ap.add_argument("--train", type=int, default=3000)
    ap.add_argument("--val", type=int, default=300)
    ap.add_argument("--seed0", type=int, default=0)
    a = ap.parse_args()
    e = gymnasium.make("right-on-red-v0").unwrapped
    out = Path(a.out)
    print(write_split(e, out / "train", range(a.seed0, a.seed0 + a.train)), flush=True)
    print(write_split(e, out / "val", range(a.seed0 + a.train, a.seed0 + a.train + a.val)))


if __name__ == "__main__":
    main()
