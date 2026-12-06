"""Log episodes from the noisy gap driver, in the npz format of docs/design.md.

Usage: python -m experiments.collect_data --out data/real/v2 --train 3000 --val 300

Each episode draws one of six request patterns (see PATTERNS). In patterns 0 to 4 the driver
ignores the replies ("none" mode, or "oracle" mode for its go decision in half of them) and
the requests are made here. In the last pattern the driver asks both regions itself, in
"intent" mode. Only intent requests are made.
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

NOISES = (0.0, 0.05, 0.15)
PATTERNS = ("none", "one region p=0.1", "one region p=0.4", "both regions p=0.4",
            "both regions every step", "driver asks")
# For each pattern: (chance per step of asking, number of regions asked). Pattern 5 is made by the driver.
PATTERN_REQUESTS = ((0.0, 0), (0.1, 1), (0.4, 1), (0.4, 2), (1.0, 2), (0.0, 0))
DRIVER_ASKS = 5


def collect_episode(e, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    pattern = int(rng.integers(len(PATTERNS)))
    reveal_p, n_asked = PATTERN_REQUESTS[pattern]
    gap = float(rng.uniform(0.5, 6.0))
    noise = float(NOISES[rng.integers(len(NOISES))])
    # Patterns 0 to 4 use the none driver, half of them with the oracle's go decision.
    if pattern == DRIVER_ASKS:
        mode = "intent"
    else:
        mode = "oracle" if rng.random() < 0.5 else "none"
    driver = GapDriver(mode, gap=gap, noise=noise, seed=seed)

    obs, _ = e.reset(seed=seed)
    driver.reset()
    rows = {k: [] for k in ("obs", "req_mask", "msg_status", "msg_intent", "bits", "true_intent",
                            "true_intent_slots", "lead_id", "ego_xy")}
    actions, rewards, terminated, truncated, outcome = [], [], [], [], []

    def ask():
        """Patterns 0 to 4: ask one or both regions with the pattern's chance."""
        if n_asked and rng.random() < reveal_p:
            if n_asked == 2:
                regions = list(Region)
            else:
                regions = [Region(int(rng.integers(N_REGIONS)))]
            for region in regions:
                e.request(region, RequestKind.INTENT)

    def snapshot(n_before):
        """Log everything about this observation. The requests made since n_before are the ones
        whose replies are in it (made by ask() or by the driver)."""
        req = np.zeros((N_REGIONS, 2), bool)
        status = np.zeros((N_REGIONS, 2), np.int8)
        msg_intent = np.full(N_REGIONS, -1, np.int8)
        bits = 0
        for region, kind in e.requests[n_before:]:
            reply = e.replies[(region, kind)]
            req[region, 0] = True
            status[region, 0] = reply.status
            msg_intent[region] = int(reply.intent) if reply.status == Status.CONTENT else EMPTY_CLASS
            bits += reply.bits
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

    while True:
        n_before = len(e.requests)
        ask()
        action = driver.act(e, e.observe())
        snapshot(n_before)
        obs, reward, term, trunc, info = e.step(action)
        actions.append(action)
        rewards.append(reward)
        terminated.append(term)
        truncated.append(trunc)
        outcome.append(2 if info["crashed"] else 1 if info["arrived"] else 0)
        if term or trunc:
            break
    n_before = len(e.requests)
    ask()
    snapshot(n_before)

    T = len(actions)
    meta = {"seed": seed, "source": "gap driver", "behavior": {"gap": gap, "noise": noise, "mode": mode},
            "pattern": pattern, "reveal_p": reveal_p, "outcome": outcome[-1],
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
    patterns = np.zeros(len(PATTERNS), int)
    for seed in seeds:
        ep = collect_episode(e, seed)
        np.savez_compressed(out_dir / f"ep_{seed:06d}.npz", **ep)
        steps += len(ep["action"])
        outcomes.append(int(ep["outcome"][-1]))
        meta = json.loads(str(ep["meta"]))
        violations += meta["stop_violation"]
        patterns[meta["pattern"]] += 1
        reply_steps += int(ep["req_mask"].any(axis=(1, 2)).sum())
    counts = np.bincount(outcomes, minlength=3)
    return (f"{out_dir.name}: episodes={len(outcomes)} steps={steps} arrived={counts[1]} "
            f"crashed={counts[2]} timeout={counts[0]} stop_violations={violations} "
            f"reply_share={reply_steps / (steps + len(outcomes)):.3f} patterns={patterns.tolist()}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/real/v2")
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
