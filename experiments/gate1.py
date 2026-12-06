"""Oracle check: does knowing the intents help the gap driver?

Usage: python -m experiments.gate1 --episodes 200
Runs the driver in each information mode on the same episode seeds.
"""
import argparse

import gymnasium
import numpy as np

import env  # noqa: F401  (registers right-on-red-v0)
from env.gap_driver import GapDriver


def run_episode(e, driver, seed):
    obs, _ = e.reset(seed=seed)
    driver.reset()
    total = 0.0
    while True:
        obs, reward, terminated, truncated, info = e.step(driver.act(e, obs))
        total += reward
        if terminated or truncated:
            return total, info


def run_mode(mode, episodes, seed0, gap):
    e = gymnasium.make("right-on-red-v0").unwrapped
    driver = GapDriver(mode, gap=gap)
    rows = [run_episode(e, driver, seed0 + i) for i in range(episodes)]
    infos = [r[1] for r in rows]
    return {
        "return": np.array([r[0] for r in rows]),
        "crash": np.array([i["crashed"] for i in infos], float),
        "success": np.array([i["arrived"] for i in infos], float),
        "time": np.array([i["time"] for i in infos if i["arrived"]]),
        "violation": np.array([i["stop_violation"] for i in infos], float),
        "requests": np.array([len(i["requests"]) for i in infos], float),
        "bits": np.array([i["bits"] for i in infos], float),
    }


def se(x):
    return x.std(ddof=1) / np.sqrt(len(x)) if len(x) > 1 else 0.0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=200)
    parser.add_argument("--seed0", type=int, default=20000)
    parser.add_argument("--gap", type=float, default=4.0)
    args = parser.parse_args()

    results = {m: run_mode(m, args.episodes, args.seed0, args.gap) for m in ("none", "intent", "oracle")}
    print(f"{args.episodes} episodes per mode, seeds {args.seed0}.., gap {args.gap} s")
    print(f"{'mode':8s} {'return':>13s} {'collision':>10s} {'success':>8s} {'time (s)':>10s} "
          f"{'violation':>10s} {'requests':>9s} {'bits':>6s}")
    for mode, r in results.items():
        print(f"{mode:8s} {r['return'].mean():7.3f}+-{se(r['return']):.3f} "
              f"{r['crash'].mean():10.3f} {r['success'].mean():8.3f} "
              f"{r['time'].mean():6.2f}+-{se(r['time']):.2f} {r['violation'].mean():10.3f} "
              f"{r['requests'].mean():9.2f} {r['bits'].mean():6.1f}")

    none = results["none"]
    for mode in ("oracle", "intent"):
        r = results[mode]
        crash_z = (none["crash"].mean() - r["crash"].mean()) / np.hypot(se(none["crash"]), se(r["crash"]))
        ret_z = (r["return"].mean() - none["return"].mean()) / np.hypot(se(none["return"]), se(r["return"]))
        print(f"{mode} vs none: collision drop z = {crash_z:.1f}, return gain z = {ret_z:.1f}")


if __name__ == "__main__":
    main()
