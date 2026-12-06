"""Render one episode as a GIF, or open it in the live window.

Usage: python -m experiments.render_episode --driver none --seed 40000 --out none.gif
       python -m experiments.render_episode --model models/world_model.pt --comm full --out plan.gif
"""
import argparse

import gymnasium
import torch
from PIL import Image, ImageDraw

import env  # noqa: F401  (registers right-on-red-v0)
from env.gap_driver import GapDriver
from env.messages import Status


def label(frame, lines):
    img = Image.fromarray(frame)
    d = ImageDraw.Draw(img)
    for i, text in enumerate(lines):
        d.text((6, 4 + 12 * i), text, fill=(0, 0, 0))
    return img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--driver", default="none", choices=["none", "intent", "oracle"])
    ap.add_argument("--model", help="planner checkpoint, used instead of --driver")
    ap.add_argument("--comm", default="none", choices=["none", "full"], help="planner communication")
    ap.add_argument("--seed", type=int, default=40000)
    ap.add_argument("--out", default="episode.gif")
    ap.add_argument("--show", action="store_true", help="open the live window instead of saving")
    args = ap.parse_args()

    torch.set_num_threads(2)
    e = gymnasium.make("right-on-red-v0", render_mode="human" if args.show else "rgb_array").unwrapped
    asked = []
    request = e.request
    e.request = lambda region, kind: asked.append((region, kind, request(region, kind))) or asked[-1][2]

    if args.model:
        from agent.driving import Driver, ask_both_regions, never
        from agent.world_model.dreamer import load
        import numpy as np
        d, name = Driver(e, load(args.model, "cpu")), f"planner, {args.comm} comm"
        d.reset(args.seed)
        rng, pick = np.random.default_rng(args.seed), ask_both_regions if args.comm == "full" else never
        step = lambda: d.step(pick(e, d.state, rng) if d.deciding else ())[1:]
    else:
        g, name = GapDriver(args.driver), "gap driver, " + args.driver
        obs, _ = e.reset(seed=args.seed)
        g.reset()
        state = {"obs": obs}

        def step():
            state["obs"], _, term, trunc, info = e.step(g.act(e, state["obs"]))
            return term, trunc, info

    frames = [label(e.render(), [name, "t = 0.0 s"])] if not args.show else []
    while True:
        asked.clear()
        term, trunc, info = step()
        lines = [name, f"t = {e.time:.1f} s"]
        for region, kind, reply in asked:
            what = "empty" if reply.status == Status.EMPTY else (reply.intent.name.lower() if reply.intent is not None else "view")
            lines.append(f"asked {region.name.lower()} {kind.name.lower()}: {what}")
        frame = e.render()
        if not args.show:
            frames.append(label(frame, lines))
        if term or trunc:
            break
    outcome = "crashed" if info["crashed"] else "arrived" if info["arrived"] else "timed out"
    if args.show:
        print(outcome)
        return
    frames += [label(frame, [name, f"t = {e.time:.1f} s", outcome.upper()])] * 5
    frames[0].save(args.out, save_all=True, append_images=frames[1:], duration=200, loop=0)
    print(outcome, args.out, len(frames), "frames")


if __name__ == "__main__":
    main()
