"""Checks for the trained world model, run on held-out toy episodes.

True intents are read here to score the model. They are never fed to it.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from agent.world_model.data import SequenceSampler
from agent.world_model.interface import ACTION_IDLE, encode_message, no_message
from agent.world_model.losses import symlog
from agent.world_model.toy_data import ToyConfig
from env.intent import EMPTY_CLASS, Intent
from env.messages import Region, Reply, RequestKind, Status
from env.observation import EGO_DIM, split_obs

PRESENT = EGO_DIM          # "present" flag of the first car slot
SLOT_DIST = EGO_DIM + 1    # its distance to the conflict point, divided by 100
TOY = ToyConfig()
# A turning car leaves the road at turn_off_dist, so a car still decoded this far past it
# is going straight.
STRAIGHT_DIST = TOY.turn_off_dist - 4.0
# Episodes end soon after the ego turns, so the data seldom shows a straight car this deep.
# A looser margin is reported next to it.
STRAIGHT_DIST_LOOSE = TOY.turn_off_dist - 2.0
HORIZON = 25               # steps, enough for a car at the edge of view to reach the conflict point
N_FUTURES = 200


# ---- helpers on one episode ----

def reply_block(intent: Intent, region: int) -> np.ndarray:
    """Message block with an intent reply in the given region (0 near, 1 far)."""
    reply = Reply(Status.CONTENT, intent=intent)
    return encode_message({(Region(region), RequestKind.INTENT): reply})[None]


def car_region(ep, t):
    """Region of the car at step t, or None. Privileged: scoring only."""
    hit = np.flatnonzero(ep["true_intent"][t] != EMPTY_CLASS)
    return int(hit[0]) if len(hit) else None


def hidden_steps(ep):
    """Steps where a car exists but the ego cannot see it."""
    core, _ = split_obs(ep["obs"])
    return [t for t in range(len(core)) if car_region(ep, t) is not None and core[t, PRESENT] < 0.5]


def run_history(model, ep, upto, replies=None, natural_msgs=False):
    """Observe steps 0..upto of an episode.

    replies maps a step to a message block, folded in with update_message after that step's
    observe. By default no messages are given; natural_msgs uses the ones stored in the data.
    """
    core, msg = split_obs(ep["obs"])
    replies = replies or {}
    state = model.initial_state(1)
    for t in range(upto + 1):
        if t > 0:
            state = model.record_action(state, int(ep["action"][t - 1]))
        block = msg[t][None] if natural_msgs else empty_block()
        state = model.observe(state, core[t][None], block)
        if t in replies:
            state = model.update_message(state, replies[t])
    return state


def empty_block() -> np.ndarray:
    return no_message(1).numpy()


# ---- 1. held-out errors ----

def heldout_errors(model, val_eps, n_batches=20, seq_len=32, batch_size=16):
    """One-step posterior errors (symlog space) next to a predict-the-mean baseline."""
    all_cores = np.concatenate([split_obs(e["obs"])[0] for e in val_eps])
    obs_mean = symlog(torch.from_numpy(all_cores)).mean(0).to(model.device)
    reward_mean = float(symlog(torch.from_numpy(np.concatenate([e["reward"] for e in val_eps]))).mean())
    sampler = SequenceSampler(val_eps, seq_len, batch_size, seed=123, device=model.device)
    out = dict.fromkeys(["obs", "obs_baseline", "reward", "reward_baseline"], 0.0)
    with torch.no_grad():
        for _ in range(n_batches):
            b = sampler.sample()
            _, m = model.net.loss(b)
            valid = b.mask.float()
            keep = valid * (~b.is_first).float()
            base_obs = (symlog(b.obs) - obs_mean).square().sum(-1)
            base_reward = (symlog(b.reward) - reward_mean).square()
            out["obs"] += m["obs"] / n_batches
            out["reward"] += m["reward"] / n_batches
            out["obs_baseline"] += ((base_obs * valid).sum() / valid.sum()).item() / n_batches
            out["reward_baseline"] += ((base_reward * keep).sum() / keep.sum()).item() / n_batches
    return out


# ---- 2. open-loop rollout ----

def open_loop(model, val_eps, plot_path, n_obs=10, n_ahead=20, n_samples=8, n_plot=3, max_eps=40):
    """Observe n_obs real steps, imagine n_ahead more with the real actions, compare to reality."""
    usable = [e for e in val_eps if len(e["obs"]) >= n_obs + n_ahead]
    errs, plotted = [], []
    for ep in usable[:max_eps]:
        core, _ = split_obs(ep["obs"])
        state = run_history(model, ep, n_obs - 1, natural_msgs=True)
        state = model.record_action(state, int(ep["action"][n_obs - 1]))
        actions = torch.as_tensor(ep["action"][n_obs - 1:n_obs - 1 + n_ahead]).long()[None, None]
        pred = model.imagine_trajectory(state, actions, n_samples)["obs"][0, 0].cpu()  # [K, H, C]
        real = torch.from_numpy(core[n_obs:n_obs + n_ahead])
        errs.append((symlog(pred) - symlog(real)).square().sum(-1).mean().item())
        sees_car = (core[n_obs:n_obs + n_ahead, PRESENT] > 0.5).any()
        if sees_car and len(plotted) < n_plot:
            plotted.append((core, pred))
    fig, axes = plt.subplots(2, max(len(plotted), 1), figsize=(4 * max(len(plotted), 1), 5), squeeze=False)
    steps = np.arange(n_obs, n_obs + n_ahead)
    for col, (core, pred) in enumerate(plotted):
        real_dist = np.where(core[:, PRESENT] > 0.5, core[:, SLOT_DIST] * 100, np.nan)
        for row, (name, real_y, pred_y) in enumerate([
                ("ego turn progress", core[:, 1], pred[..., 1]),
                ("car distance (m)", real_dist,
                 torch.where(pred[..., PRESENT] > 0.5, pred[..., SLOT_DIST] * 100, torch.nan))]):
            ax = axes[row, col]
            ax.plot(steps, pred_y.numpy().T, color="C1", alpha=0.4, lw=1)
            ax.plot(np.arange(n_obs + n_ahead), real_y[:n_obs + n_ahead], color="k", lw=2)
            ax.axvline(n_obs - 0.5, color="gray", ls="--")
            ax.set_ylabel(name)
            ax.set_xlabel("step")
    fig.suptitle("Open loop: black = real, orange = imagined (dashed line = where observing stops)")
    fig.tight_layout()
    fig.savefig(plot_path, dpi=120)
    plt.close(fig)
    return {"obs_err": float(np.mean(errs)) if errs else float("nan"), "n_episodes": len(errs)}


# ---- 3. the 200-future test ----

def future_test(model, val_eps, max_eps=100, n_futures=N_FUTURES, horizon=HORIZON):
    """Imagine futures from a state where a car is hidden, with and without an intent reply.

    The state is the last step at which the episode's car is still hidden, and only episodes
    where the car is visible at the next step are used (otherwise the ego finishes its turn
    first and the car never appears). History is observed with no messages. Imagined steps
    count only while predicted survival is above 0.5, so a car that "appears" after a
    predicted episode end is ignored. A future has "a car" if the decoded first slot is present at some step,
    and the car "goes straight" if the slot is present with distance below STRAIGHT_DIST at
    some step (a turning car is gone before that). The same is counted with STRAIGHT_DIST_LOOSE.
    """
    conditions = {"no reply": None, "STRAIGHT reply": Intent.STRAIGHT, "RIGHT reply": Intent.RIGHT}
    tally = {c: {"futures": 0, "car": 0, "straight": 0, "loose": 0} for c in conditions}
    n_states, true_straight, state_steps = 0, 0, []
    idle = torch.full((1, 1, horizon), ACTION_IDLE, dtype=torch.long)
    for ep in val_eps:
        hidden = hidden_steps(ep)
        if not hidden or n_states >= max_eps:
            continue
        t = hidden[-1]
        core = split_obs(ep["obs"])[0]
        if t + 1 >= len(core) or core[t + 1, PRESENT] < 0.5:
            continue
        n_states += 1
        state_steps.append(t)
        true_straight += int(ep["true_intent"][t][car_region(ep, t)] == Intent.STRAIGHT)
        state = run_history(model, ep, t)
        for name, intent in conditions.items():
            st = state if intent is None else model.update_message(state, reply_block(intent, car_region(ep, t)))
            out = model.imagine_trajectory(st, idle, n_futures)
            obs = out["obs"][0, 0].cpu()  # [K, H, C]
            # Survival before each step: product of (1 - term_prob) over earlier steps.
            term = out["term_prob"][0, 0].cpu()
            alive = torch.cumprod(1 - term, dim=-1)
            alive = torch.cat([torch.ones_like(alive[:, :1]), alive[:, :-1]], dim=-1)
            present = (obs[..., PRESENT] > 0.5) & (alive > 0.5)
            straight = (present & (obs[..., SLOT_DIST] * 100 < STRAIGHT_DIST)).any(-1)
            tally[name]["futures"] += n_futures
            tally[name]["car"] += int(present.any(-1).sum())
            tally[name]["straight"] += int(straight.sum())
            loose = (present & (obs[..., SLOT_DIST] * 100 < STRAIGHT_DIST_LOOSE)).any(-1)
            tally[name]["loose"] += int(loose.sum())
    rows = {}
    for name, c in tally.items():
        rows[name] = {
            "car_share": c["car"] / max(c["futures"], 1),
            "straight_share": c["straight"] / c["car"] if c["car"] else None,
            "straight_share_loose": c["loose"] / c["car"] if c["car"] else None,
        }
    # Data-based target for "no reply": among validation episodes with no car seen up to the
    # mean state step, the share where a car becomes visible within the horizon.
    t_mean = int(round(np.mean(state_steps))) if state_steps else 0
    unseen = appears = 0
    for ep in val_eps:
        present = split_obs(ep["obs"])[0][:, PRESENT] > 0.5
        if len(present) > t_mean and not present[:t_mean + 1].any():
            unseen += 1
            appears += int(present[t_mean + 1:t_mean + 1 + horizon].any())
    return {"n_states": n_states, "true_straight_share": true_straight / max(n_states, 1),
            "no_reply_target": appears / max(unseen, 1), "target_step": t_mean,
            "conditions": rows}


# ---- 4. message check ----

def message_check(model, val_eps, max_eps=250):
    """Message-head accuracy on a repeat intent request, split by what the request is about.

    empty: the region has no car. first: a hidden car, nothing has been revealed yet.
    known: a hidden car whose intent was revealed earlier in the episode (reply at its first
    hidden step, folded in with update_message). "known 1-5 steps" and "known >5 steps" split
    the same cases by the steps since the reply.
    Accuracy is the argmax over all four classes (acc4) and over the three intents only (acc3).
    """
    names = ("empty", "first", "known", "known 1-5 steps", "known >5 steps")
    cases = {c: {"n": 0, "acc4": 0, "acc3": 0, "p_true": 0.0} for c in names}

    def score(case, probs, label):
        c = cases[case]
        c["n"] += 1
        c["acc4"] += int(probs.argmax() == label)
        c["acc3"] += int(probs[:3].argmax() == label) if label != EMPTY_CLASS else 0
        c["p_true"] += float(probs[label])

    for ep in val_eps[:max_eps]:
        core, _ = split_obs(ep["obs"])
        hidden = set(hidden_steps(ep))
        # No replies at all: every request is a first request.
        state = model.initial_state(1)
        for t in range(len(core)):
            if t > 0:
                state = model.record_action(state, int(ep["action"][t - 1]))
            state = model.observe(state, core[t][None], empty_block())
            probs = model.message_probs(state)[0].cpu().numpy()
            for r in range(2):
                label = int(ep["true_intent"][t, r])
                if label == EMPTY_CLASS:
                    score("empty", probs[r], label)
                elif t in hidden:
                    score("first", probs[r], label)
        if hidden:
            t0 = min(hidden)
            r0 = car_region(ep, t0)
            reply = reply_block(Intent(int(ep["true_intent"][t0, r0])), r0)
            state = model.initial_state(1)
            for t in range(len(core)):
                if t > 0:
                    state = model.record_action(state, int(ep["action"][t - 1]))
                state = model.observe(state, core[t][None], empty_block())
                if t == t0:
                    state = model.update_message(state, reply)
                elif t > t0 and t in hidden:
                    probs = model.message_probs(state)[0].cpu().numpy()
                    r = car_region(ep, t)
                    label = int(ep["true_intent"][t, r])
                    score("known", probs[r], label)
                    score("known 1-5 steps" if t - t0 <= 5 else "known >5 steps", probs[r], label)
    out = {}
    for name, c in cases.items():
        n = max(c["n"], 1)
        out[name] = {"n": c["n"], "acc4": c["acc4"] / n, "acc3": c["acc3"] / n if name != "empty" else None,
                     "p_true": c["p_true"] / n}
    return out


# ---- 5. belief plot ----

def belief_plot(model, val_eps, plot_path):
    """P(straight) from the message head for the car's region, over one straight and one turning car."""
    picks = {}
    for ep in val_eps:
        hidden = hidden_steps(ep)
        if not hidden:
            continue
        intent = int(ep["true_intent"][hidden[0]][car_region(ep, hidden[0])])
        picks.setdefault("straight" if intent == Intent.STRAIGHT else "turning", ep)
        if len(picks) == 2:
            break
    fig, axes = plt.subplots(1, len(picks), figsize=(5.5 * len(picks), 3.5), squeeze=False)
    for ax, (name, ep) in zip(axes[0], picks.items()):
        core, _ = split_obs(ep["obs"])
        t0 = hidden_steps(ep)[0]
        r0 = car_region(ep, t0)
        reply = reply_block(Intent(int(ep["true_intent"][t0, r0])), r0)
        for label, replies in (("no reply", {}), ("reply at first hidden step", {t0: reply})):
            state = model.initial_state(1)
            ts, ps = [], []
            for t in range(len(core)):
                if t > 0:
                    state = model.record_action(state, int(ep["action"][t - 1]))
                state = model.observe(state, core[t][None], empty_block())
                if t in replies:
                    state = model.update_message(state, replies[t])
                r = car_region(ep, t)
                if r is not None:
                    ts.append(t)
                    ps.append(float(model.message_probs(state)[0, r, Intent.STRAIGHT]))
            ax.plot(ts, ps, label=label)
        seen = np.flatnonzero(core[:, PRESENT] > 0.5)
        if len(seen):
            ax.axvline(seen[0], color="gray", ls="--", label="car becomes visible")
        ax.axvline(t0, color="C1", ls=":", lw=1)
        ax.set_title(f"{name} car")
        ax.set_xlabel("step")
        ax.set_ylabel("P(STRAIGHT) in the car's region")
        ax.set_ylim(-0.02, 1.02)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(plot_path, dpi=120)
    plt.close(fig)
    return {"episodes": list(picks)}
