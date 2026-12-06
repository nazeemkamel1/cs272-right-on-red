"""Compact PPO for discrete actions, in the style of CleanRL's ppo.py.

Several environments are stepped one after another in a plain loop, which suits a slow
environment. An environment's info dict carries "episode" (a dict with return, requests,
success, collision) on the step that ends an episode.
"""
import numpy as np
import torch
from torch import nn


class Policy(nn.Module):
    def __init__(self, obs_dim, n_actions=3, hidden=64):
        super().__init__()
        self.obs_dim, self.n_actions, self.hidden = obs_dim, n_actions, hidden
        self.actor = nn.Sequential(nn.Linear(obs_dim, hidden), nn.Tanh(), nn.Linear(hidden, hidden),
                                   nn.Tanh(), nn.Linear(hidden, n_actions))
        self.critic = nn.Sequential(nn.Linear(obs_dim, hidden), nn.Tanh(), nn.Linear(hidden, hidden),
                                    nn.Tanh(), nn.Linear(hidden, 1))

    def dist(self, obs):
        return torch.distributions.Categorical(logits=self.actor(obs))

    def value(self, obs):
        return self.critic(obs).squeeze(-1)

    @torch.no_grad()
    def act(self, obs, greedy=False):
        logits = self.actor(torch.as_tensor(obs, dtype=torch.float32))
        return int(logits.argmax()) if greedy else int(torch.distributions.Categorical(logits=logits).sample())


def save_policy(policy, path):
    torch.save({"obs_dim": policy.obs_dim, "n_actions": policy.n_actions, "hidden": policy.hidden,
                "state": policy.state_dict()}, path)


def load_policy(path):
    ck = torch.load(path, map_location="cpu")
    policy = Policy(ck["obs_dim"], ck["n_actions"], ck["hidden"])
    policy.load_state_dict(ck["state"])
    return policy


def train(envs, policy, total_steps, log, n_steps=64, epochs=4, minibatches=4, lr=3e-4, gamma=0.99,
          lam=0.95, clip=0.2, ent_coef=0.01, vf_coef=0.5, max_grad_norm=0.5, seed=0):
    """Train for about total_steps env steps. log(row) is called once per update with a dict."""
    torch.manual_seed(seed)
    opt = torch.optim.Adam(policy.parameters(), lr=lr)
    n_envs = len(envs)
    obs = np.stack([e.reset()[0] for e in envs])
    shape = (n_steps, n_envs)
    buf_obs = torch.zeros(*shape, policy.obs_dim)
    buf_act = torch.zeros(shape, dtype=torch.long)
    buf_logp, buf_rew, buf_done, buf_val = (torch.zeros(shape) for _ in range(4))
    steps, update = 0, 0
    while steps < total_steps:
        episodes = []
        for t in range(n_steps):
            o = torch.as_tensor(obs, dtype=torch.float32)
            with torch.no_grad():
                d = policy.dist(o)
                a = d.sample()
                buf_logp[t], buf_val[t] = d.log_prob(a), policy.value(o)
            buf_obs[t], buf_act[t] = o, a
            for i, e in enumerate(envs):
                ob, r, term, trunc, info = e.step(int(a[i]))
                buf_rew[t, i], buf_done[t, i] = r, float(term or trunc)
                if term or trunc:
                    episodes.append(info["episode"])
                    ob, _ = e.reset()
                obs[i] = ob
            steps += n_envs
        with torch.no_grad():
            last = policy.value(torch.as_tensor(obs, dtype=torch.float32))
        adv = torch.zeros(shape)
        gae = torch.zeros(n_envs)
        for t in reversed(range(n_steps)):
            next_val = last if t == n_steps - 1 else buf_val[t + 1]
            not_done = 1.0 - buf_done[t]
            delta = buf_rew[t] + gamma * next_val * not_done - buf_val[t]
            gae = delta + gamma * lam * not_done * gae
            adv[t] = gae
        ret = adv + buf_val

        b_obs, b_act, b_logp = buf_obs.reshape(-1, policy.obs_dim), buf_act.reshape(-1), buf_logp.reshape(-1)
        b_adv, b_ret = adv.reshape(-1), ret.reshape(-1)
        n = len(b_obs)
        for _ in range(epochs):
            perm = torch.randperm(n)
            for idx in perm.chunk(minibatches):
                d = policy.dist(b_obs[idx])
                ratio = (d.log_prob(b_act[idx]) - b_logp[idx]).exp()
                a = b_adv[idx]
                a = (a - a.mean()) / (a.std() + 1e-8) if len(idx) > 1 else a
                pg = torch.max(-a * ratio, -a * ratio.clamp(1 - clip, 1 + clip)).mean()
                vf = 0.5 * (policy.value(b_obs[idx]) - b_ret[idx]).square().mean()
                loss = pg + vf_coef * vf - ent_coef * d.entropy().mean()
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(policy.parameters(), max_grad_norm)
                opt.step()
        update += 1
        mean = lambda k: float(np.mean([ep[k] for ep in episodes])) if episodes else float("nan")
        log({"update": update, "steps": steps, "episodes": len(episodes), "return": mean("return"),
             "requests": mean("requests"), "success": mean("success"), "collision": mean("collision"),
             "loss": loss.item()})
