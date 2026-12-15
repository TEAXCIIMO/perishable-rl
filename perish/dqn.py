"""Deep RL agents for the dual-sourcing perishable-inventory MDP.

Three variants share one training loop (Double DQN, replay, target net):
  joint     : one Q-value per (regular, express) pair, 9 x 5 = 45 outputs
  branching : action-branching architecture (Tavakoli et al., 2018), one
              head per supplier, 9 + 5 outputs
  residual  : Q-values over corrections (dr, de) in {-D..D}^2 that are added
              to a tuned base policy (DIP-EW): q = clip(base(s) + delta)
Feature flags `use_age` / `use_dow` support the ablation study.
"""
import copy
import time

import numpy as np
import torch
import torch.nn as nn

from .config import Instance
from .env import demand_mean, evaluate_val, split, step

REWARD_SCALE = 10.0


class Net(nn.Module):
    def __init__(self, n_in, heads, hidden=128):
        super().__init__()
        self.torso = nn.Sequential(nn.Linear(n_in, hidden), nn.ReLU(),
                                   nn.Linear(hidden, hidden), nn.ReLU())
        self.heads = nn.ModuleList([nn.Linear(hidden, h) for h in heads])

    def forward(self, x):
        z = self.torso(x)
        return [hd(z) for hd in self.heads]


class ResidualNet(nn.Module):
    """Q(s, delta) = V(s) + A(s, delta) - A(s, 0): the zero correction (= the
    base policy) has advantage exactly 0, so the base policy is represented
    exactly at initialisation (A-head initialised to zero)."""

    def __init__(self, n_in, n_out, hidden=128, v0=0.0):
        super().__init__()
        self.torso = nn.Sequential(nn.Linear(n_in, hidden), nn.ReLU(),
                                   nn.Linear(hidden, hidden), nn.ReLU())
        self.v = nn.Linear(hidden, 1)
        self.a = nn.Linear(hidden, n_out)
        nn.init.zeros_(self.a.weight)
        nn.init.zeros_(self.a.bias)
        nn.init.zeros_(self.v.weight)
        nn.init.constant_(self.v.bias, v0)
        self.center = n_out // 2

    def advantages(self, x):
        z = self.torso(x)
        a = self.a(z)
        return self.v(z), a - a[:, self.center:self.center + 1]

    def forward(self, x):
        v, adv = self.advantages(x)
        return [v + adv]


class Agent:
    def __init__(self, inst: Instance, mode="joint", base=None, delta=2,
                 use_age=True, use_dow=True, hidden=128, v0=0.0, trust=0.0, dueling=False):
        assert mode in ("joint", "branching", "residual")
        self.inst, self.mode, self.base, self.delta = inst, mode, base, delta
        self.use_age, self.use_dow, self.trust = use_age, use_dow, trust
        self._base_cache = (None, None)
        if mode == "joint":
            self.heads = [inst.n_actions]
        elif mode == "branching":
            self.heads = [inst.Qr + 1, inst.Qe + 1]
        else:
            self.heads = [(2 * delta + 1) ** 2]
        if dueling:
            self.net = ResidualNet(self.n_features(), self.heads[0], hidden, v0)
        else:
            self.net = Net(self.n_features(), self.heads, hidden)

    def base_orders(self, s):
        """Base-policy orders, cached for the last state batch: features() and
        to_orders() are called on the same array, and DIP-EW runs an L_r-day
        projection per call. States are never modified in place after use."""
        if self._base_cache[0] is not s:
            self._base_cache = (s, self.base(s))
        return self._base_cache[1]

    # ----- features -------------------------------------------------------
    def n_features(self):
        inst = self.inst
        n = (inst.m - 1 if self.use_age else 1) + (inst.Lr - 1) + 1
        n += 8 if self.use_dow else 0           # one-hot weekday + next-day mean
        n += 2 if self.mode == "residual" else 0
        return n

    def features(self, s):
        inst = self.inst
        x, pipe, dow = split(inst, s)
        f = [x / inst.C if self.use_age else x.sum(1, keepdims=True) / inst.C,
             pipe / inst.Qr,
             (x.sum(1, keepdims=True) + pipe.sum(1, keepdims=True)) / (inst.C + inst.Qr * (inst.Lr - 1))]
        if self.use_dow:
            f.append(np.eye(7)[dow.astype(int)])
            f.append(demand_mean(inst, dow)[:, None] / (2 * inst.lam))
        if self.mode == "residual":
            r, e = self.base_orders(s)
            f += [r[:, None] / inst.Qr, e[:, None] / inst.Qe]
        return np.concatenate(f, axis=1).astype(np.float32)

    # ----- actions --------------------------------------------------------
    def greedy(self, feats):
        with torch.no_grad():
            x = torch.from_numpy(feats)
            if isinstance(self.net, ResidualNet) and self.trust > 0:
                # deviate from the base policy only if the estimated advantage
                # of the best correction exceeds a trust margin
                _, adv = self.net.advantages(x)
                best = adv.argmax(1)
                keep = adv.gather(1, best[:, None]).squeeze(1) <= self.trust
                best[keep] = self.net.center
                return best.numpy()[:, None]
            outs = self.net(x)
        return np.stack([o.argmax(1).numpy() for o in outs], axis=1)   # (N, n_heads)

    def random_actions(self, rng, n):
        return np.stack([rng.integers(0, h, n) for h in self.heads], axis=1)

    def to_orders(self, s, a):
        inst = self.inst
        if self.mode == "joint":
            return a[:, 0] // (inst.Qe + 1), a[:, 0] % (inst.Qe + 1)
        if self.mode == "branching":
            return a[:, 0], a[:, 1]
        width = 2 * self.delta + 1
        dr, de = a[:, 0] // width - self.delta, a[:, 0] % width - self.delta
        r, e = self.base_orders(s)
        return np.clip(r + dr, 0, inst.Qr), np.clip(e + de, 0, inst.Qe)

    def __call__(self, s):
        return self.to_orders(s, self.greedy(self.features(s)))


def train(inst: Instance, mode="joint", base=None, seed=0, steps=300_000, n_envs=16,
          lr=5e-4, batch=128, buffer=200_000, learn_start=5_000, transitions_per_update=8,
          target_every=1_000, eps_start=None, eps_end=0.05, eps_frac=0.4,
          residual_init="random", trust=0.02,
          eval_every=25_000, use_age=True, use_dow=True, verbose=False):
    """residual_init="random": standard initialisation (results in the report).
    residual_init="base": dueling residual head that starts exactly at the base
    policy and deviates only when the estimated advantage exceeds `trust`
    (negative result discussed in the report)."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    g = inst.gamma
    base_init = mode == "residual" and residual_init == "base"
    v0 = -evaluate_val(inst, base)["cost"] / REWARD_SCALE / (1 - g) if base_init else 0.0
    agent = Agent(inst, mode, base, use_age=use_age, use_dow=use_dow, v0=v0,
                  trust=trust if base_init else 0.0, dueling=base_init)
    net = agent.net
    if eps_start is None:
        eps_start = 0.3 if base_init else 1.0
    tgt = copy.deepcopy(net)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    nf, nh = agent.n_features(), len(agent.heads)

    F = np.zeros((buffer, nf), np.float32)
    F2 = np.zeros((buffer, nf), np.float32)
    Ab = np.zeros((buffer, nh), np.int64)
    Rb = np.zeros(buffer, np.float32)
    ptr = size = 0

    s = np.zeros((n_envs, inst.dim))
    s[:, -1] = rng.integers(0, 7, n_envs)              # desynchronise weekdays
    f = agent.features(s)
    n_vec = steps // n_envs
    updates = 0
    curve, best = [], (np.inf, None)
    t0 = time.time()

    for it in range(n_vec):
        t = it * n_envs
        eps = max(eps_end, eps_start - (eps_start - eps_end) * t / (eps_frac * steps))
        a = agent.greedy(f)
        explore = rng.random(n_envs) < eps
        a[explore] = agent.random_actions(rng, int(explore.sum()))
        r, e = agent.to_orders(s, a)
        _, _, dow = split(inst, s)
        d = rng.poisson(demand_mean(inst, dow))
        z = rng.random(n_envs) < inst.rho
        s2, cost, _ = step(inst, s, r, e, d, z)
        f2 = agent.features(s2)

        idx = (ptr + np.arange(n_envs)) % buffer
        F[idx], F2[idx], Ab[idx], Rb[idx] = f, f2, a, -cost / REWARD_SCALE
        ptr = (ptr + n_envs) % buffer
        size = min(size + n_envs, buffer)
        s, f = s2, f2

        if size >= learn_start:
            for _ in range(max(1, n_envs // transitions_per_update)):
                b = rng.integers(0, size, batch)
                fb, f2b = torch.from_numpy(F[b]), torch.from_numpy(F2[b])
                ab, rb = torch.from_numpy(Ab[b]), torch.from_numpy(Rb[b])
                with torch.no_grad():
                    online_next = net(f2b)
                    target_next = tgt(f2b)
                    # Double DQN per head; branching averages the heads' values
                    nxt = torch.stack([tn.gather(1, on.argmax(1, keepdim=True)).squeeze(1)
                                       for on, tn in zip(online_next, target_next)], 1).mean(1)
                    y = rb + g * nxt
                qs = net(fb)
                loss = sum(nn.functional.smooth_l1_loss(q.gather(1, ab[:, i:i + 1]).squeeze(1), y)
                           for i, q in enumerate(qs)) / len(qs)
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 10.0)
                opt.step()
                updates += 1
                if updates % target_every == 0:
                    tgt.load_state_dict(net.state_dict())

        t_next = (it + 1) * n_envs
        if t_next // eval_every != t // eval_every or it == n_vec - 1:
            val = evaluate_val(inst, agent)["cost"]
            curve.append((t_next, val))
            if val < best[0]:
                best = (val, copy.deepcopy(net.state_dict()))
            if verbose:
                print(f"  [{mode}] step={t_next} eps={eps:.2f} val={val:.3f} ({time.time()-t0:.0f}s)", flush=True)

    net.load_state_dict(best[1])        # checkpoint chosen on the validation stream
    return dict(agent=agent, state_dict=best[1], curve=curve, best_val=best[0],
                seconds=time.time() - t0)


def load_agent(inst, state_dict, mode, base=None, use_age=True, use_dow=True):
    agent = Agent(inst, mode, base, use_age=use_age, use_dow=use_dow)
    agent.net.load_state_dict(state_dict)
    return agent
