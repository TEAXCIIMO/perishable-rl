"""Tabular Q-learning and SARSA on the exact state space.

Transitions are sampled through the DP tables (NEXT, COST), which were
built from `env.step`; the learner only ever observes (s, a, r, s').
One long trajectory is simulated; it starts empty on a Monday, so the
weekday of step t is t mod 7 and outcomes can be pre-sampled per step.
"""
import time

import numpy as np

from .config import Instance
from .dp import TablePolicy
from .env import evaluate_val

REWARD_SCALE = 10.0


def train_tabular(inst: Instance, tables, algo="qlearning", steps=3_000_000, seed=0,
                  eval_every=250_000, q_init=0.0, eps_start=0.3, eps_end=0.01,
                  alpha_power=0.6, alpha_min=0.01):
    NEXT, COST, PD, space = tables["NEXT"], tables["COST"], tables["PD"], tables["space"]
    A, K, S = NEXT.shape
    rng = np.random.default_rng(seed)
    g = inst.gamma
    Q = np.full((S, A), q_init, dtype=np.float64)
    N = np.zeros((S, A), dtype=np.int32)

    outcome = np.empty(steps, dtype=np.int64)
    dows = np.arange(steps) % 7
    for dw in range(7):
        idx = np.nonzero(dows == dw)[0]
        outcome[idx] = rng.choice(K, size=len(idx), p=PD[dw])
    u = rng.random(steps + 1)
    rand_a = rng.integers(0, A, size=steps + 1)
    decay_until = 0.7 * steps

    def choose(s, t):
        eps = eps_end + (eps_start - eps_end) * max(0.0, 1.0 - t / decay_until)
        return int(rand_a[t]) if u[t] < eps else int(Q[s].argmax())

    curve = []
    s = int(space.index(np.zeros((1, inst.dim)))[0])
    a = choose(s, 0)
    t0 = time.time()
    for t in range(steps):
        k = outcome[t]
        s2 = int(NEXT[a, k, s])
        rwd = -float(COST[a, k, s]) / REWARD_SCALE
        if algo == "qlearning":
            target = rwd + g * Q[s2].max()
            a2 = choose(s2, t + 1)
        elif algo == "sarsa":
            a2 = choose(s2, t + 1)
            target = rwd + g * Q[s2, a2]
        else:
            raise ValueError(algo)
        n = N[s, a] + 1
        N[s, a] = n
        alpha = max(alpha_min, n ** (-alpha_power))
        Q[s, a] += alpha * (target - Q[s, a])
        s, a = s2, a2
        if (t + 1) % eval_every == 0:
            curve.append((t + 1, evaluate_val(inst, TablePolicy(inst, space, Q.argmax(1)))["cost"]))
    return dict(policy=Q.argmax(axis=1), curve=curve, seconds=time.time() - t0,
                frac_pairs_visited=float((N > 0).mean()),
                frac_states_visited=float((N.sum(1) > 0).mean()))
