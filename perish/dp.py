"""Exact dynamic programming on the full (capacity-feasible) state space.

States: on-hand vectors with sum <= C, pipeline slots in {0..Qr}, weekday.
The only approximation is truncating Poisson demand at the 1-1e-7 quantile
of the peak-day demand (tail mass lumped into the last value).
Solved with modified policy iteration (greedy step + partial evaluation).
"""
import time

import numpy as np
from scipy.stats import poisson

from .config import Instance
from .env import DOW, step


class StateSpace:
    def __init__(self, inst: Instance):
        self.inst = inst
        self.radix = np.array([inst.C + 1] * (inst.m - 1) + [inst.Qr + 1] * (inst.Lr - 1) + [7],
                              dtype=np.int64)
        self.weights = np.concatenate([[1], np.cumprod(self.radix[:-1])]).astype(np.int64)
        box = int(np.prod(self.radix))
        grid = (np.arange(box)[:, None] // self.weights[None, :]) % self.radix[None, :]
        valid = grid[:, : inst.m - 1].sum(axis=1) <= inst.C
        self.states = grid[valid].astype(np.float64)
        self.lut = np.full(box, -1, dtype=np.int64)
        self.lut[np.nonzero(valid)[0]] = np.arange(valid.sum())
        self.n = int(valid.sum())

    def index(self, states):
        box_idx = np.rint(np.asarray(states)).astype(np.int64) @ self.weights
        idx = self.lut[box_idx]
        assert (idx >= 0).all(), "state outside the grid"
        return idx


def action_pairs(inst: Instance):
    a = np.arange(inst.n_actions)
    return a // (inst.Qe + 1), a % (inst.Qe + 1)          # (r, e)


def outcome_probs(inst: Instance, tol=1e-7):
    """Outcome k = (d, z). Returns d[K], z[K] and PD[dow, K]."""
    dmax = int(poisson.ppf(1 - tol, inst.lam * DOW.max()))
    ds = np.arange(dmax + 1)
    d = np.concatenate([ds, ds]).astype(float)
    z = np.concatenate([np.zeros(dmax + 1), np.ones(dmax + 1)]).astype(bool)
    PD = np.zeros((7, 2 * (dmax + 1)))
    for dw in range(7):
        pd = poisson.pmf(ds, inst.lam * DOW[dw])
        pd[-1] += 1 - pd.sum()
        PD[dw] = np.concatenate([pd * (1 - inst.rho), pd * inst.rho])
    return d, z, PD


def build_tables(inst: Instance, keep_cost=False, space=None):
    space = space or StateSpace(inst)
    S, A = space.n, inst.n_actions
    d, z, PD = outcome_probs(inst)
    K = len(d)
    P = PD[space.states[:, -1].astype(int)]                 # (S, K)
    NEXT = np.empty((A, K, S), dtype=np.int32)
    EC = np.zeros((A, S))
    COST = np.empty((A, K, S), dtype=np.int16) if keep_cost else None
    R, E = action_pairs(inst)
    for a in range(A):
        for k in range(K):
            ns, cost, _ = step(inst, space.states, R[a], E[a], d[k], z[k])
            NEXT[a, k] = space.index(ns)
            EC[a] += P[:, k] * cost
            if keep_cost:
                COST[a, k] = np.rint(cost).astype(np.int16)
    return dict(space=space, NEXT=NEXT, EC=EC, P=P, PD=PD, COST=COST, d=d, z=z)


def solve(inst: Instance, tables, tol=1e-3, eval_sweeps=100, max_iter=500, verbose=False):
    """Modified policy iteration for the discounted-cost MDP. Stops when the
    span of the Bellman residual is below `tol`; returns the greedy policy
    and the MacQueen mid-point estimate of V*."""
    NEXT, EC, P = tables["NEXT"], tables["EC"], tables["P"]
    A, K, S = NEXT.shape
    g = inst.gamma
    ar = np.arange(S)
    V = np.zeros(S)
    t0 = time.time()
    for it in range(max_iter):
        Qsa = np.empty((A, S))
        for a in range(A):
            Qsa[a] = EC[a] + g * np.einsum("sk,sk->s", P, V[NEXT[a]].T)
        pi = Qsa.argmin(axis=0)
        TV = Qsa[pi, ar]
        diff = TV - V
        span = diff.max() - diff.min()
        if verbose:
            print(f"  MPI it={it} span={span:.2e} ({time.time()-t0:.0f}s)", flush=True)
        if span < tol:
            break
        V = TV
        NP = NEXT[pi, :, ar]                                  # (S, K)
        cp = EC[pi, ar]
        for _ in range(eval_sweeps):
            V = cp + g * np.einsum("sk,sk->s", P, V[NP])
    V_star = TV + g / (1 - g) * 0.5 * (diff.max() + diff.min())
    return dict(policy=pi.astype(np.int64), V=V_star, iters=it + 1, span=float(span),
                seconds=time.time() - t0)


class TablePolicy:
    """Look-up-table policy over the exact state space (DP or tabular RL)."""

    def __init__(self, inst: Instance, space: StateSpace, actions):
        self.inst, self.space = inst, space
        self.actions = np.asarray(actions)
        self.R, self.E = action_pairs(inst)

    def __call__(self, states):
        a = self.actions[self.space.index(states)]
        return self.R[a], self.E[a]
