"""Vectorised dynamics and simulator (see config.py for the timeline).

Every method -- DP, tabular RL, deep RL, heuristics -- uses `step`, so all
of them optimise exactly the same system.
"""
import numpy as np

from .config import DOW_FACTORS, Instance, LB_SEED, TEST_SEED, VAL_SEED

DOW = np.array(DOW_FACTORS)


def split(inst: Instance, s):
    m, Lr = inst.m, inst.Lr
    return s[:, : m - 1], s[:, m - 1: m - 1 + Lr - 1], s[:, -1]


def demand_mean(inst: Instance, dow):
    return inst.lam * DOW[np.asarray(dow, dtype=np.int64) % 7]


def step(inst: Instance, state, r, e, d, z):
    """state[N,dim]; r,e: orders; d: demand; z: 1 if today's regular batch
    is damaged. Returns next_state, cost, info."""
    state = np.asarray(state, dtype=np.float64)
    N = state.shape[0]
    m = inst.m
    x, pipe, dow = split(inst, state)
    r = np.broadcast_to(np.asarray(r, np.float64), (N,))
    e = np.broadcast_to(np.asarray(e, np.float64), (N,))
    d = np.broadcast_to(np.asarray(d, np.float64), (N,))
    z = np.broadcast_to(np.asarray(z), (N,)).astype(bool)

    arr_r = pipe[:, 0]
    new_pipe = np.concatenate([pipe[:, 1:], r[:, None]], axis=1)

    y = np.concatenate([x, np.zeros((N, 1))], axis=1)      # y[:, i]: life i+1
    y[:, m - 1] += e
    life_idx = np.where(z, m - 1 - inst.delta, m - 1)
    y[np.arange(N), life_idx] += arr_r

    over = np.maximum(y.sum(axis=1) - inst.C, 0.0)          # cold-room capacity
    overflow = over.copy()
    for i in range(m - 1, -1, -1):
        take = np.minimum(y[:, i], over)
        y[:, i] -= take
        over -= take

    rem = d.copy()
    for i in range(m):                                      # FIFO issuing
        take = np.minimum(y[:, i], rem)
        y[:, i] -= take
        rem -= take
    lost = rem
    sold = d - lost
    expired = y[:, 0].copy()
    carry = y[:, 1:]
    holding = carry.sum(axis=1)
    waste = expired + overflow
    cost = (inst.cr * r + inst.ce * e + inst.h * holding
            + inst.p * lost + inst.w * waste)
    ns = np.concatenate([carry, new_pipe, ((dow + 1) % 7)[:, None]], axis=1)
    info = dict(sold=sold, lost=lost, expired=expired, overflow=overflow,
                waste=waste, arrived=arr_r + e, holding=holding, demand=d,
                reg=r.copy(), exp=e.copy(), damaged=(z & (arr_r > 0)) * arr_r)
    return ns, cost, info


def sample_paths(inst: Instance, horizon: int, n: int, seed: int, dow0=0):
    """Common random numbers: demand D[t, j] and damage indicator Z[t, j].
    Z uses U < rho on a separate uniform stream, so increasing rho only adds
    damaged shipments (monotone coupling across rho)."""
    dows = (dow0 + np.arange(horizon)) % 7
    lam_t = inst.lam * DOW[dows]
    D = np.random.default_rng(seed).poisson(lam_t[:, None], size=(horizon, n)).astype(float)
    U = np.random.default_rng(seed + 100_003).random((horizon, n))
    Z = U < inst.rho
    return D, Z


KPI = ["cost", "sold", "lost", "expired", "overflow", "waste", "arrived",
       "holding", "demand", "reg", "exp", "damaged"]


def simulate(inst: Instance, policy, n_traj=50, horizon=1100, warmup=100,
             seed=0, paths=None, per_traj=False):
    """policy(states) -> (r, e). Starts empty on a Monday."""
    D, Z = paths if paths is not None else sample_paths(inst, horizon, n_traj, seed)
    horizon, n_traj = D.shape
    s = np.zeros((n_traj, inst.dim))
    acc = {k: np.zeros(n_traj) for k in KPI}
    for t in range(horizon):
        r, e = policy(s)
        r = np.clip(np.rint(r), 0, inst.Qr)
        e = np.clip(np.rint(e), 0, inst.Qe)
        s, cost, info = step(inst, s, r, e, D[t], Z[t])
        if t >= warmup:
            acc["cost"] += cost
            for k in KPI[1:]:
                acc[k] += info[k]
    T = horizon - warmup
    c = acc["cost"] / T
    out = dict(
        cost=float(c.mean()),
        cost_std=float(c.std(ddof=1)) if n_traj > 1 else 0.0,
        waste_rate=float(acc["waste"].sum() / max(acc["arrived"].sum(), 1e-9)),
        fill_rate=float(acc["sold"].sum() / max(acc["demand"].sum(), 1e-9)),
        express_share=float(acc["exp"].sum() / max(acc["exp"].sum() + acc["reg"].sum(), 1e-9)),
        avg_onhand=float(acc["holding"].sum() / (T * n_traj)),
        overflow_rate=float(acc["overflow"].sum() / max(acc["arrived"].sum(), 1e-9)),
    )
    if per_traj:
        out["per_traj_cost"] = c
    return out


def evaluate_val(inst, policy):
    return simulate(inst, policy, n_traj=20, horizon=700, warmup=70, seed=VAL_SEED)


def evaluate_test(inst, policy):
    return simulate(inst, policy, n_traj=50, horizon=1100, warmup=100, seed=TEST_SEED)


def lb_paths(inst, n=20, horizon=700):
    return sample_paths(inst, horizon, n, LB_SEED)
