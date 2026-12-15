"""Multi-product cold-chain model: dynamics (torch, differentiable) and simulator.

Timeline of one day (as in the single-product model, per product i):
  morning : express orders arrive fresh (life m_i). The regular truck ordered
            L_r - 1 days earlier arrives; with probability rho its cold chain
            failed and *every* product on it arrives with m_i - delta_i days of
            life (common_damage=True), or each product is damaged
            independently with probability rho (common_damage=False).
            Total stock above the shared cold-room capacity C is kept in a
            rented reefer trailer at c_over per unit (soft capacity).
  day     : Poisson demand per product (mean lam_i * weekday factor), FIFO,
            lost sales.
  evening : units with one day of life left expire; the rest age.
  decision: regular orders r_i (one truck, total <= Kt: larger requests are
            scaled down proportionally and floored) and express orders e_i.

State: (x^1, ..., x^P, o^1, ..., o^P, dow), x^i in R^{m_i-1} by remaining
life (oldest first), o^i in R^{L_r-1} regular pipeline (next arrival first).

The dynamics are written once, in torch (float64); simulation runs them under
no_grad, training differentiates through them, so evaluation and training
use exactly the same system.
"""
from dataclasses import dataclass, replace

import numpy as np
import torch

from ..config import DOW_FACTORS, TEST_SEED, VAL_SEED

DTYPE = torch.float64
DOW_T = torch.tensor(DOW_FACTORS, dtype=DTYPE)
DOW = np.asarray(DOW_FACTORS)


@dataclass(frozen=True)
class Product:
    name: str
    m: int          # shelf life on healthy arrival
    delta: int      # life lost when the cold chain fails
    lam: float      # mean daily demand (before weekday factor)
    Qr: int         # max regular order
    Qe: int         # max express order
    cr: float       # regular unit cost
    ce: float       # express unit cost
    h: float        # holding cost per unit kept overnight
    p: float        # lost-sale penalty
    w: float        # waste penalty per expired unit


@dataclass(frozen=True)
class MultiInstance:
    name: str
    products: tuple
    Lr: int = 2
    C: float = 14.0          # shared cold-room capacity (units on hand after arrival)
    c_over: float = 4.0      # per unit-day above C (rented reefer trailer)
    Kt: float = 13.0         # truck capacity for the regular orders of all products
    rho: float = 0.2
    common_damage: bool = True

    def with_(self, **kw):
        return replace(self, **kw)

    @property
    def P(self):
        return len(self.products)

    @property
    def x_slices(self):
        out, a = [], 0
        for pr in self.products:
            out.append(slice(a, a + pr.m - 1))
            a += pr.m - 1
        return out

    @property
    def pipe_slices(self):
        a = sum(pr.m - 1 for pr in self.products)
        L = self.Lr - 1
        return [slice(a + i * L, a + (i + 1) * L) for i in range(self.P)]

    @property
    def dim(self):
        return sum(pr.m - 1 for pr in self.products) + self.P * (self.Lr - 1) + 1

    def vec(self, attr):
        return torch.tensor([getattr(pr, attr) for pr in self.products], dtype=DTYPE)


def st_floor(x):
    return x + (torch.floor(x) - x).detach()


def demand_mean(inst, dow):
    """(N,) weekday -> (N, P) mean demand."""
    return DOW_T[dow.long() % 7][:, None] * inst.vec("lam")[None, :]


def truck_limit(inst, r):
    tot = r.sum(1, keepdim=True)
    scale = torch.where(tot > inst.Kt, inst.Kt / tot.clamp(min=1e-9), torch.ones_like(tot))
    return torch.where(tot > inst.Kt, st_floor(r * scale + 1e-9), r)


def product_flow(x_cols, e, arr, dmg, m, delta, d):
    """One product's arrival + FIFO + expiry. x_cols: list of (N,) by life
    1..m-1. Returns new columns (life 1..m) after arrival, then after demand."""
    N = e.shape[0]
    cols = list(x_cols) + [torch.zeros(N, dtype=DTYPE)]
    cols[m - 1] = cols[m - 1] + e + (1 - dmg) * arr
    cols[m - 1 - delta] = cols[m - 1 - delta] + dmg * arr
    onhand = cols[0]
    for c in cols[1:]:
        onhand = onhand + c
    rem = d
    for i in range(m):
        take = torch.minimum(cols[i], rem)
        cols[i] = cols[i] - take
        rem = rem - take
    return onhand, cols, rem                     # rem = lost sales


def step(inst: MultiInstance, s, r, e, d, z):
    """s (N, dim); r, e, d (N, P); z (N, P) bool damage of today's truck.
    Returns next state, cost (N,), info dict of (N, P) / (N,) tensors."""
    r = truck_limit(inst, r)
    dmg = z.to(DTYPE)
    new_x, new_pipe, onhands = [], [], []
    info = {k: [] for k in ("lost", "expired", "holding", "sold", "arrived", "damaged")}
    cost = torch.zeros(s.shape[0], dtype=DTYPE)
    for i, pr in enumerate(inst.products):
        x = s[:, inst.x_slices[i]]
        pipe = s[:, inst.pipe_slices[i]]
        arr = pipe[:, 0]
        new_pipe.append(torch.cat([pipe[:, 1:], r[:, i:i + 1]], 1))
        onhand, cols, lost = product_flow(list(x.unbind(1)), e[:, i], arr, dmg[:, i],
                                          pr.m, pr.delta, d[:, i])
        onhands.append(onhand)
        carry = torch.stack(cols[1:], 1)
        new_x.append(carry)
        holding = carry.sum(1)
        cost = cost + (pr.cr * r[:, i] + pr.ce * e[:, i] + pr.h * holding
                       + pr.p * lost + pr.w * cols[0])
        info["lost"].append(lost)
        info["expired"].append(cols[0])
        info["holding"].append(holding)
        info["sold"].append(d[:, i] - lost)
        info["arrived"].append(arr + e[:, i])
        info["damaged"].append(dmg[:, i] * arr)
    total = torch.stack(onhands, 1).sum(1)
    over = torch.clamp(total - inst.C, min=0.0)
    cost = cost + inst.c_over * over
    dow = s[:, -1]
    ns = torch.cat(new_x + new_pipe + [((dow + 1) % 7)[:, None]], 1)
    info = {k: torch.stack(v, 1) for k, v in info.items()}
    info.update(over=over, total_onhand=total, reg=r, exp=e)
    return ns, cost, info


def sample_paths(inst: MultiInstance, horizon, n, seed, dow0=None):
    """Common random numbers. dow0: (n,) starting weekdays (default Monday)."""
    dow0 = np.zeros(n, dtype=int) if dow0 is None else np.asarray(dow0, int)
    dows = (dow0[None, :] + np.arange(horizon)[:, None]) % 7              # (T, n)
    lam = DOW[dows][:, :, None] * np.array([p.lam for p in inst.products])[None, None, :]
    D = np.random.default_rng(seed).poisson(lam).astype(float)            # (T, n, P)
    U = np.random.default_rng(seed + 100_003).random((horizon, n, inst.P))
    if inst.common_damage:
        Z = np.repeat(U[:, :, :1] < inst.rho, inst.P, axis=2)
    else:
        Z = U < inst.rho
    return torch.as_tensor(D), torch.as_tensor(Z)


def simulate(inst: MultiInstance, policy, n_traj=50, horizon=1100, warmup=100, seed=0,
             per_traj=False):
    """policy: torch module/callable state -> (r, e), both (N, P)."""
    D, Z = sample_paths(inst, horizon, n_traj, seed)
    s = torch.zeros(n_traj, inst.dim, dtype=DTYPE)
    keys = ("lost", "expired", "sold", "arrived", "reg", "exp", "damaged")
    acc = {k: torch.zeros(n_traj, inst.P, dtype=DTYPE) for k in keys}
    acc["demand"] = torch.zeros(n_traj, inst.P, dtype=DTYPE)
    cost_acc = torch.zeros(n_traj, dtype=DTYPE)
    over_acc = torch.zeros(n_traj, dtype=DTYPE)
    over_days = torch.zeros(n_traj, dtype=DTYPE)
    truck_bind = torch.zeros(n_traj, dtype=DTYPE)
    with torch.no_grad():
        for t in range(horizon):
            r, e = policy(s)
            r = torch.clamp(torch.round(r), min=0)
            r = torch.minimum(r, inst.vec("Qr")[None, :])
            e = torch.minimum(torch.clamp(torch.round(e), min=0), inst.vec("Qe")[None, :])
            bind = r.sum(1) > inst.Kt
            s, cost, info = step(inst, s, r, e, D[t], Z[t])
            if t >= warmup:
                cost_acc += cost
                over_acc += info["over"]
                over_days += (info["over"] > 0).to(DTYPE)
                truck_bind += bind.to(DTYPE)
                for k in keys:
                    acc[k] += info[k]
                acc["demand"] += D[t]
    T = horizon - warmup
    c = (cost_acc / T).numpy()
    tot = {k: v.sum(0).numpy() for k, v in acc.items()}
    out = dict(
        cost=float(c.mean()), cost_std=float(c.std(ddof=1)),
        waste_rate=(tot["expired"] / np.maximum(tot["arrived"], 1e-9)).tolist(),
        fill_rate=(tot["sold"] / np.maximum(tot["demand"], 1e-9)).tolist(),
        express_share=(tot["exp"] / np.maximum(tot["exp"] + tot["reg"], 1e-9)).tolist(),
        over_units_per_day=float(over_acc.sum() / (T * n_traj)),
        over_day_frac=float(over_days.sum() / (T * n_traj)),
        truck_bind_frac=float(truck_bind.sum() / (T * n_traj)))
    if per_traj:
        out["per_traj_cost"] = c
    return out


def evaluate_val(inst, policy):
    return simulate(inst, policy, n_traj=20, horizon=700, warmup=70, seed=VAL_SEED)


def evaluate_test(inst, policy, per_traj=False):
    return simulate(inst, policy, n_traj=50, horizon=1100, warmup=100, seed=TEST_SEED,
                    per_traj=per_traj)


# --------------------------------------------------------------- instances ---
MILK = Product("milk", m=4, delta=1, lam=3.0, Qr=8, Qe=4, cr=3.0, ce=5.0, h=1.0, p=10.0, w=5.0)
MEAT = Product("meat", m=3, delta=1, lam=2.0, Qr=6, Qe=3, cr=6.0, ce=10.0, h=2.0, p=18.0, w=10.0)
YOGURT = Product("yogurt", m=6, delta=2, lam=2.5, Qr=8, Qe=4, cr=2.0, ce=3.5, h=0.5, p=6.0, w=3.0)

PRODUCTS = (MILK, MEAT, YOGURT)
MULTI = {
    # coupled: shared cold room and truck bind on peak days, common damage
    "M3": MultiInstance("M3", PRODUCTS),
    # same products, no coupling except the common truck damage
    "M3-loose": MultiInstance("M3-loose", PRODUCTS, C=1e6, Kt=1e6),
    # coupled, but each product's damage is independent (same marginal rho)
    "M3-indep": MultiInstance("M3-indep", PRODUCTS, common_damage=False),
}
