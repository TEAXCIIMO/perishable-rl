"""Structured policy trained by differentiable simulation (pathwise gradients).

Demand and cold-chain damage do not depend on the orders (an exogenous MDP),
so the average cost of a policy over pre-sampled paths is a differentiable
function of its parameters almost everywhere: FIFO issuing, expiry, lost
sales and capacity are all piecewise linear (cf. HDPO, Alvo et al. 2023).
Instead of ranking actions by learned Q-values -- which fails here because
optimal and second-best orders differ by ~1e-4 of the state value -- we
descend the simulated cost directly.

Policy: DIP-EW with state-dependent parameters,
    e = [mu_0          + a_e + da_e(s) - (IP_e - w_e(s) * EW_1  )]^+_{<=Qe}
    r = [mu_0..mu_{L-1} + a_r + da_r(s) - (IP   - w_r(s) * EW_L + e)]^+_{<=Qr}
where (da_e, da_r, w_e - 1, w_r - 1) come from a small network whose last
layer starts at zero, so training starts exactly at the tuned DIP-EW.
Orders are rounded in the forward pass (simulated states stay integer, as in
evaluation) with a straight-through gradient.

t_step mirrors env.step operation by operation (tests check equality).
"""
import copy
import time

import numpy as np
import torch
import torch.nn as nn

from .config import DOW_FACTORS, Instance
from .env import evaluate_val

DTYPE = torch.float64
DOW_T = torch.tensor(DOW_FACTORS, dtype=DTYPE)


def t_split(inst, s):
    m, Lr = inst.m, inst.Lr
    return s[:, : m - 1], s[:, m - 1: m - 1 + Lr - 1], s[:, -1]


def t_demand_mean(inst, dow):
    return inst.lam * DOW_T[dow.long() % 7]


def t_step(inst: Instance, s, r, e, d, z):
    """Differentiable twin of env.step. z: bool tensor (damaged batch)."""
    m = inst.m
    x, pipe, dow = t_split(inst, s)
    N = s.shape[0]
    arr_r = pipe[:, 0]
    new_pipe = torch.cat([pipe[:, 1:], r[:, None]], 1)

    cols = list(x.unbind(1)) + [torch.zeros(N, dtype=s.dtype)]      # cols[i]: life i+1
    cols[m - 1] = cols[m - 1] + e
    dmg = z.to(s.dtype)
    cols[m - 1] = cols[m - 1] + (1 - dmg) * arr_r
    cols[m - 1 - inst.delta] = cols[m - 1 - inst.delta] + dmg * arr_r

    total = cols[0]
    for c in cols[1:]:
        total = total + c
    over = torch.clamp(total - inst.C, min=0.0)
    overflow = over
    for i in range(m - 1, -1, -1):
        take = torch.minimum(cols[i], over)
        cols[i] = cols[i] - take
        over = over - take

    rem = d
    for i in range(m):                                              # FIFO
        take = torch.minimum(cols[i], rem)
        cols[i] = cols[i] - take
        rem = rem - take
    lost = rem
    expired = cols[0]
    carry = torch.stack(cols[1:], 1)
    holding = carry.sum(1)
    cost = (inst.cr * r + inst.ce * e + inst.h * holding
            + inst.p * lost + inst.w * (expired + overflow))
    ns = torch.cat([carry, new_pipe, ((dow + 1) % 7)[:, None]], 1)
    return ns, cost, expired


def t_projected_waste(inst, s, days):
    """Cumulative expiry after 1..days days with no orders, no damage and
    mean demand (as heuristics.projected_waste). Returns list of length days."""
    cur, acc, out = s, 0.0, []
    zero = torch.zeros(s.shape[0], dtype=s.dtype)
    nodmg = torch.zeros(s.shape[0], dtype=torch.bool)
    for _ in range(days):
        _, _, dow = t_split(inst, cur)
        cur, _, exp = t_step(inst, cur, zero, zero, t_demand_mean(inst, dow), nodmg)
        acc = acc + exp
        out.append(acc)
    return out


def st_round(x):
    return x + (torch.round(x) - x).detach()


class StructuredPolicy(nn.Module):
    def __init__(self, inst: Instance, a_e, a_r, hidden=64, span=3.0):
        super().__init__()
        self.inst, self.a_e, self.a_r, self.span = inst, float(a_e), float(a_r), span
        n_in = (inst.m - 1) + (inst.Lr - 1) + 1 + 8
        self.net = nn.Sequential(nn.Linear(n_in, hidden), nn.ReLU(),
                                 nn.Linear(hidden, hidden), nn.ReLU(),
                                 nn.Linear(hidden, 4)).to(DTYPE)
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def features(self, s):
        inst = self.inst
        x, pipe, dow = t_split(inst, s)
        ip = x.sum(1, keepdim=True) + pipe.sum(1, keepdim=True)
        return torch.cat([x / inst.C, pipe / inst.Qr, ip / (inst.C + inst.Qr * (inst.Lr - 1)),
                          nn.functional.one_hot(dow.long(), 7).to(s.dtype),
                          t_demand_mean(inst, dow)[:, None] / (2 * inst.lam)], 1)

    def forward(self, s):
        """Returns integer-valued (r, e) with straight-through gradients."""
        inst = self.inst
        x, pipe, dow = t_split(inst, s)
        # features see the state but gradients flow to the policy only via orders
        out = self.net(self.features(s.detach()))
        da_e, da_r = self.span * torch.tanh(out[:, 0]), self.span * torch.tanh(out[:, 1])
        w_e, w_r = 1 + torch.tanh(out[:, 2]), 1 + torch.tanh(out[:, 3])
        pw = t_projected_waste(inst, s, inst.Lr)
        onhand = x.sum(1)
        ip_e = onhand + pipe[:, 0] - w_e * pw[0]
        ip = onhand + pipe.sum(1) - w_r * pw[inst.Lr - 1]
        mu0 = t_demand_mean(inst, dow)
        muL = mu0
        for j in range(1, inst.Lr):
            muL = muL + t_demand_mean(inst, dow + j)
        # clamp before rounding (same forward result for integer bounds): an
        # order that rounds to 0 from a positive raw value keeps its gradient
        e = st_round(torch.clamp(mu0 + (self.a_e + da_e) - ip_e, 0, inst.Qe))
        r = st_round(torch.clamp(muL + (self.a_r + da_r) - (ip + e), 0, inst.Qr))
        return r, e

    def numpy_policy(self):
        def pol(states):
            with torch.no_grad():
                r, e = self(torch.as_tensor(np.asarray(states, np.float64)))
            return r.numpy(), e.numpy()
        return pol


def train_pathwise(inst: Instance, a_e, a_r, seed=0, iters=1500, batch=256, T=112,
                   lr=1e-3, eval_every=100, hidden=64, warmup_days=56, verbose=False):
    """Truncated-BPTT pathwise gradient descent on simulated average cost.
    A pool of `batch` trajectories is carried across iterations (continuing
    task); each iteration rolls it T days on fresh demand/damage samples.
    The checkpoint with the lowest validation cost is returned."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    pol = StructuredPolicy(inst, a_e, a_r, hidden)
    opt = torch.optim.Adam(pol.parameters(), lr=lr)

    def sample(dow0, days):
        lam = inst.lam * np.asarray(DOW_FACTORS)[(dow0[None, :] + np.arange(days)[:, None]) % 7]
        return (torch.as_tensor(rng.poisson(lam).astype(np.float64)),
                torch.as_tensor(rng.random((days, len(dow0))) < inst.rho))

    s = torch.zeros(batch, inst.dim, dtype=DTYPE)
    s[:, -1] = torch.as_tensor(rng.integers(0, 7, batch), dtype=DTYPE)
    D, Z = sample(s[:, -1].numpy().astype(int), warmup_days)
    with torch.no_grad():
        for t in range(warmup_days):
            r, e = pol(s)
            s, _, _ = t_step(inst, s, r, e, D[t], Z[t])

    val0 = evaluate_val(inst, pol.numpy_policy())["cost"]
    best = (val0, copy.deepcopy(pol.state_dict()))
    curve, losses = [(0, val0)], []
    t0 = time.time()
    for it in range(iters):
        D, Z = sample(s[:, -1].numpy().astype(int), T)
        total = 0.0
        for t in range(T):
            r, e = pol(s)
            s, c, _ = t_step(inst, s, r, e, D[t], Z[t])
            total = total + c.mean()
        loss = total / T
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(pol.parameters(), 10.0)
        opt.step()
        s = s.detach()
        losses.append(float(loss.detach()))
        if (it + 1) % eval_every == 0:
            val = evaluate_val(inst, pol.numpy_policy())["cost"]
            curve.append((it + 1, val))
            if val < best[0]:
                best = (val, copy.deepcopy(pol.state_dict()))
            if verbose:
                print(f"  it={it+1} train={np.mean(losses[-eval_every:]):.3f} val={val:.3f} "
                      f"best={best[0]:.3f} ({time.time()-t0:.0f}s)", flush=True)
    pol.load_state_dict(best[1])
    return dict(policy=pol, state_dict=best[1], curve=curve, losses=losses,
                init_val=val0, best_val=best[0], seconds=time.time() - t0)


def load_policy(inst, a_e, a_r, state_dict, hidden=64):
    pol = StructuredPolicy(inst, a_e, a_r, hidden)
    pol.load_state_dict(state_dict)
    return pol
