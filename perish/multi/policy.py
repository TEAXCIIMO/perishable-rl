"""Policies for the multi-product model.

MultiDIP: one waste-aware dual-index rule (DIP-EW) per product,
    e_i = [mu_i(0)         + a_e,i + da_e,i(s) - (IP_e,i - w_e,i(s) EW_i(1))]^+
    r_i = [mu_i(0..L_r-1)  + a_r,i + da_r,i(s) - (IP_i   - w_r,i(s) EW_i(L_r) + e_i)]^+
With hidden=0 it is the plain heuristic (each product decides alone). With a
network, (da, w - 1) for *all* products come from one MLP that sees the
joint state (all age profiles, pipelines, total stock vs. capacity), so the
products can coordinate around the shared cold room and truck. The last
layer starts at zero: the structured policy starts exactly at the heuristic.
"""
import torch
import torch.nn as nn

from .model import DTYPE, DOW_T, MultiInstance, product_flow


def st_round(x):
    return x + (torch.round(x) - x).detach()


def projected_waste(inst, s, i, days):
    """Cumulative expiry of product i over 1..days with no new orders, no
    damage and mean demand."""
    pr = inst.products[i]
    x = s[:, inst.x_slices[i]]
    pipe = s[:, inst.pipe_slices[i]]
    dow = s[:, -1]
    N = s.shape[0]
    zero = torch.zeros(N, dtype=DTYPE)
    cols = list(x.unbind(1))
    acc, out = 0.0, []
    for k in range(days):
        arr = pipe[:, k] if k < pipe.shape[1] else zero
        d = pr.lam * DOW_T[(dow.long() + k) % 7]
        _, new, _ = product_flow(cols, zero, arr, zero, pr.m, pr.delta, d)
        acc = acc + new[0]
        out.append(acc)
        cols = new[1:]
    return out


class MultiDIP(nn.Module):
    def __init__(self, inst: MultiInstance, a_e, a_r, hidden=0, span=3.0):
        super().__init__()
        self.inst, self.span = inst, span
        self.register_buffer("a_e", torch.as_tensor(a_e, dtype=DTYPE))
        self.register_buffer("a_r", torch.as_tensor(a_r, dtype=DTYPE))
        self.net = None
        if hidden:
            n_in = inst.dim - 1 + inst.P + 1 + 8
            self.net = nn.Sequential(nn.Linear(n_in, hidden), nn.ReLU(),
                                     nn.Linear(hidden, hidden), nn.ReLU(),
                                     nn.Linear(hidden, 4 * inst.P)).to(DTYPE)
            nn.init.zeros_(self.net[-1].weight)
            nn.init.zeros_(self.net[-1].bias)

    def features(self, s):
        inst = self.inst
        f, ips = [], []
        for i, pr in enumerate(inst.products):
            x = s[:, inst.x_slices[i]]
            pipe = s[:, inst.pipe_slices[i]]
            f += [x / (pr.Qr + pr.Qe), pipe / pr.Qr]
            ips.append((x.sum(1) + pipe.sum(1)) / (pr.Qr + pr.Qe))
        onhand = sum(s[:, sl].sum(1) for sl in inst.x_slices)
        dow = s[:, -1]
        f += [torch.stack(ips, 1), (onhand / inst.C)[:, None],
              nn.functional.one_hot(dow.long(), 7).to(DTYPE), DOW_T[dow.long()][:, None] / 2]
        return torch.cat(f, 1)

    def forward(self, s):
        inst, P = self.inst, self.inst.P
        if self.net is not None:
            out = self.net(self.features(s.detach()))
            da_e = self.span * torch.tanh(out[:, :P])
            da_r = self.span * torch.tanh(out[:, P:2 * P])
            w_e = 1 + torch.tanh(out[:, 2 * P:3 * P])
            w_r = 1 + torch.tanh(out[:, 3 * P:])
        else:
            da_e = da_r = torch.zeros(s.shape[0], P, dtype=DTYPE)
            w_e = w_r = torch.ones(s.shape[0], P, dtype=DTYPE)
        dow = s[:, -1]
        rs, es = [], []
        for i, pr in enumerate(inst.products):
            x = s[:, inst.x_slices[i]]
            pipe = s[:, inst.pipe_slices[i]]
            pw = projected_waste(inst, s, i, inst.Lr)
            onhand = x.sum(1)
            ip_e = onhand + pipe[:, 0] - w_e[:, i] * pw[0]
            ip = onhand + pipe.sum(1) - w_r[:, i] * pw[-1]
            mu0 = pr.lam * DOW_T[dow.long() % 7]
            muL = mu0
            for j in range(1, inst.Lr):
                muL = muL + pr.lam * DOW_T[(dow.long() + j) % 7]
            e = st_round(torch.clamp(mu0 + (self.a_e[i] + da_e[:, i]) - ip_e, 0, pr.Qe))
            r = st_round(torch.clamp(muL + (self.a_r[i] + da_r[:, i]) - (ip + e), 0, pr.Qr))
            rs.append(r)
            es.append(e)
        return torch.stack(rs, 1), torch.stack(es, 1)
