"""Pathwise-gradient training of the coordinated structured policy
(same scheme as perish/pathwise.py, on the multi-product model)."""
import copy
import time

import numpy as np
import torch
import torch.nn as nn

from .model import DTYPE, MultiInstance, evaluate_val, sample_paths, step
from .policy import MultiDIP


def train(inst: MultiInstance, a_e, a_r, seed=0, iters=1500, batch=256, T=112, lr=1e-3,
          hidden=128, eval_every=100, warmup_days=56, verbose=False):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    pol = MultiDIP(inst, a_e, a_r, hidden=hidden)
    opt = torch.optim.Adam(pol.parameters(), lr=lr)

    def paths(dow0, days):
        return sample_paths(inst, days, batch, int(rng.integers(1 << 31)), dow0=dow0)

    s = torch.zeros(batch, inst.dim, dtype=DTYPE)
    s[:, -1] = torch.as_tensor(rng.integers(0, 7, batch), dtype=DTYPE)
    D, Z = paths(s[:, -1].numpy().astype(int), warmup_days)
    with torch.no_grad():
        for t in range(warmup_days):
            r, e = pol(s)
            s, _, _ = step(inst, s, r, e, D[t], Z[t])

    val0 = evaluate_val(inst, pol)["cost"]
    best = (val0, copy.deepcopy(pol.state_dict()))
    curve, losses = [(0, val0)], []
    t0 = time.time()
    for it in range(iters):
        D, Z = paths(s[:, -1].numpy().astype(int), T)
        total = 0.0
        for t in range(T):
            r, e = pol(s)
            s, c, _ = step(inst, s, r, e, D[t], Z[t])
            total = total + c.mean()
        loss = total / T
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(pol.parameters(), 10.0)
        opt.step()
        s = s.detach()
        losses.append(float(loss.detach()))
        if (it + 1) % eval_every == 0:
            val = evaluate_val(inst, pol)["cost"]
            curve.append((it + 1, val))
            if val < best[0]:
                best = (val, copy.deepcopy(pol.state_dict()))
            if verbose:
                print(f"  it={it+1} train={np.mean(losses[-eval_every:]):.3f} val={val:.3f} "
                      f"best={best[0]:.3f} ({time.time()-t0:.0f}s)", flush=True)
    pol.load_state_dict(best[1])
    return dict(policy=pol, state_dict=best[1], curve=curve, losses=losses,
                init_val=val0, best_val=best[0], seconds=time.time() - t0)
