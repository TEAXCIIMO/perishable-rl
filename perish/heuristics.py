"""Classical policies for (dual-sourcing) perishable inventory, all made
weekday-aware through forecast-based targets, and their tuning by
simulation on the validation demand stream.

Notation at a decision epoch whose next simulated day has weekday dow:
  mu(j)  = expected demand j days ahead (j = 0 is the next day)
  IP_e   = on-hand + regular batch arriving with the next day's delivery
  IP     = on-hand + all regular orders in transit
An express order placed now is available on day 0; a regular order is
available on day Lr - 1.
"""
import itertools

import numpy as np

from .config import Instance
from .env import demand_mean, evaluate_val, split, step


def _mu(inst, dow, days):
    """Expected total demand over the next `days` days (day 0 = next day)."""
    return sum(demand_mean(inst, dow + j) for j in range(days))


def projected_waste(inst, s, days):
    """Units that would expire within `days` days if no new orders were
    placed, nothing were damaged and demand equalled its weekday mean."""
    cur = np.asarray(s, np.float64)
    ew = np.zeros(cur.shape[0])
    for _ in range(days):
        _, _, dow = split(inst, cur)
        cur, _, info = step(inst, cur, 0.0, 0.0, demand_mean(inst, dow), False)
        ew += info["expired"]
    return ew


class SingleBaseStock:
    """Regular supplier only: order up to mu(0..Lr-1) + a."""
    n_params = 1

    def __init__(self, inst, a):
        self.inst, self.a = inst, a

    def __call__(self, s):
        x, pipe, dow = split(self.inst, s)
        ip = x.sum(1) + pipe.sum(1)
        r = np.clip(np.rint(_mu(self.inst, dow, self.inst.Lr) + self.a - ip), 0, self.inst.Qr)
        return r, np.zeros_like(r)


class TailoredBaseSurge:
    """Allon & Van Mieghem (2010): a constant regular order R every day and
    express orders up to mu(0) + a_e on IP_e."""

    def __init__(self, inst, R, a_e):
        self.inst, self.R, self.a_e = inst, R, a_e

    def __call__(self, s):
        x, pipe, dow = split(self.inst, s)
        ip_e = x.sum(1) + pipe[:, 0]
        e = np.clip(np.rint(demand_mean(self.inst, dow) + self.a_e - ip_e), 0, self.inst.Qe)
        return np.full_like(e, float(self.R)), e


class DualIndex:
    """Veeraraghavan & Scheller-Wolf (2008) dual-index policy: express
    raises IP_e to mu(0)+a_e, then regular raises IP (incl. the express
    order) to mu(0..Lr-1)+a_r. With `waste_aware`, both positions are
    reduced by the projected outdating over the corresponding horizon
    (cf. the BSP-EW rules of Haijema & Minner)."""

    def __init__(self, inst, a_e, a_r, waste_aware=False):
        self.inst, self.a_e, self.a_r, self.waste_aware = inst, a_e, a_r, waste_aware

    def __call__(self, s):
        inst = self.inst
        x, pipe, dow = split(inst, s)
        ip_e = x.sum(1) + pipe[:, 0]
        ip = x.sum(1) + pipe.sum(1)
        if self.waste_aware:
            ip_e = ip_e - projected_waste(inst, s, 1)
            ip = ip - projected_waste(inst, s, inst.Lr)
        e = np.clip(np.rint(demand_mean(inst, dow) + self.a_e - ip_e), 0, inst.Qe)
        r = np.clip(np.rint(_mu(inst, dow, inst.Lr) + self.a_r - (ip + e)), 0, inst.Qr)
        return r, e


def _grid_search(inst, make, grid):
    best = None
    for params in grid:
        cost = evaluate_val(inst, make(*params))["cost"]
        if best is None or cost < best[1]:
            best = (params, cost)
    return best[0]


def tune_all(inst: Instance):
    """Returns {name: (policy, params)}, parameters tuned on the validation
    stream (never on the test stream)."""
    out = {}
    (a,) = _grid_search(inst, lambda a: SingleBaseStock(inst, a), [(a,) for a in range(-4, 13)])
    out["BS (regular only)"] = (SingleBaseStock(inst, a), {"a": a})
    R, ae = _grid_search(inst, lambda R, ae: TailoredBaseSurge(inst, R, ae),
                         itertools.product(range(0, inst.Qr + 1), range(-4, 7)))
    out["TBS"] = (TailoredBaseSurge(inst, R, ae), {"R": R, "a_e": ae})
    grid = list(itertools.product(range(-4, 6), range(-4, 11)))
    ae, ar = _grid_search(inst, lambda ae, ar: DualIndex(inst, ae, ar), grid)
    out["DIP"] = (DualIndex(inst, ae, ar), {"a_e": ae, "a_r": ar})
    ae, ar = _grid_search(inst, lambda ae, ar: DualIndex(inst, ae, ar, True), grid)
    out["DIP-EW"] = (DualIndex(inst, ae, ar, True), {"a_e": ae, "a_r": ar})
    return out


def make_heuristic(inst, name, params):
    if name == "BS (regular only)":
        return SingleBaseStock(inst, params["a"])
    if name == "TBS":
        return TailoredBaseSurge(inst, params["R"], params["a_e"])
    if name == "DIP":
        return DualIndex(inst, params["a_e"], params["a_r"])
    if name == "DIP-EW":
        return DualIndex(inst, params["a_e"], params["a_r"], True)
    raise KeyError(name)
