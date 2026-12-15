"""Tuning the per-product DIP-EW heuristic on the validation stream.

independent : each product tuned alone (no shared room / truck), i.e. what a
              planner managing each category separately would do.
coordinated : coordinate descent on the full coupled system, starting from
              the independent parameters (a strong but static baseline).
"""
import itertools

import numpy as np

from .model import evaluate_val
from .policy import MultiDIP

GRID = list(itertools.product(range(-2, 4), range(-2, 7)))      # (a_e, a_r)


def tune_independent(inst):
    a_e, a_r = [], []
    for pr in inst.products:
        single = inst.with_(products=(pr,), C=1e9, Kt=1e9)
        best = min(GRID, key=lambda g: evaluate_val(single, MultiDIP(single, [g[0]], [g[1]]))["cost"])
        a_e.append(best[0])
        a_r.append(best[1])
    return a_e, a_r


def tune_coordinated(inst, a_e, a_r, rounds=2):
    a_e, a_r = list(a_e), list(a_r)
    best = evaluate_val(inst, MultiDIP(inst, a_e, a_r))["cost"]
    for _ in range(rounds):
        changed = False
        for i in range(inst.P):
            for g in GRID:
                te, tr = list(a_e), list(a_r)
                te[i], tr[i] = g
                c = evaluate_val(inst, MultiDIP(inst, te, tr))["cost"]
                if c < best - 1e-12:
                    best, a_e, a_r, changed = c, te, tr, True
        if not changed:
            break
    return a_e, a_r, best
