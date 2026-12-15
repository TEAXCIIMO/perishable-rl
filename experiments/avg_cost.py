"""Average-cost check of the discounted DP optimum (instances A and B).

The DP in perish/dp.py minimises discounted cost (gamma = 0.99), while every
table reports the long-run average daily cost. This script measures how far
the discounted-optimal policy is from the average-cost optimum, exactly
(no simulation noise):

  g*        : optimal average cost, by modified relative value iteration
              with an aperiodicity transform (the weekday makes the chain
              periodic). Certified by the Odoni bounds
              min_s (Th - h)(s) <= g* <= max_s (Th - h)(s).
  g(pi)     : exact long-run average cost of a fixed policy, from its
              stationary distribution (power iteration from the empty
              Monday state, averaged over whole weeks).

Policies evaluated: discounted DP, average-cost DP, tuned DIP-EW.

    python -m experiments.avg_cost --inst A,B --rho 0.2
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np

from perish.config import INSTANCES
from perish.dp import build_tables, solve
from perish.heuristics import make_heuristic

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"


def heur_params(name, rho):
    for l in (RES / "heur.jsonl").read_text().splitlines():
        r = json.loads(l)
        if r["inst"] == name and abs(r["rho"] - rho) < 1e-9:
            return r["params"]
    raise KeyError((name, rho))


def reported_dp(name, rho):
    for l in (RES / "dp.jsonl").read_text().splitlines():
        r = json.loads(l)
        if r["inst"] == name and abs(r["rho"] - rho) < 1e-9 and not r["single"]:
            return r["test"]["cost"]
    return None


def policy_gain(tb, pi, burn_weeks=150, avg_weeks=150):
    """Exact average cost of stationary policy pi (action index per state)."""
    NEXT, EC, P, space = tb["NEXT"], tb["EC"], tb["P"], tb["space"]
    S = space.n
    ar = np.arange(S)
    NP = NEXT[pi, :, ar].ravel()                       # (S*K,)
    cp = EC[pi, ar]
    dist = np.zeros(S)
    dist[space.index(np.zeros((1, space.states.shape[1])))[0]] = 1.0
    weekly = []
    for t in range(7 * (burn_weeks + avg_weeks)):
        if t >= 7 * burn_weeks:
            weekly.append(dist @ cp)
        dist = np.bincount(NP, weights=(dist[:, None] * P).ravel(), minlength=S)
    w = np.array(weekly).reshape(avg_weeks, 7).mean(1)
    return float(w.mean()), float(w.max() - w.min()), dist


def solve_average(inst, tb, h0, tol=1e-5, tau=0.5, eval_sweeps=100, max_iter=500):
    """Modified relative value iteration; returns policy and bounds on g*."""
    NEXT, EC, P = tb["NEXT"], tb["EC"], tb["P"]
    A, K, S = NEXT.shape
    ar = np.arange(S)
    h = h0 - h0[0]
    t0 = time.time()
    for it in range(max_iter):
        Qsa = np.empty((A, S))
        for a in range(A):
            Qsa[a] = EC[a] + np.einsum("sk,sk->s", P, h[NEXT[a]].T)
        pi = Qsa.argmin(axis=0)
        diff = Qsa[pi, ar] - h
        lo, hi = float(diff.min()), float(diff.max())
        if hi - lo < tol:
            break
        NP = NEXT[pi, :, ar]
        cp = EC[pi, ar]
        for _ in range(eval_sweeps):
            h = h + tau * (cp + np.einsum("sk,sk->s", P, h[NP]) - h)
            h -= h[0]
    return dict(policy=pi, lo=lo, hi=hi, iters=it + 1, seconds=time.time() - t0)


def table_policy(inst, space, policy):
    """Action index of a vectorised heuristic at every state of the space."""
    r, e = policy(space.states)
    r = np.clip(np.rint(r), 0, inst.Qr).astype(np.int64)
    e = np.clip(np.rint(e), 0, inst.Qe).astype(np.int64)
    return r * (inst.Qe + 1) + e


def run(name, rho):
    inst = INSTANCES[name].with_(rho=rho)
    t0 = time.time()
    tb = build_tables(inst)
    t_build = time.time() - t0
    disc = solve(inst, tb)
    avg = solve_average(inst, tb, disc["V"])
    g_star_lo, g_star_hi = avg["lo"], avg["hi"]
    h = make_heuristic(inst, "DIP-EW", heur_params(name, rho)["DIP-EW"])
    pols = {"DP (discounted, gamma=0.99)": disc["policy"],
            "DP (average cost)": avg["policy"],
            "DIP-EW": table_policy(inst, tb["space"], h)}
    out = dict(inst=name, rho=rho, n_states=tb["space"].n, build_seconds=t_build,
               avg_iters=avg["iters"], avg_seconds=avg["seconds"],
               g_star_lower=g_star_lo, g_star_upper=g_star_hi,
               dp_discounted_simulated_test=reported_dp(name, rho), policies={})
    _, _, dist_avg = policy_gain(tb, avg["policy"])
    for k, pi in pols.items():
        g, wobble, _ = policy_gain(tb, pi)
        out["policies"][k] = dict(
            gain=g, week_to_week_range=wobble,
            gap_pct_vs_g_star=100 * (g - g_star_hi) / g_star_hi,
            frac_states_differs_from_avg_opt=float(dist_avg[pi != avg["policy"]].sum()))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inst", default="A,B")
    ap.add_argument("--rho", default="0.2")
    args = ap.parse_args()
    f = RES / "avg_cost.jsonl"
    for name in args.inst.split(","):
        for rho in [float(x) for x in args.rho.split(",")]:
            rec = run(name, rho)
            with open(f, "a") as fh:
                fh.write(json.dumps(rec) + "\n")
            print(f"{name} rho={rho}: g* in [{rec['g_star_lower']:.5f}, {rec['g_star_upper']:.5f}] "
                  f"({rec['avg_iters']} it, {rec['avg_seconds']:.0f}s)", flush=True)
            for k, v in rec["policies"].items():
                print(f"   {k:28s} g={v['gain']:.5f}  gap={v['gap_pct_vs_g_star']:+.3f}%  "
                      f"differs on {100*v['frac_states_differs_from_avg_opt']:.1f}% of stationary mass",
                      flush=True)


if __name__ == "__main__":
    main()
