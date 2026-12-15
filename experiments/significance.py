"""Paired significance of DQN agents vs. the tuned DIP-EW heuristic.

Re-evaluates the saved checkpoints of the `drl` stage on the test stream
(common random numbers) and keeps per-trajectory costs, which the jsonl
files do not store. Two questions are answered:

  per seed     : is this trained policy better than DIP-EW?  paired t-test
                 over the 50 test trajectories.
  across seeds : is the method better than DIP-EW?  one-sample t-test over
                 the 5 seed-level mean differences (training-seed variance).

    python -m experiments.significance       # -> results/significance.json
"""
import json
from pathlib import Path

import numpy as np
import torch
from scipy import stats

from perish.config import INSTANCES, TEST_SEED
from perish.dqn import load_agent
from perish.env import simulate
from perish.heuristics import make_heuristic

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
RHO = 0.2
SEEDS = [0, 1, 2, 3, 4]
MODES = ["joint", "branching", "residual"]


def heur_params(name, rho):
    for l in (RES / "heur.jsonl").read_text().splitlines():
        r = json.loads(l)
        if r["inst"] == name and abs(r["rho"] - rho) < 1e-9:
            return r["params"]
    raise KeyError((name, rho))


def reported_test(name, mode, seed):
    for l in (RES / "drl.jsonl").read_text().splitlines():
        r = json.loads(l)
        if (r["inst"], r["mode"], r["seed"]) == (name, mode, seed) and abs(r["rho"] - RHO) < 1e-9:
            return r["test"]["cost"]
    return None


def per_traj(inst, policy):
    return simulate(inst, policy, n_traj=50, horizon=1100, warmup=100,
                    seed=TEST_SEED, per_traj=True)["per_traj_cost"]


def main():
    torch.set_num_threads(4)
    out = {}
    for name in ["A", "B", "C"]:
        inst = INSTANCES[name].with_(rho=RHO)
        base = make_heuristic(inst, "DIP-EW", heur_params(name, RHO)["DIP-EW"])
        c_base = per_traj(inst, base)
        out[name] = {"DIP-EW": float(c_base.mean())}
        for mode in MODES:
            seeds = []
            for seed in SEEDS:
                f = RES / "models" / f"drl_{name}_rho{RHO}_{mode}_s{seed}_age1_dow1.pt"
                agent = load_agent(inst, torch.load(f), mode, base=base)
                c = per_traj(inst, agent)
                d = c - c_base
                t = stats.ttest_rel(c, c_base)
                seeds.append(dict(seed=seed, cost=float(c.mean()),
                                  reported=reported_test(name, mode, seed),
                                  diff=float(d.mean()), se=float(d.std(ddof=1) / np.sqrt(len(d))),
                                  t=float(t.statistic), p=float(t.pvalue)))
                print(f"{name} {mode:9s} s{seed}: {c.mean():.3f} (jsonl {seeds[-1]['reported']:.3f})"
                      f" diff={d.mean():+.3f}±{seeds[-1]['se']:.3f} p={t.pvalue:.3g}", flush=True)
            diffs = np.array([s["diff"] for s in seeds])
            t = stats.ttest_1samp(diffs, 0.0)
            out[name][mode] = dict(
                per_seed=seeds,
                mean_diff=float(diffs.mean()),
                mean_diff_pct=float(100 * diffs.mean() / c_base.mean()),
                across_seeds_se=float(diffs.std(ddof=1) / np.sqrt(len(diffs))),
                across_seeds_t=float(t.statistic), across_seeds_p=float(t.pvalue),
                n_seeds_better=int((diffs < 0).sum()),
                n_seeds_sig_better=int(sum(s["diff"] < 0 and s["p"] < 0.05 for s in seeds)),
                n_seeds_sig_worse=int(sum(s["diff"] > 0 and s["p"] < 0.05 for s in seeds)))
            r = out[name][mode]
            print(f"== {name} {mode}: mean diff {r['mean_diff']:+.3f} ({r['mean_diff_pct']:+.2f}%), "
                  f"across-seed p={r['across_seeds_p']:.3g}, sig better/worse seeds "
                  f"{r['n_seeds_sig_better']}/{r['n_seeds_sig_worse']}", flush=True)
    (RES / "significance.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
