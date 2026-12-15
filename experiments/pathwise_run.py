"""Structured pathwise-gradient policy (perish/pathwise.py) on A, B, C.

    python -m experiments.pathwise_run --stage train     # results/pathwise.jsonl
    python -m experiments.pathwise_run --stage exact     # results/pathwise_exact.jsonl

train : 5 seeds per instance (rho = 0.2), checkpoint chosen on the validation
        stream; test cost and a paired t-test against DIP-EW on the test stream.
exact : exact long-run average cost of every trained policy on A and B
        (stationary distribution over the full state space), compared with
        the average-cost optimum g* from results/avg_cost.jsonl.
Both stages are resumable.
"""
import argparse
import json
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
MODELS = RES / "models"
RHO = 0.2
SEEDS = [0, 1, 2, 3, 4]


def heur_params(name, rho=RHO):
    for l in (RES / "heur.jsonl").read_text().splitlines():
        r = json.loads(l)
        if r["inst"] == name and abs(r["rho"] - rho) < 1e-9:
            return r["params"]["DIP-EW"]
    raise KeyError(name)


def _done(fname, keys):
    f = RES / fname
    if not f.exists():
        return set()
    return {tuple(json.loads(l)[k] for k in keys) for l in f.read_text().splitlines() if l.strip()}


def job_train(spec):
    import torch
    from scipy import stats
    torch.set_num_threads(1)
    from perish.config import INSTANCES
    from perish.env import simulate
    from perish.config import TEST_SEED
    from perish.heuristics import make_heuristic
    from perish.pathwise import train_pathwise
    inst = INSTANCES[spec["inst"]].with_(rho=RHO)
    p = heur_params(spec["inst"])
    out = train_pathwise(inst, p["a_e"], p["a_r"], seed=spec["seed"], iters=spec["iters"])
    torch.save(out["state_dict"], MODELS / f"pathwise_{spec['inst']}_rho{RHO}_s{spec['seed']}.pt")
    kw = dict(n_traj=50, horizon=1100, warmup=100, seed=TEST_SEED, per_traj=True)
    test = simulate(inst, out["policy"].numpy_policy(), **kw)
    base = simulate(inst, make_heuristic(inst, "DIP-EW", p), **kw)
    c, cb = test.pop("per_traj_cost"), base.pop("per_traj_cost")
    t = stats.ttest_rel(c, cb)
    return dict(spec, rho=RHO, curve=out["curve"], init_val=out["init_val"],
                best_val=out["best_val"], seconds=out["seconds"], test=test,
                dipew_test=base["cost"], diff_vs_dipew=float((c - cb).mean()),
                diff_se=float((c - cb).std(ddof=1) / np.sqrt(len(c))), p_vs_dipew=float(t.pvalue))


def stage_train(insts, seeds, iters, workers):
    done = _done("pathwise.jsonl", ("inst", "seed"))
    todo = [dict(inst=n, seed=s, iters=iters) for n in insts for s in seeds if (n, s) not in done]
    print(f"[train] {len(todo)} jobs", flush=True)
    with Pool(min(workers, max(1, len(todo)))) as pool:
        for rec in pool.imap_unordered(job_train, todo):
            with open(RES / "pathwise.jsonl", "a") as fh:
                fh.write(json.dumps(rec) + "\n")
            print(f"[train] {rec['inst']} s{rec['seed']}: test={rec['test']['cost']:.3f} "
                  f"DIP-EW={rec['dipew_test']:.3f} diff={rec['diff_vs_dipew']:+.3f}"
                  f"±{rec['diff_se']:.3f} p={rec['p_vs_dipew']:.2g} ({rec['seconds']/60:.1f} min)",
                  flush=True)


def stage_exact(insts):
    import torch
    from perish.config import INSTANCES
    from perish.dp import build_tables
    from perish.pathwise import load_policy
    from experiments.avg_cost import policy_gain, table_policy
    g_star = {}
    for l in (RES / "avg_cost.jsonl").read_text().splitlines():
        r = json.loads(l)
        if abs(r["rho"] - RHO) < 1e-9:
            g_star[r["inst"]] = r["g_star_upper"]
            g_star[r["inst"] + "_dipew"] = r["policies"]["DIP-EW"]["gain"]
    trained = [json.loads(l) for l in (RES / "pathwise.jsonl").read_text().splitlines() if l.strip()]
    done = _done("pathwise_exact.jsonl", ("inst", "seed"))
    for name in insts:
        todo = [r for r in trained if r["inst"] == name and (name, r["seed"]) not in done]
        if not todo:
            continue
        inst = INSTANCES[name].with_(rho=RHO)
        tb = build_tables(inst)
        p = heur_params(name)
        for r in sorted(todo, key=lambda r: r["seed"]):
            sd = torch.load(MODELS / f"pathwise_{name}_rho{RHO}_s{r['seed']}.pt")
            pol = load_policy(inst, p["a_e"], p["a_r"], sd).numpy_policy()
            g, wobble, _ = policy_gain(tb, table_policy(inst, tb["space"], pol))
            rec = dict(inst=name, seed=r["seed"], gain=g, g_star=g_star[name],
                       gap_pct=100 * (g - g_star[name]) / g_star[name],
                       dipew_gain=g_star[name + "_dipew"],
                       dipew_gap_pct=100 * (g_star[name + "_dipew"] - g_star[name]) / g_star[name])
            with open(RES / "pathwise_exact.jsonl", "a") as fh:
                fh.write(json.dumps(rec) + "\n")
            print(f"[exact] {name} s{r['seed']}: g={g:.4f} gap={rec['gap_pct']:+.3f}% "
                  f"(DIP-EW {rec['dipew_gap_pct']:+.3f}%)", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="train,exact")
    ap.add_argument("--inst", default="A,B,C")
    ap.add_argument("--seeds", default="0,1,2,3,4")
    ap.add_argument("--iters", type=int, default=1500)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    MODELS.mkdir(parents=True, exist_ok=True)
    insts = a.inst.split(",")
    for st in a.stage.split(","):
        if st == "train":
            stage_train(insts, [int(s) for s in a.seeds.split(",")], a.iters, a.workers)
        elif st == "exact":
            stage_exact([n for n in insts if n in ("A", "B")])
