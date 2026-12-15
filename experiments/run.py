"""Runs every experiment in the report.

    python -m experiments.run --stage all        # everything (~4 h on 8 cores)
    python -m experiments.run --stage dp         # or one stage at a time

Stages (each appends JSON lines to results/<stage>.jsonl and skips jobs
that are already there, so the script can be resumed):
  dp        exact optimum for A and B at every rho (+ single-sourcing DP for B)
  heur      tune BS / TBS / DIP / DIP-EW for A, B, C at every rho
  tab       tabular Q-learning and SARSA on A and B (rho = 0.2)
  drl       joint / branching / residual DQN on A, B, C (rho = 0.2, 5 seeds)
  sweep     joint / residual DQN on B for rho in {0, 0.1, 0.3} (3 seeds)
  ablation  joint DQN on B without stock-age or without weekday features
  resinit   residual DQN initialised at the base policy (negative result)
"""
import argparse
import json
import os
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
CACHE = RES / "cache"
MODELS = RES / "models"
MAIN_RHO = 0.2
SEEDS = [0, 1, 2, 3, 4]
SWEEP_SEEDS = [0, 1, 2]
DRL_STEPS = {"A": 300_000, "B": 300_000, "C": 500_000}
TAB_STEPS = 10_000_000


def _init_worker():
    import torch
    torch.set_num_threads(1)


def _key(d):
    return json.dumps({k: d[k] for k in sorted(d) if k in
                       ("stage", "inst", "rho", "single", "algo", "mode", "seed", "use_age", "use_dow",
                        "residual_init")})


def _done(stage):
    f = RES / f"{stage}.jsonl"
    if not f.exists():
        return set()
    return {_key(json.loads(l)) for l in f.read_text().splitlines() if l.strip()}


def _append(stage, rec):
    with open(RES / f"{stage}.jsonl", "a") as fh:
        fh.write(json.dumps(rec) + "\n")


def _heur_params(name, rho):
    for l in (RES / "heur.jsonl").read_text().splitlines():
        r = json.loads(l)
        if r["inst"] == name and abs(r["rho"] - rho) < 1e-9:
            return r["params"]
    raise KeyError((name, rho))


# ----------------------------------------------------------------- jobs ---
def job_dp(spec):
    from perish.config import INSTANCES
    from perish.dp import TablePolicy, build_tables, solve
    from perish.env import evaluate_test, evaluate_val
    inst = INSTANCES[spec["inst"]].with_(rho=spec["rho"])
    if spec["single"]:
        inst = inst.with_(Qe=0)
    tb = build_tables(inst)
    sol = solve(inst, tb)
    pol = TablePolicy(inst, tb["space"], sol["policy"])
    tag = f"dp_{spec['inst']}_rho{spec['rho']}" + ("_single" if spec["single"] else "")
    np.save(CACHE / f"{tag}.npy", sol["policy"])
    return dict(spec, n_states=tb["space"].n, iters=sol["iters"], seconds=sol["seconds"],
                val=evaluate_val(inst, pol)["cost"], test=evaluate_test(inst, pol))


def job_heur(spec):
    from perish.config import INSTANCES
    from perish.env import evaluate_test
    from perish.heuristics import tune_all
    inst = INSTANCES[spec["inst"]].with_(rho=spec["rho"])
    t0 = time.time()
    H = tune_all(inst)
    return dict(spec, seconds=time.time() - t0,
                params={k: v[1] for k, v in H.items()},
                test={k: evaluate_test(inst, v[0]) for k, v in H.items()})


def job_tab(spec):
    from perish.config import INSTANCES
    from perish.dp import StateSpace, TablePolicy, outcome_probs
    from perish.env import evaluate_test
    from perish.tabular import train_tabular
    inst = INSTANCES[spec["inst"]].with_(rho=spec["rho"])
    space = StateSpace(inst)
    tb = dict(space=space, NEXT=np.load(CACHE / f"next_{spec['inst']}.npy"),
              COST=np.load(CACHE / f"cost_{spec['inst']}.npy"), PD=outcome_probs(inst)[2])
    # Constant initial value = discounted cost of the tuned DIP-EW heuristic.
    # (Q = 0 would be wildly optimistic because all rewards are negative, and the
    # greedy policy would then pick never-tried actions in rarely visited states.)
    from perish.env import evaluate_val
    from perish.heuristics import make_heuristic
    from perish.tabular import REWARD_SCALE
    h = make_heuristic(inst, "DIP-EW", _heur_params(spec["inst"], spec["rho"])["DIP-EW"])
    q_init = -evaluate_val(inst, h)["cost"] / REWARD_SCALE / (1 - inst.gamma)
    out = train_tabular(inst, tb, algo=spec["algo"], steps=TAB_STEPS, seed=spec["seed"],
                        eval_every=TAB_STEPS // 10, q_init=q_init)
    pol = TablePolicy(inst, space, out["policy"])
    return dict(spec, curve=out["curve"], seconds=out["seconds"],
                frac_pairs_visited=out["frac_pairs_visited"],
                frac_states_visited=out["frac_states_visited"], test=evaluate_test(inst, pol))


def job_drl(spec):
    import torch
    from perish.config import INSTANCES
    from perish.dqn import train
    from perish.env import evaluate_test
    from perish.heuristics import make_heuristic
    inst = INSTANCES[spec["inst"]].with_(rho=spec["rho"])
    base = make_heuristic(inst, "DIP-EW", _heur_params(spec["inst"], spec["rho"])["DIP-EW"])
    init = spec.get("residual_init", "random")
    out = train(inst, spec["mode"], base=base, seed=spec["seed"], steps=DRL_STEPS[spec["inst"]],
                use_age=spec["use_age"], use_dow=spec["use_dow"], residual_init=init)
    tag = "{stage}_{inst}_rho{rho}_{mode}_s{seed}_age{use_age:d}_dow{use_dow:d}".format(**spec) + f"_{init}"
    torch.save(out["state_dict"], MODELS / f"{tag}.pt")
    return dict(spec, curve=out["curve"], best_val=out["best_val"], seconds=out["seconds"],
                test=evaluate_test(inst, out["agent"]))


# --------------------------------------------------------------- stages ---
def specs_for(stage):
    from perish.config import DP_INSTANCES, RHO_GRID
    S = []
    if stage == "dp":
        for n in DP_INSTANCES:
            for rho in RHO_GRID:
                S.append(dict(stage="dp", inst=n, rho=rho, single=False))
        for rho in RHO_GRID:
            S.append(dict(stage="dp", inst="B", rho=rho, single=True))
    elif stage == "heur":
        for n in ["A", "B", "C"]:
            for rho in RHO_GRID:
                S.append(dict(stage="heur", inst=n, rho=rho))
    elif stage == "tab":
        for n in DP_INSTANCES:
            for algo in ["qlearning", "sarsa"]:
                for seed in SEEDS:
                    S.append(dict(stage="tab", inst=n, rho=MAIN_RHO, algo=algo, seed=seed))
    elif stage == "drl":
        for n in ["C", "B", "A"]:
            for mode in ["joint", "branching", "residual"]:
                for seed in SEEDS:
                    S.append(dict(stage="drl", inst=n, rho=MAIN_RHO, mode=mode, seed=seed,
                                  use_age=True, use_dow=True))
    elif stage == "resinit":
        for n in ["A", "B"]:
            for seed in SEEDS:
                S.append(dict(stage="resinit", inst=n, rho=MAIN_RHO, mode="residual", seed=seed,
                              use_age=True, use_dow=True, residual_init="base"))
    elif stage == "sweep":
        for n in ["B"]:          # RL sweep only where DP gives exact gaps
            for rho in [r for r in RHO_GRID if r != MAIN_RHO]:
                for mode in ["joint", "residual"]:
                    for seed in SWEEP_SEEDS:
                        S.append(dict(stage="sweep", inst=n, rho=rho, mode=mode, seed=seed,
                                      use_age=True, use_dow=True))
    elif stage == "ablation":
        for use_age, use_dow in [(False, True), (True, False)]:
            for seed in SEEDS:
                S.append(dict(stage="ablation", inst="B", rho=MAIN_RHO, mode="joint", seed=seed,
                              use_age=use_age, use_dow=use_dow))
    return S


JOB = {"dp": job_dp, "heur": job_heur, "tab": job_tab, "drl": job_drl,
       "sweep": job_drl, "ablation": job_drl, "resinit": job_drl}
# Worker counts sized for a 16 GB machine (instance-B tables take ~0.6-1 GB each).
POOL = {"dp": 2, "heur": 8, "tab": 3, "drl": 7, "sweep": 7, "ablation": 7, "resinit": 7}


def prepare_tab_cache():
    from perish.config import DP_INSTANCES, INSTANCES
    from perish.dp import build_tables
    for n in DP_INSTANCES:
        if not (CACHE / f"cost_{n}.npy").exists():
            tb = build_tables(INSTANCES[n].with_(rho=MAIN_RHO), keep_cost=True)
            np.save(CACHE / f"next_{n}.npy", tb["NEXT"])
            np.save(CACHE / f"cost_{n}.npy", tb["COST"])


def run_stage(stage):
    done = _done(stage)
    todo = [s for s in specs_for(stage) if _key(s) not in done]
    print(f"[{stage}] {len(todo)} jobs to run ({len(done)} already done)", flush=True)
    if not todo:
        return
    if stage == "tab":
        prepare_tab_cache()
    t0 = time.time()
    with Pool(POOL[stage], initializer=_init_worker) as pool:
        for i, rec in enumerate(pool.imap_unordered(JOB[stage], todo)):
            _append(stage, rec)
            cost = rec["test"]["cost"] if "cost" in rec["test"] else ""
            print(f"[{stage}] {i+1}/{len(todo)} {_key(rec)} test_cost={cost} "
                  f"({time.time()-t0:.0f}s)", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="all")
    args = ap.parse_args()
    for d in (RES, CACHE, MODELS):
        d.mkdir(parents=True, exist_ok=True)
    order = ["dp", "heur", "drl", "sweep", "ablation", "resinit", "tab"]
    for st in (order if args.stage == "all" else args.stage.split(",")):
        run_stage(st)
