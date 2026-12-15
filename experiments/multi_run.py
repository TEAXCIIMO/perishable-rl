"""Multi-product experiments (perish/multi): 3 perishables sharing a cold room
(C=14, soft) and a refrigerated truck (Kt=13, one cold-chain failure damages
the whole load).

    python -m experiments.multi_run --stage heur        # results/multi_heur.jsonl
    python -m experiments.multi_run --stage pathwise    # results/multi_pathwise.jsonl
    python -m experiments.multi_run --stage summary     # results/multi_summary.md

Scenarios: M3 (coupled, common damage), M3-loose (no capacity coupling),
M3-indep (coupled, independent damage). Methods: DIP-EW tuned per product
in isolation ("independent"), DIP-EW tuned jointly by coordinate descent
("coordinated"), and the structured pathwise policy started from the
coordinated parameters. A joint-action DQN would need 45*28*45 = 56,700
outputs and is not run. All stages are resumable.
"""
import argparse
import json
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
MODELS = RES / "models"
SCENARIOS = ["M3", "M3-loose", "M3-indep"]
SEEDS = {"M3": [0, 1, 2, 3, 4], "M3-loose": [0, 1, 2], "M3-indep": [0, 1, 2]}


def _read(fname):
    f = RES / fname
    return [json.loads(l) for l in f.read_text().splitlines() if l.strip()] if f.exists() else []


def _append(fname, rec):
    with open(RES / fname, "a") as fh:
        fh.write(json.dumps(rec) + "\n")


def _init():
    import torch
    torch.set_num_threads(1)


def job_heur(name):
    import time
    from perish.multi.model import MULTI, evaluate_test
    from perish.multi.policy import MultiDIP
    from perish.multi.tune import tune_coordinated, tune_independent
    inst = MULTI[name]
    t0 = time.time()
    ie, ir = tune_independent(inst)
    ce, cr, _ = tune_coordinated(inst, ie, ir)
    out = dict(scenario=name, seconds=time.time() - t0,
               params={"independent": {"a_e": ie, "a_r": ir}, "coordinated": {"a_e": ce, "a_r": cr}})
    for k, p in out["params"].items():
        res = evaluate_test(inst, MultiDIP(inst, p["a_e"], p["a_r"]), per_traj=True)
        res["per_traj_cost"] = res["per_traj_cost"].tolist()
        out[k] = res
    return out


def job_pathwise(spec):
    import torch
    from scipy import stats
    from perish.multi.model import MULTI, evaluate_test
    from perish.multi.train import train
    inst = MULTI[spec["scenario"]]
    h = spec["heur"]
    p = h["params"]["coordinated"]
    out = train(inst, p["a_e"], p["a_r"], seed=spec["seed"], iters=spec["iters"])
    torch.save(out["state_dict"], MODELS / f"multi_{spec['scenario']}_s{spec['seed']}.pt")
    test = evaluate_test(inst, out["policy"], per_traj=True)
    c = test.pop("per_traj_cost")
    rec = dict(scenario=spec["scenario"], seed=spec["seed"], iters=spec["iters"],
               curve=out["curve"], init_val=out["init_val"], best_val=out["best_val"],
               seconds=out["seconds"], test=test)
    for k in ("independent", "coordinated"):
        cb = np.asarray(h[k]["per_traj_cost"])
        rec[f"diff_vs_{k}"] = float((c - cb).mean())
        rec[f"diff_pct_vs_{k}"] = float(100 * (c - cb).mean() / cb.mean())
        rec[f"p_vs_{k}"] = float(stats.ttest_rel(c, cb).pvalue)
    return rec


def stage_heur(workers):
    done = {r["scenario"] for r in _read("multi_heur.jsonl")}
    todo = [n for n in SCENARIOS if n not in done]
    print(f"[heur] {len(todo)} jobs", flush=True)
    if todo:
        with Pool(min(workers, len(todo)), initializer=_init) as pool:
            for rec in pool.imap_unordered(job_heur, todo):
                _append("multi_heur.jsonl", rec)
                print(f"[heur] {rec['scenario']}: independent={rec['independent']['cost']:.3f} "
                      f"coordinated={rec['coordinated']['cost']:.3f} {rec['params']} "
                      f"({rec['seconds']/60:.1f} min)", flush=True)


def stage_pathwise(iters, workers):
    heur = {r["scenario"]: r for r in _read("multi_heur.jsonl")}
    done = {(r["scenario"], r["seed"]) for r in _read("multi_pathwise.jsonl")}
    todo = [dict(scenario=n, seed=s, iters=iters, heur=heur[n])
            for n in SCENARIOS for s in SEEDS[n] if (n, s) not in done]
    print(f"[pathwise] {len(todo)} jobs", flush=True)
    if todo:
        with Pool(min(workers, len(todo)), initializer=_init) as pool:
            for rec in pool.imap_unordered(job_pathwise, todo):
                _append("multi_pathwise.jsonl", rec)
                print(f"[pathwise] {rec['scenario']} s{rec['seed']}: test={rec['test']['cost']:.3f} "
                      f"vs coordinated {rec['diff_pct_vs_coordinated']:+.2f}% (p={rec['p_vs_coordinated']:.2g}), "
                      f"vs independent {rec['diff_pct_vs_independent']:+.2f}% "
                      f"({rec['seconds']/60:.1f} min)", flush=True)


def stage_summary():
    from perish.multi.model import MULTI
    heur = {r["scenario"]: r for r in _read("multi_heur.jsonl")}
    pw = _read("multi_pathwise.jsonl")
    names = [p.name for p in MULTI["M3"].products]
    L = ["# Multi-product results (test stream, average daily cost)", "",
         "| Scenario | DIP-EW independent | DIP-EW coordinated | Pathwise (mean ± std) | vs coordinated | vs independent |",
         "|---|---|---|---|---|---|"]
    for n in SCENARIOS:
        if n not in heur:
            continue
        rs = [r for r in pw if r["scenario"] == n]
        c = np.array([r["test"]["cost"] for r in rs])
        dc = np.mean([r["diff_pct_vs_coordinated"] for r in rs]) if rs else np.nan
        di = np.mean([r["diff_pct_vs_independent"] for r in rs]) if rs else np.nan
        sig = sum(r["p_vs_coordinated"] < 0.05 and r["diff_vs_coordinated"] < 0 for r in rs)
        L.append(f"| {n} | {heur[n]['independent']['cost']:.3f} | {heur[n]['coordinated']['cost']:.3f} | "
                 f"{c.mean():.3f} ± {c.std(ddof=1) if len(c) > 1 else 0:.3f} | {dc:+.2f}% "
                 f"({sig}/{len(rs)} seeds sig. better) | {di:+.2f}% |")
    L += ["", "## KPIs on M3 (per product: " + ", ".join(names) + ")", "",
          "| Method | Waste % | Fill % | Express % | Overflow units/day | Truck full (% days) |",
          "|---|---|---|---|---|---|"]
    fmt = lambda v: "/".join(f"{100*x:.1f}" for x in v)
    if "M3" in heur:
        rows = [("DIP-EW independent", heur["M3"]["independent"]),
                ("DIP-EW coordinated", heur["M3"]["coordinated"])]
        rs = sorted([r for r in pw if r["scenario"] == "M3"], key=lambda r: r["test"]["cost"])
        if rs:
            rows.append((f"Pathwise (median seed)", rs[len(rs) // 2]["test"]))
        for k, t in rows:
            L.append(f"| {k} | {fmt(t['waste_rate'])} | {fmt(t['fill_rate'])} | {fmt(t['express_share'])} | "
                     f"{t['over_units_per_day']:.2f} | {100*t['truck_bind_frac']:.1f} |")
    (RES / "multi_summary.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="heur,pathwise,summary")
    ap.add_argument("--iters", type=int, default=1000)
    ap.add_argument("--workers", type=int, default=11)
    a = ap.parse_args()
    MODELS.mkdir(parents=True, exist_ok=True)
    for st in a.stage.split(","):
        {"heur": lambda: stage_heur(a.workers), "pathwise": lambda: stage_pathwise(a.iters, a.workers),
         "summary": stage_summary}[st]()
