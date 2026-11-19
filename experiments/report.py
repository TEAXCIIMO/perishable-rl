"""Builds every table and figure of the report from results/*.jsonl.

    python -m experiments.report
Writes figures/*.pdf|png, results/tables.tex and results/summary.md.
"""
import json
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RES, FIG = ROOT / "results", ROOT / "figures"
MAIN_RHO = 0.2
HEUR = ["BS (regular only)", "TBS", "DIP", "DIP-EW"]
MODES = {"joint": "DQN (joint)", "branching": "Branching DQN", "residual": "Residual DQN"}
TABS = {"qlearning": "Q-learning", "sarsa": "SARSA"}
COL = {"DP": "#222222", "DIP-EW": "#7f7f7f", "joint": "#1f77b4", "branching": "#ff7f0e",
       "residual": "#2ca02c", "qlearning": "#9467bd", "sarsa": "#8c564b", "single": "#d62728"}

plt.rcParams.update({"font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
                     "legend.fontsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7,
                     "figure.dpi": 150, "savefig.bbox": "tight", "font.family": "serif"})


def load(stage):
    f = RES / f"{stage}.jsonl"
    return [json.loads(l) for l in f.read_text().splitlines() if l.strip()] if f.exists() else []


def close(a, b):
    return abs(a - b) < 1e-9


def dp_rec(dp, inst, rho, single=False):
    for r in dp:
        if r["inst"] == inst and close(r["rho"], rho) and r["single"] == single:
            return r


def heur_rec(heur, inst, rho):
    for r in heur:
        if r["inst"] == inst and close(r["rho"], rho):
            return r


def rl_runs(recs, inst, rho, key, val, **flags):
    out = [r for r in recs if r["inst"] == inst and close(r["rho"], rho) and r.get(key) == val]
    for k, v in flags.items():
        out = [r for r in out if r.get(k) == v]
    return out


def ms(xs):
    xs = np.asarray(xs, float)
    return xs.mean(), (xs.std(ddof=1) if len(xs) > 1 else 0.0)


def save(fig, name):
    FIG.mkdir(exist_ok=True)
    fig.savefig(FIG / f"{name}.pdf")
    fig.savefig(FIG / f"{name}.png", dpi=200)
    plt.close(fig)


# ------------------------------------------------------------- tables ---
def main_table(dp, heur, tab, drl):
    """Rows: methods. For A, B: cost and gap to DP. For C: cost and gap to DIP-EW."""
    rows = []
    insts = ["A", "B", "C"]
    ref = {}
    for n in insts:
        d = dp_rec(dp, n, MAIN_RHO)
        ref[n] = d["test"]["cost"] if d else heur_rec(heur, n, MAIN_RHO)["test"]["DIP-EW"]["cost"]

    def cell(n, vals, deterministic=False):
        if not vals:
            return "--", "--"
        m, s = ms(vals)
        gap = 100 * (m / ref[n] - 1)
        c = f"{m:.2f}" if deterministic else f"{m:.2f} $\\pm$ {s:.2f}"
        return c, f"{gap:+.2f}"

    lines = []
    d_row = ["Exact DP (optimal)"]
    for n in insts:
        d = dp_rec(dp, n, MAIN_RHO)
        d_row += [f"{d['test']['cost']:.2f}", "0.00"] if d else ["n/a", "--"]
    lines.append(d_row)
    for h in HEUR:
        row = [h]
        for n in insts:
            row += cell(n, [heur_rec(heur, n, MAIN_RHO)["test"][h]["cost"]], True)
        lines.append(row)
    for a, lab in TABS.items():
        row = [lab]
        for n in insts:
            row += cell(n, [r["test"]["cost"] for r in rl_runs(tab, n, MAIN_RHO, "algo", a)])
        lines.append(row)
    for mde, lab in MODES.items():
        row = [lab]
        for n in insts:
            row += cell(n, [r["test"]["cost"] for r in rl_runs(drl, n, MAIN_RHO, "mode", mde)])
        lines.append(row)
    return lines, ref


def kpi_table(dp, heur, drl, n):
    rows = []
    d = dp_rec(dp, n, MAIN_RHO)
    if d:
        rows.append(("Exact DP", d["test"]))
    h = heur_rec(heur, n, MAIN_RHO)
    for k in ["BS (regular only)", "DIP-EW"]:
        rows.append((k, h["test"][k]))
    for mde, lab in MODES.items():
        runs = rl_runs(drl, n, MAIN_RHO, "mode", mde)
        if runs:
            rows.append((lab, {k: float(np.mean([r["test"][k] for r in runs])) for k in runs[0]["test"]}))
    return rows


def write_tables(dp, heur, tab, drl, abl):
    lines, ref = main_table(dp, heur, tab, drl)
    tex = []
    tex.append("% Table: main results (rho = 0.2)")
    tex.append("\\begin{tabular}{l" + "rr" * 3 + "}\n\\toprule")
    tex.append(" & \\multicolumn{2}{c}{A ($m{=}3,L_r{=}2$)} & \\multicolumn{2}{c}{B ($m{=}4,L_r{=}2$)}"
               " & \\multicolumn{2}{c}{C ($m{=}5,L_r{=}3$)} \\\\")
    tex.append("Method & Cost & Gap\\% & Cost & Gap\\% & Cost & Gap\\% \\\\\n\\midrule")
    for i, row in enumerate(lines):
        tex.append(" & ".join(row) + " \\\\")
        if i in (0, 4, 6):
            tex.append("\\midrule")
    tex.append("\\bottomrule\n\\end{tabular}\n")

    kp = kpi_table(dp, heur, drl, "C")
    tex.append("% Table: KPIs on instance C")
    tex.append("\\begin{tabular}{lrrrr}\n\\toprule\nMethod & Cost & Waste\\% & Fill\\% & Express\\% \\\\\n\\midrule")
    for lab, t in kp:
        tex.append(f"{lab} & {t['cost']:.2f} & {100*t['waste_rate']:.1f} & {100*t['fill_rate']:.1f} & "
                   f"{100*t['express_share']:.1f} \\\\")
    tex.append("\\bottomrule\n\\end{tabular}\n")

    if abl:
        d = dp_rec(dp, "B", MAIN_RHO)["test"]["cost"]
        tex.append("% Table: feature ablation (B, joint DQN)")
        tex.append("\\begin{tabular}{lrr}\n\\toprule\nState features & Cost & Gap to DP\\% \\\\\n\\midrule")
        full = [r["test"]["cost"] for r in rl_runs(load("drl"), "B", MAIN_RHO, "mode", "joint")]
        for lab, vals in [("Full (age + weekday)", full),
                          ("No stock-age (total only)", [r["test"]["cost"] for r in abl if not r["use_age"]]),
                          ("No weekday", [r["test"]["cost"] for r in abl if not r["use_dow"]])]:
            m, s = ms(vals)
            tex.append(f"{lab} & {m:.2f} $\\pm$ {s:.2f} & {100*(m/d-1):+.2f} \\\\")
        res_init = [r["test"]["cost"] for r in load("resinit") if r["inst"] == "B"]
        if res_init:
            m, s = ms(res_init)
            tex.append(f"\\midrule\nResidual DQN, base-initialised & {m:.2f} $\\pm$ {s:.2f} & {100*(m/d-1):+.2f} \\\\")
        tex.append("\\bottomrule\n\\end{tabular}\n")
    ag = RES / "action_gap_B.json"
    if ag.exists():
        g = json.loads(ag.read_text())
        tex.append(f"% Table: exact per-decision regret on B (median best/second-best gap "
                   f"{g['_second_best_gap_median']:.3f})")
        tex.append("\\begin{tabular}{lrrr}\n\\toprule\nPolicy & Subopt.\\% & Mean regret & P90 regret \\\\\n\\midrule")
        for k in ["BS (regular only)", "DIP-EW", "DQN (joint)", "Branching DQN", "Residual DQN"]:
            if k in g:
                v = g[k]
                tex.append(f"{k} & {100*v['frac_suboptimal']:.0f} & {v['mean_regret']:.2f} & {v['p90_regret']:.2f} \\\\")
        tex.append("\\bottomrule\n\\end{tabular}\n")
    (RES / "tables.tex").write_text("\n".join(tex), encoding="utf-8")

    md = ["# Summary (rho = 0.2, test stream)", "",
          "| Method | A cost | A gap% | B cost | B gap% | C cost | C gap% |", "|---|---|---|---|---|---|---|"]
    for row in lines:
        md.append("| " + " | ".join(c.replace("$\\pm$", "±") for c in row) + " |")
    md += ["", "Gap: A, B relative to exact DP; C relative to tuned DIP-EW (DP intractable).", "",
           "## KPIs on C", "", "| Method | Cost | Waste% | Fill% | Express% |", "|---|---|---|---|---|"]
    for lab, t in kp:
        md.append(f"| {lab} | {t['cost']:.2f} | {100*t['waste_rate']:.1f} | {100*t['fill_rate']:.1f} | "
                  f"{100*t['express_share']:.1f} |")
    (RES / "summary.md").write_text("\n".join(md), encoding="utf-8")


# ------------------------------------------------------------ figures ---
def fig_learning(dp, heur, tab, drl):
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.1))
    for ax, n in zip(axes[:2], ["A", "B"]):
        dpc = dp_rec(dp, n, MAIN_RHO)["val"]
        for mde in MODES:
            runs = rl_runs(drl, n, MAIN_RHO, "mode", mde)
            if not runs:
                continue
            x = np.array([c[0] for c in runs[0]["curve"]])
            Y = np.array([[c[1] for c in r["curve"]] for r in runs])
            m, s = Y.mean(0), Y.std(0)
            ax.plot(x / 1e3, m, color=COL[mde], label=MODES[mde], lw=1)
            ax.fill_between(x / 1e3, m - s, m + s, color=COL[mde], alpha=0.2, lw=0)
        ax.axhline(dpc, color=COL["DP"], ls="--", lw=0.8, label="Exact DP")
        ax.set_ylim(dpc * 0.98, dpc * 1.25)
        ax.set_title(f"Instance {n}: deep RL")
        ax.set_xlabel("environment steps (thousands)")
    axes[0].set_ylabel("avg. daily cost (validation)")
    axes[0].legend(frameon=False, loc="upper right")
    ax = axes[2]
    for n, ls in [("A", "-"), ("B", ":")]:
        dpc = dp_rec(dp, n, MAIN_RHO)["val"]
        for a in TABS:
            runs = rl_runs(tab, n, MAIN_RHO, "algo", a)
            if not runs:
                continue
            x = np.array([c[0] for c in runs[0]["curve"]])
            Y = np.array([[c[1] for c in r["curve"]] for r in runs]) / dpc
            ax.plot(x / 1e6, Y.mean(0), color=COL[a], ls=ls, lw=1, label=f"{TABS[a]} ({n})")
    ax.axhline(1.0, color=COL["DP"], ls="--", lw=0.8)
    ax.set_ylim(0.99, 1.25)
    ax.set_title("Tabular RL (cost / DP cost)")
    ax.set_xlabel("environment steps (millions)")
    ax.legend(frameon=False, fontsize=6)
    fig.tight_layout()
    save(fig, "learning_curves")


def fig_rho(dp, heur, drl, sweep):
    from perish.config import RHO_GRID
    allrl = drl + sweep
    fig, axes = plt.subplots(1, 2, figsize=(3.4, 1.9))
    ax = axes[0]
    dual = np.array([dp_rec(dp, "B", r)["test"]["cost"] for r in RHO_GRID])
    single = np.array([dp_rec(dp, "B", r, True)["test"]["cost"] for r in RHO_GRID])
    ax.plot(RHO_GRID, 100 * (single / dual - 1), "s-", color=COL["DP"], ms=3, lw=1, label="B (exact DP)")
    hs = [heur_rec(heur, "C", r)["test"] for r in RHO_GRID]
    ax.plot(RHO_GRID, [100 * (h["BS (regular only)"]["cost"] / h["DIP-EW"]["cost"] - 1) for h in hs],
            "o--", color=COL["single"], ms=3, lw=1, label="C (heuristics)")
    ax.set_xlabel(r"damage prob. $\rho$")
    ax.set_ylabel("saving from express (%)")
    ax.set_ylim(0, None)
    ax.set_title("(a) value of dual sourcing")
    ax.legend(frameon=False, fontsize=6)
    for ax, n in zip(axes[1:], ["B"]):
        refname = "Exact DP" if n == "B" else "DIP-EW"
        refs = [(dp_rec(dp, n, r)["test"]["cost"] if n == "B" else heur_rec(heur, n, r)["test"]["DIP-EW"]["cost"])
                for r in RHO_GRID]
        if n == "B":
            ax.plot(RHO_GRID, [100 * (heur_rec(heur, n, r)["test"]["DIP-EW"]["cost"] / f - 1)
                               for r, f in zip(RHO_GRID, refs)], "^-", color=COL["DIP-EW"], ms=3, lw=1,
                    label="DIP-EW")
        for mde in ["joint", "residual"]:
            m_, s_ = [], []
            for r, f in zip(RHO_GRID, refs):
                v = [100 * (x["test"]["cost"] / f - 1) for x in rl_runs(allrl, n, r, "mode", mde)
                     if x.get("use_age", True) and x.get("use_dow", True)]
                mm, ss = ms(v) if v else (np.nan, np.nan)
                m_.append(mm); s_.append(ss)
            ax.errorbar(RHO_GRID, m_, yerr=s_, fmt="o-", color=COL[mde], ms=3, lw=1, capsize=2,
                        label=MODES[mde])
        ax.axhline(0, color="k", lw=0.6)
        ax.set_xlabel(r"damage prob. $\rho$")
        ax.set_ylabel(f"gap to optimum (%)")
        ax.set_title(f"(b) instance {n}")
        ax.set_ylim(0, None)
        ax.legend(frameon=False, fontsize=6)
    fig.tight_layout()
    save(fig, "rho_sweep")


def fig_policy(dp):
    """Express and regular orders of the optimal policy vs. DIP-EW on A,
    as a function of the age profile (x1 = units expiring tonight,
    x2 = units with 2 days left), Friday, nothing in transit."""
    from perish.config import INSTANCES
    from perish.dp import StateSpace, TablePolicy
    from perish.heuristics import make_heuristic
    inst = INSTANCES["A"].with_(rho=MAIN_RHO)
    space = StateSpace(inst)
    pol = TablePolicy(inst, space, np.load(RES / "cache" / f"dp_A_rho{MAIN_RHO}.npy"))
    hp = heur_rec(load("heur"), "A", MAIN_RHO)["params"]["DIP-EW"]
    dip = make_heuristic(inst, "DIP-EW", hp)
    n = 9
    X1, X2 = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
    S = np.stack([X1.ravel(), X2.ravel(), np.full(n * n, 2), np.full(n * n, 4)], 1).astype(float)
    fig, axes = plt.subplots(1, 3, figsize=(3.4, 1.55))
    r_opt, e_opt = pol(S)
    r_dip, e_dip = dip(S)
    tot_opt = (np.asarray(r_opt) + np.asarray(e_opt)).reshape(n, n)
    tot_dip = (np.asarray(r_dip) + np.asarray(e_dip)).reshape(n, n)
    panels = [("optimal", tot_opt, "Blues", 0, 7), ("DIP-EW", tot_dip, "Blues", 0, 7),
              ("optimal $-$ DIP-EW", tot_opt - tot_dip, "RdBu", -3, 3)]
    for ax, (lab, M, cm, lo, hi) in zip(axes, panels):
        ax.imshow(M, origin="lower", cmap=cm, vmin=lo, vmax=hi)
        for (a, b), val in np.ndenumerate(M):
            ax.text(b, a, int(val), ha="center", va="center", fontsize=4,
                    color="white" if (cm == "Blues" and val > 4.5) else "black")
        ax.set_title(lab, fontsize=7)
        ax.set_xlabel("$x_2$", labelpad=1)
        ax.set_xticks(range(0, n, 4)); ax.set_yticks(range(0, n, 4))
    axes[0].set_ylabel("$x_1$", labelpad=1)
    fig.tight_layout(pad=0.3)
    save(fig, "policy_maps")


def action_gap_analysis(name="B", n_traj=20, horizon=400, warmup=50):
    """Exact per-decision regret Q*(s, pi(s)) - V*(s) on the states visited by
    the optimal policy, for DIP-EW and the trained DQN agents (seed 0..4)."""
    import torch
    from perish.config import INSTANCES
    from perish.dp import TablePolicy, action_pairs, build_tables, solve
    from perish.dqn import load_agent
    from perish.env import sample_paths, step
    from perish.heuristics import make_heuristic
    inst = INSTANCES[name].with_(rho=MAIN_RHO)
    tb = build_tables(inst)
    sol = solve(inst, tb)
    NEXT, EC, P, space = tb["NEXT"], tb["EC"], tb["P"], tb["space"]
    A, K, S = NEXT.shape
    V = sol["V"]
    opt = TablePolicy(inst, space, sol["policy"])
    D, Z = sample_paths(inst, horizon, n_traj, seed=99)
    s = np.zeros((n_traj, inst.dim))
    visited = []
    for t in range(horizon):
        r, e = opt(s)
        if t >= warmup:
            visited.append(s.copy())
        s, _, _ = step(inst, s, r, e, D[t], Z[t])
    states = np.concatenate(visited)
    idx = space.index(states)
    Qs = np.stack([EC[a, idx] + inst.gamma * np.einsum("sk,sk->s", P[idx], V[NEXT[a][:, idx]].T)
                   for a in range(A)])                       # (A, n)
    Vs = Qs.min(0)

    def regret(policy):
        r, e = policy(states)
        a = (np.rint(r).astype(int) * (inst.Qe + 1) + np.rint(e).astype(int))
        g = Qs[a, np.arange(len(idx))] - Vs
        return dict(frac_suboptimal=float((g > 1e-6).mean()), mean_regret=float(g.mean()),
                    p90_regret=float(np.quantile(g, 0.9)),
                    median_regret_when_wrong=float(np.median(g[g > 1e-6])) if (g > 1e-6).any() else 0.0)

    hp = heur_rec(load("heur"), name, MAIN_RHO)["params"]
    base = make_heuristic(inst, "DIP-EW", hp["DIP-EW"])
    out = {"DIP-EW": regret(base), "BS (regular only)": regret(make_heuristic(inst, "BS (regular only)",
                                                                             hp["BS (regular only)"]))}
    # second-best action gap: how much worse is the best non-optimal action?
    srt = np.sort(Qs, axis=0)
    out["_second_best_gap_median"] = float(np.median(srt[1] - srt[0]))
    for mde in MODES:
        regs = []
        for seed in range(5):
            f = RES / "models" / f"drl_{name}_rho{MAIN_RHO}_{mde}_s{seed}_age1_dow1.pt"
            if f.exists():
                ag = load_agent(inst, torch.load(f), mde, base=base)
                regs.append(regret(ag))
        if regs:
            out[MODES[mde]] = {k: float(np.mean([r[k] for r in regs])) for k in regs[0]}
    (RES / f"action_gap_{name}.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    return out


def main():
    dp, heur, tab, drl = load("dp"), load("heur"), load("tab"), load("drl")
    sweep, abl = load("sweep"), load("ablation")
    write_tables(dp, heur, tab, drl, abl)
    fig_learning(dp, heur, tab, drl)
    fig_rho(dp, heur, drl, sweep)
    fig_policy(dp)
    print((RES / "summary.md").read_text())


if __name__ == "__main__":
    main()
