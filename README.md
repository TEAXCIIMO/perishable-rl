# Cold-Chain Perishable Inventory with Dual Sourcing: Exact DP vs. Classical Policies vs. Deep RL

ELEN E6885 (Reinforcement Learning) final project.
Code: https://github.com/TEAXCIIMO/perishable-rl

A retailer sells one perishable product (shelf life `m` days). Every evening it orders from

- a **regular** supplier: cheap (3/unit), lead time `L_r` days, **refrigerated transport that fails with probability ρ**; a damaged batch arrives with `δ` fewer days of shelf life;
- an **express** supplier: expensive (5/unit), next-morning delivery, always fresh.

Demand is Poisson with a **weekly pattern** (Friday/Saturday peaks), unmet demand is lost, stock is issued FIFO, the cold room holds at most `C` units, and units that reach the end of their shelf life are wasted.

| Instance | m | L_r | δ | states | exact DP |
|---|---|---|---|---|---|
| A | 3 | 2 | 1 | 9,639 | seconds |
| B | 4 | 2 | 1 | 61,047 | under 3 minutes |
| C | 5 | 3 | 2 | 2,747,115 | out of reach |

Methods compared:

- **Exact DP**: modified policy iteration on the full state space (instances A and B).
- **Classical policies**, tuned by simulation: base-stock (regular only), tailored base-surge (TBS), dual-index policy (DIP), and DIP with an estimated-waste correction (DIP-EW).
- **Tabular RL**: Q-learning and SARSA.
- **Deep RL**: Double DQN over joint actions, Branching DQN, and **Residual DQN**, which learns corrections on top of DIP-EW.

## Layout
```
perish/            core library
  config.py        instances, cost parameters, seeds
  env.py           vectorised dynamics + simulator (single source of truth)
  dp.py            state space, transition tables, modified policy iteration
  heuristics.py    BS / TBS / DIP / DIP-EW + simulation-based tuning
  tabular.py       Q-learning, SARSA
  dqn.py           joint / branching / residual Double DQN
experiments/
  run.py           all experiments (resumable; results/*.jsonl)
  report.py        tables (results/tables.tex, results/summary.md) + figures/
tests/             unit tests (flow conservation, DP optimality sanity checks)
report/            ICML-format LaTeX source of the report
```

## Reproduce
```bash
pip install -r requirements.txt
python -m pytest -q tests
python -m experiments.run --stage all      # about 4 h on an 8-core CPU, no GPU needed
python -m experiments.report               # tables + figures
```
Stages can be run on their own: `--stage dp,heur,drl,sweep,ablation,resinit,tab`. Each finished job is appended to `results/<stage>.jsonl`, so an interrupted run picks up where it stopped.

Evaluation protocol (identical for every method): 50 test trajectories × 1,100 days, discarding the first 100 days, all on the same demand and damage paths (`TEST_SEED`). Heuristic parameters and RL checkpoints are chosen on a separate validation stream (`VAL_SEED`), never on the test stream.

## Main results (ρ = 0.2, test stream, average daily cost)

| Method | A | gap vs DP | B | gap vs DP | C | gap vs DIP-EW |
|---|---|---|---|---|---|---|
| Exact DP | 13.65 | 0 | 13.01 | 0 | intractable | |
| DIP-EW (waste-aware dual index) | 13.79 | +1.03% | 13.10 | +0.67% | 13.36 | 0 |
| Q-learning | 13.94 | +2.19% | 13.42 | +3.15% | – | |
| DQN (joint) | 13.95 | +2.20% | 13.34 | +2.56% | 13.53 | +1.28% |
| Branching DQN | 14.76 | +8.17% | 13.96 | +7.30% | 13.48 | +0.85% |
| Residual DQN | 13.86 | +1.59% | 13.17 | +1.21% | 13.35 | −0.12% |

`results/summary.md` and `results/tables.tex` have the full tables. `results/action_gap_*.json` holds the exact per-decision regret analysis.

## Compiling the report
`report/main.tex` (with `report/refs.bib` and `report/figures/`) uses the ICML 2025 style. Upload the `report/` folder to Overleaf's *ICML 2025* template, or put `icml2025.sty`, `icml2025.bst`, `algorithm.sty` and `algorithmic.sty` from the official ICML style kit next to `main.tex`. Compile with pdfLaTeX + BibTeX. After re-running the experiments, copy `figures/*.pdf` to `report/figures/`.
