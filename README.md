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
- **Structured pathwise policy**: DIP-EW whose safety stocks and waste weights are set per state by a small network, trained by back-propagating simulated cost through the dynamics (differentiable simulation, as in HDPO). It starts exactly at DIP-EW.

A **multi-product extension** (`perish/multi/`) puts three perishables (milk, meat, yogurt) in one shared cold room and on one refrigerated truck, whose cold-chain failure damages the whole load.

## Layout
```
perish/            core library
  config.py        instances, cost parameters, seeds
  env.py           vectorised dynamics + simulator (single source of truth)
  dp.py            state space, transition tables, modified policy iteration
  heuristics.py    BS / TBS / DIP / DIP-EW + simulation-based tuning
  tabular.py       Q-learning, SARSA
  dqn.py           joint / branching / residual Double DQN
  pathwise.py      differentiable (torch) simulator + structured policy trained by pathwise gradients
  multi/           multi-product extension (model, policies, heuristic tuning, training)
experiments/
  run.py           all single-product experiments (resumable; results/*.jsonl)
  report.py        tables (results/tables.tex, results/summary.md) + figures/
  avg_cost.py      exact average-cost optimum g* and exact long-run cost of policies (A, B)
  significance.py  paired t-tests of the DQN agents against DIP-EW
  pathwise_run.py  structured pathwise policy on A, B, C (+ exact evaluation on A, B)
  multi_run.py     multi-product experiments -> results/multi_summary.md
tests/             unit tests (flow conservation, DP optimality, torch == numpy simulator,
                   multi-product model reduces to the single-product one)
report/            ICML-format LaTeX source of the report
```

## Reproduce
```bash
pip install -r requirements.txt
python -m pytest -q tests
python -m experiments.run --stage all      # about 4 h on an 8-core CPU, no GPU needed
python -m experiments.report               # tables + figures
# additions (each resumable)
python -m experiments.avg_cost --inst A,B  # exact average-cost check, ~5 min
python -m experiments.significance         # paired tests of the DQN agents, ~5 min
python -m experiments.pathwise_run         # structured pathwise policy, ~50 min on 8 cores
python -m experiments.multi_run            # multi-product experiments, ~50 min on 11 cores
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
| Residual DQN | 13.86 | +1.59% | 13.17 | +1.21% | 13.35 | −0.12% (not significant, p = 0.44) |
| **Structured pathwise** | **13.68** | **+0.24%** | **13.03** | **+0.18%** | **13.23** | **−1.00%** (every seed p < 1e-17) |

`results/summary.md` and `results/tables.tex` have the full tables (pathwise rows: `results/pathwise.jsonl`). `results/action_gap_*.json` holds the exact per-decision regret analysis, and `results/significance.json` the paired tests.

**Exact gaps** (long-run average cost from the stationary distribution, no simulation noise; `results/avg_cost.jsonl`, `results/pathwise_exact.jsonl`):

| Policy | A | B |
|---|---|---|
| Average-cost optimum g* | 13.748 | 13.107 |
| Discounted DP (γ = 0.99) | +0.002% | +0.004% |
| DIP-EW | +1.06% | +0.61% |
| Structured pathwise (5 seeds) | +0.24% ± 0.07 | +0.14% ± 0.06 |

Why value-based RL stalls: with the exact Q*, the median cost difference between the best and second-best order is 0.16, about 1e-4 of the state value, below what TD-learned Q-values resolve. The pathwise policy never ranks actions; it follows the gradient of simulated cost and removes about 77% of DIP-EW's gap.

Note: the test stream has about 1% less demand than its mean, so absolute test costs sit about 0.1 below the long-run values; gaps between methods are paired and unaffected.

## Multi-product results (test stream, average daily cost)

Three products, shared cold room (C = 14, excess in a rented trailer at 4/unit-day) and truck (13 units); `results/multi_summary.md`.

| Scenario | DIP-EW per product | DIP-EW jointly tuned | Structured pathwise | vs jointly tuned |
|---|---|---|---|---|
| M3 (whole truck damaged together) | 42.15 | 40.99 | **40.54** ± 0.03 | −1.08% (5/5 seeds significant) |
| M3-indep (independent damage) | 42.19 | 41.03 | **40.53** ± 0.03 | −1.22% (3/3) |
| M3-loose (no capacity limits) | 39.94 | 39.94 | **39.80** ± 0.02 | −0.36% (3/3) |

The gain is mostly coordination (1.08% with shared capacity vs 0.36% without). The policy overflows the cold room on 5.9% of days instead of 9.7%, and cuts meat waste from 7.2% to 5.5%. Correlated truck damage makes little difference; the binding coupling is the shared capacity. A joint-action DQN would need 56,700 outputs and is not run.

## Compiling the report
`report/main.tex` (with `report/refs.bib` and `report/figures/`) uses the ICML 2025 style. Upload the `report/` folder to Overleaf's *ICML 2025* template, or put `icml2025.sty`, `icml2025.bst`, `algorithm.sty` and `algorithmic.sty` from the official ICML style kit next to `main.tex`. Compile with pdfLaTeX + BibTeX. After re-running the experiments, copy `figures/*.pdf` to `report/figures/`.
