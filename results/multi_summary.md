# Multi-product results (test stream, average daily cost)

| Scenario | DIP-EW independent | DIP-EW coordinated | Pathwise (mean ± std) | vs coordinated | vs independent |
|---|---|---|---|---|---|
| M3 | 42.152 | 40.986 | 40.544 ± 0.034 | -1.08% (5/5 seeds sig. better) | -3.81% |
| M3-loose | 39.943 | 39.943 | 39.799 ± 0.017 | -0.36% (3/3 seeds sig. better) | -0.36% |
| M3-indep | 42.193 | 41.029 | 40.527 ± 0.032 | -1.22% (3/3 seeds sig. better) | -3.95% |

## KPIs on M3 (per product: milk, meat, yogurt)

| Method | Waste % | Fill % | Express % | Overflow units/day | Overflow days % | Truck full (% days) |
|---|---|---|---|---|---|---|
| DIP-EW independent | 1.6/7.1/0.3 | 93.3/87.9/93.0 | 1.9/3.6/1.4 | 0.56 | 25.5 | 1.0 |
| DIP-EW coordinated | 0.9/7.2/0.1 | 89.5/88.0/88.0 | 4.9/3.6/3.7 | 0.18 | 9.7 | 0.5 |
| Pathwise (mean of 5 seeds) | 0.9/5.5/0.1 | 90.7/84.0/88.9 | 5.4/4.7/3.8 | 0.09 | 5.9 | 0.0 |

Generated from results/multi_heur.jsonl and results/multi_pathwise.jsonl.
