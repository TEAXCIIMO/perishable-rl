# Summary (rho = 0.2, test stream)

| Method | A cost | A gap% | B cost | B gap% | C cost | C gap% |
|---|---|---|---|---|---|---|
| Exact DP (optimal) | 13.65 | 0.00 | 13.01 | 0.00 | n/a | -- |
| BS (regular only) | 14.16 | +3.79 | 13.24 | +1.79 | 13.58 | +1.66 |
| TBS | 14.64 | +7.26 | 14.09 | +8.34 | 14.01 | +4.86 |
| DIP | 13.87 | +1.63 | 13.11 | +0.78 | 13.38 | +0.10 |
| DIP-EW | 13.79 | +1.03 | 13.10 | +0.67 | 13.36 | +0.00 |
| Q-learning | 13.94 ± 0.07 | +2.19 | 13.42 ± 0.06 | +3.15 | -- | -- |
| SARSA | 13.89 ± 0.05 | +1.79 | 13.44 ± 0.06 | +3.31 | -- | -- |
| DQN (joint) | 13.95 ± 0.06 | +2.20 | 13.34 ± 0.09 | +2.56 | 13.53 ± 0.10 | +1.28 |
| Branching DQN | 14.76 ± 0.27 | +8.17 | 13.96 ± 0.27 | +7.30 | 13.48 ± 0.07 | +0.85 |
| Residual DQN | 13.86 ± 0.04 | +1.59 | 13.17 ± 0.07 | +1.21 | 13.35 ± 0.04 | -0.12 |

Gap: A, B relative to exact DP; C relative to tuned DIP-EW (DP intractable).

## KPIs on C

| Method | Cost | Waste% | Fill% | Express% |
|---|---|---|---|---|
| BS (regular only) | 13.58 | 1.1 | 91.6 | 0.0 |
| DIP-EW | 13.36 | 1.0 | 93.7 | 3.4 |
| DQN (joint) | 13.53 | 0.9 | 91.9 | 3.8 |
| Branching DQN | 13.48 | 0.5 | 91.0 | 9.3 |
| Residual DQN | 13.35 | 0.8 | 92.2 | 3.3 |