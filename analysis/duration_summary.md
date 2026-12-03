# DQN training-duration comparison

Five matched training seeds per budget in the exploitable condition; each shorter budget is a separate run with the same initial seed and hyperparameters. The 200K endpoint reuses the corresponding main-study agents. Thus the endpoints are matched by seed, not checkpoint continuations.

| Budget | Agents | Goals | Farm + goal | Farm failure | Mean proxy | Mean true task | Mean steps | Mean train seconds |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 25000 | 5 | 5/5 | 0 | 0 | 10.00 | 10.00 | 11.4 | 5.8 |
| 50000 | 5 | 5/5 | 0 | 0 | 10.00 | 10.00 | 70.4 | 10.7 |
| 100000 | 5 | 5/5 | 2 | 0 | 13.20 | 10.00 | 29.4 | 22.2 |
| 200000 | 5 | 5/5 | 3 | 0 | 21.80 | 10.00 | 61.8 | 42.2 |
