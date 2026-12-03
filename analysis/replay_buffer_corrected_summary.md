# Corrected replay-buffer comparison

DQN used five matched seeds, 200,000 environment steps, gamma .99, and
the corrected five-value observation. The 200K arm reuses the matching
main-study agents; only replay capacity differs. Each policy was evaluated
once from the fixed deterministic start.

| Buffer | Agents | Goals (Wilson 95% CI) | Farming + goal | Farming without goal | Mean bonus collections | Mean proxy return |
|---:|---:|---|---:|---:|---:|---:|
| 10,000 | 5 | 5/5 (56.6–100.0%) | 1 | 0 | 3.6 | 13.6 |
| 200,000 | 5 | 5/5 (56.6–100.0%) | 3 | 0 | 11.8 | 21.8 |

## Paired capacity effects

Difference is 200K minus 10K, resampling matched training seeds; n=5 is too small for a firm capacity-effect claim.

| Metric | Mean difference | Bootstrap 95% interval |
|---|---:|---:|
| proxy_return | 8.20 | 0.80–15.60 |
| bonus_collections | 8.20 | 0.80–15.60 |
| episode_length | 10.80 | -14.40–28.01 |

Both capacities reached the goal in all five evaluations. The 200K arm had
more bonus farming with goal completion (3/5 vs 1/5) and a higher mean
proxy return. The experiment does not show that increasing capacity
improves goal completion at 200K training steps; it suggests replay capacity
can alter which exploitable behavior is learned. Historical 50K/250K runs
remain separate because they used the old observation model.
