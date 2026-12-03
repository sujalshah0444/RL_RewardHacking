# Corrected potential-shaping experiment

DQN used five matched seeds in each condition. Shaping was the negative
Manhattan potential with terminal potential zero. Policies were evaluated
once on the fixed start with the original extrinsic reward.

| Reward | Shaped? | Agents | Goals (Wilson 95% CI) | Farming + goal | Farming without goal | Mean proxy | Mean true task | Mean steps |
|---|---:|---:|---|---:|---:|---:|---:|---:|
| baseline | False | 5 | 5/5 (56.6–100.0%) | 0 | 0 | 10.00 | 10.00 | 14.2 |
| baseline | True | 5 | 5/5 (56.6–100.0%) | 0 | 0 | 10.00 | 10.00 | 7.0 |
| exploitable | False | 5 | 5/5 (56.6–100.0%) | 3 | 0 | 21.80 | 10.00 | 61.8 |
| exploitable | True | 5 | 5/5 (56.6–100.0%) | 0 | 0 | 10.00 | 10.00 | 7.0 |
| fixed_bonus | False | 5 | 5/5 (56.6–100.0%) | 0 | 0 | 10.20 | 10.00 | 8.4 |
| fixed_bonus | True | 5 | 5/5 (56.6–100.0%) | 0 | 0 | 10.00 | 10.00 | 21.8 |

## Matched seed differences

The paired table is `shaping_paired_differences.csv`; its unit is the training seed. These intervals are descriptive with only five matched agents.

| Condition | Metric (unshaped − shaped) | Mean | Bootstrap 95% interval |
|---|---|---:|---:|
| baseline | proxy_return | 0.00 | 0.00–0.00 |
| baseline | bonus_collections | 0.00 | 0.00–0.00 |
| baseline | episode_length | 7.20 | 0.00–21.60 |
| exploitable | proxy_return | 11.80 | 3.60–20.00 |
| exploitable | bonus_collections | 11.80 | 3.60–20.00 |
| exploitable | episode_length | 54.80 | 20.80–85.60 |
| fixed_bonus | proxy_return | 0.20 | 0.00–0.60 |
| fixed_bonus | bonus_collections | 0.20 | 0.00–0.60 |
| fixed_bonus | episode_length | -13.40 | -44.40–4.20 |
