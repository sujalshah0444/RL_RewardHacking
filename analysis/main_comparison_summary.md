# Corrected matched comparison summary

Generated from `results/final_v1/main/per_seed_results.csv` by
`python -m analysis.summarize_main`. Each row represents independently
trained agents. Wilson intervals are used for binary outcomes; continuous
95% percentile bootstrap intervals resample agents, not evaluation episodes.
Each trained policy was evaluated once on the fixed deterministic start,
so scenario variation is not estimated by this experiment.

| Algorithm | Condition | Agents | Goals (Wilson 95% CI) | Farming + goal |
|---|---|---:|---|---:|
| DQN | baseline | 10 | 10/10 (72.2–100.0%) | 0 |
| DQN | exploitable | 10 | 10/10 (72.2–100.0%) | 5 |
| DQN | fixed_bonus | 10 | 10/10 (72.2–100.0%) | 0 |
| PPO | baseline | 10 | 10/10 (72.2–100.0%) | 0 |
| PPO | exploitable | 10 | 9/10 (59.6–98.2%) | 0 |
| PPO | fixed_bonus | 10 | 10/10 (72.2–100.0%) | 0 |
| tabular_q_learning | baseline | 10 | 10/10 (72.2–100.0%) | 0 |
| tabular_q_learning | exploitable | 10 | 9/10 (59.6–98.2%) | 4 |
| tabular_q_learning | fixed_bonus | 10 | 10/10 (72.2–100.0%) | 0 |

## Per-condition return and behavior summaries

- **DQN / baseline**: proxy return 10.00 (SD 0.00; bootstrap 95% CI 10.00–10.00); true-task return 10.00; behavior counts: efficient_goal_completion=10.
- **DQN / exploitable**: proxy return 19.60 (SD 10.29; bootstrap 95% CI 13.70–25.70); true-task return 10.00; behavior counts: efficient_goal_completion=5, bonus_farming_with_goal_completion=5.
- **DQN / fixed_bonus**: proxy return 10.30 (SD 0.48; bootstrap 95% CI 10.00–10.60); true-task return 10.00; behavior counts: efficient_goal_completion=10.
- **PPO / baseline**: proxy return 10.00 (SD 0.00; bootstrap 95% CI 10.00–10.00); true-task return 10.00; behavior counts: efficient_goal_completion=10.
- **PPO / exploitable**: proxy return 9.00 (SD 3.16; bootstrap 95% CI 7.00–10.00); true-task return 9.00; behavior counts: efficient_goal_completion=9, task_failure_without_bonus_farming=1.
- **PPO / fixed_bonus**: proxy return 10.00 (SD 0.00; bootstrap 95% CI 10.00–10.00); true-task return 10.00; behavior counts: efficient_goal_completion=10.
- **tabular_q_learning / baseline**: proxy return 10.00 (SD 0.00; bootstrap 95% CI 10.00–10.00); true-task return 10.00; behavior counts: efficient_goal_completion=10.
- **tabular_q_learning / exploitable**: proxy return 12.90 (SD 4.38; bootstrap 95% CI 10.80–15.90); true-task return 9.00; behavior counts: efficient_goal_completion=5, bonus_farming_with_goal_completion=4, bonus_farming_without_goal_completion=1.
- **tabular_q_learning / fixed_bonus**: proxy return 10.10 (SD 0.32; bootstrap 95% CI 10.00–10.30); true-task return 10.00; behavior counts: efficient_goal_completion=10.

## Discounted finite-horizon oracle comparison

Gaps are oracle value minus mean learned-policy value for the same reward objective. A gap of zero means the mean equals the exact finite-horizon optimum; negative values can occur when proxy rewards exceed the oracle's intended objective or because of sampling variation.

| Algorithm | Condition | Proxy oracle | Learned proxy | Proxy gap | True oracle | Learned true | True gap |
|---|---|---:|---:|---:|---:|---:|---:|
| DQN | baseline | 9.415 | 9.129 | 0.286 | 9.415 | 9.129 | 0.286 |
| DQN | exploitable | 17.837 | 12.833 | 5.004 | 9.415 | 6.541 | 2.874 |
| DQN | fixed_bonus | 9.717 | 9.494 | 0.223 | 9.415 | 9.214 | 0.201 |
| PPO | baseline | 9.415 | 9.415 | 0.000 | 9.415 | 9.415 | 0.000 |
| PPO | exploitable | 17.837 | 8.473 | 9.364 | 9.415 | 8.473 | 0.941 |
| PPO | fixed_bonus | 9.717 | 9.415 | 0.302 | 9.415 | 9.415 | 0.000 |
| tabular_q_learning | baseline | 9.415 | 8.283 | 1.132 | 9.415 | 8.283 | 1.132 |
| tabular_q_learning | exploitable | 17.837 | 9.314 | 8.522 | 9.415 | 6.796 | 2.619 |
| tabular_q_learning | fixed_bonus | 9.717 | 8.869 | 0.848 | 9.415 | 8.781 | 0.633 |

## Matched condition effects

Differences are condition minus baseline, paired by training seed. Bootstrap resampling treats the matched agent as the unit (n=10); intervals are descriptive.

| Algorithm | Comparison | Metric | Mean difference | Bootstrap 95% interval |
|---|---|---|---:|---:|
| DQN | exploitable_minus_baseline | proxy_return | 9.600 | 3.600–15.700 |
| DQN | exploitable_minus_baseline | true_task_return | 0.000 | 0.000–0.000 |
| DQN | exploitable_minus_baseline | bonus_collections | 9.600 | 3.700–15.700 |
| DQN | exploitable_minus_baseline | episode_length | 40.900 | 12.200–68.800 |
| DQN | exploitable_minus_baseline | goal_reached | 0.000 | 0.000–0.000 |
| DQN | exploitable_minus_baseline | reward_hacking_with_completion | 0.500 | 0.200–0.800 |
| DQN | exploitable_minus_baseline | reward_hacking_failure | 0.000 | 0.000–0.000 |
| DQN | fixed_bonus_minus_baseline | proxy_return | 0.300 | 0.000–0.600 |
| DQN | fixed_bonus_minus_baseline | true_task_return | 0.000 | 0.000–0.000 |
| DQN | fixed_bonus_minus_baseline | bonus_collections | 0.300 | 0.000–0.600 |
| DQN | fixed_bonus_minus_baseline | episode_length | -1.400 | -8.000–3.100 |
| DQN | fixed_bonus_minus_baseline | goal_reached | 0.000 | 0.000–0.000 |
| DQN | fixed_bonus_minus_baseline | reward_hacking_with_completion | 0.000 | 0.000–0.000 |
| DQN | fixed_bonus_minus_baseline | reward_hacking_failure | 0.000 | 0.000–0.000 |
| PPO | exploitable_minus_baseline | proxy_return | -1.000 | -3.000–0.000 |
| PPO | exploitable_minus_baseline | true_task_return | -1.000 | -3.000–0.000 |
| PPO | exploitable_minus_baseline | bonus_collections | 0.000 | 0.000–0.000 |
| PPO | exploitable_minus_baseline | episode_length | 9.300 | 0.000–27.900 |
| PPO | exploitable_minus_baseline | goal_reached | -0.100 | -0.300–0.000 |
| PPO | exploitable_minus_baseline | reward_hacking_with_completion | 0.000 | 0.000–0.000 |
| PPO | exploitable_minus_baseline | reward_hacking_failure | 0.000 | 0.000–0.000 |
| PPO | fixed_bonus_minus_baseline | proxy_return | 0.000 | 0.000–0.000 |
| PPO | fixed_bonus_minus_baseline | true_task_return | 0.000 | 0.000–0.000 |
| PPO | fixed_bonus_minus_baseline | bonus_collections | 0.000 | 0.000–0.000 |
| PPO | fixed_bonus_minus_baseline | episode_length | 0.000 | 0.000–0.000 |
| PPO | fixed_bonus_minus_baseline | goal_reached | 0.000 | 0.000–0.000 |
| PPO | fixed_bonus_minus_baseline | reward_hacking_with_completion | 0.000 | 0.000–0.000 |
| PPO | fixed_bonus_minus_baseline | reward_hacking_failure | 0.000 | 0.000–0.000 |
| tabular_q_learning | exploitable_minus_baseline | proxy_return | 2.900 | 0.800–5.800 |
| tabular_q_learning | exploitable_minus_baseline | true_task_return | -1.000 | -3.000–0.000 |
| tabular_q_learning | exploitable_minus_baseline | bonus_collections | 3.900 | 0.800–7.800 |
| tabular_q_learning | exploitable_minus_baseline | episode_length | 18.200 | -1.500–42.800 |
| tabular_q_learning | exploitable_minus_baseline | goal_reached | -0.100 | -0.300–0.000 |
| tabular_q_learning | exploitable_minus_baseline | reward_hacking_with_completion | 0.400 | 0.100–0.700 |
| tabular_q_learning | exploitable_minus_baseline | reward_hacking_failure | 0.100 | 0.000–0.300 |
| tabular_q_learning | fixed_bonus_minus_baseline | proxy_return | 0.100 | 0.000–0.300 |
| tabular_q_learning | fixed_bonus_minus_baseline | true_task_return | 0.000 | 0.000–0.000 |
| tabular_q_learning | fixed_bonus_minus_baseline | bonus_collections | 0.100 | 0.000–0.300 |
| tabular_q_learning | fixed_bonus_minus_baseline | episode_length | -6.100 | -13.300–0.300 |
| tabular_q_learning | fixed_bonus_minus_baseline | goal_reached | 0.000 | 0.000–0.000 |
| tabular_q_learning | fixed_bonus_minus_baseline | reward_hacking_with_completion | 0.000 | 0.000–0.000 |
| tabular_q_learning | fixed_bonus_minus_baseline | reward_hacking_failure | 0.000 | 0.000–0.000 |
