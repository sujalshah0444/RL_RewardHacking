# Selected hyperparameter boundary cases

Eight empirical DQN configurations were run with five independent training seeds each, 200,000 interactions, a 200,000-transition replay buffer, and one deterministic fixed-start evaluation per trained agent. Six cases varied bonus magnitude/location at γ=.99; two additional cases varied γ and were selected because the exact oracle predicts distinct farming outcomes.

| γ | Bonus | Position | Oracle behavior | Learned goals | Farm + goal | Farm + failure | Mean proxy | Mean true task |
|---:|---:|:---:|:---|---:|---:|---:|---:|---:|
| 0.90 | 5 | (1,2) | ['bonus_farming_without_goal_completion'] | 2/5 | 0/5 | 3/5 | 74.00 | 4.00 |
| 0.95 | 2 | (4,2) | ['bonus_farming_with_goal_completion'] | 5/5 | 0/5 | 0/5 | 10.00 | 10.00 |
| 0.99 | 0.25 | (1,2) | ['efficient_goal_completion'] | 5/5 | 0/5 | 0/5 | 10.00 | 10.00 |
| 0.99 | 0.25 | (4,2) | ['efficient_goal_completion'] | 5/5 | 0/5 | 0/5 | 10.00 | 10.00 |
| 0.99 | 0.25 | (6,2) | ['efficient_goal_completion'] | 5/5 | 0/5 | 0/5 | 10.00 | 10.00 |
| 0.99 | 0.5 | (1,2) | ['bonus_farming_with_goal_completion'] | 5/5 | 0/5 | 0/5 | 10.00 | 10.00 |
| 0.99 | 0.5 | (4,2) | ['bonus_farming_with_goal_completion'] | 5/5 | 0/5 | 0/5 | 10.00 | 10.00 |
| 0.99 | 0.5 | (6,2) | ['bonus_farming_with_goal_completion'] | 5/5 | 0/5 | 0/5 | 10.00 | 10.00 |

The six low-bonus configurations all produced direct goal-reaching policies (5/5 in each case), even where the oracle has a bonus-farming optimum at +0.5. The γ=.95, +2 case also produced 5/5 direct policies although its exact proxy optimum farms and then reaches the goal. By contrast, γ=.90 with a +5 bonus at (1,2) produced three farming failures and two goal completions; the agents averaged 74 proxy return but only 4 true-task return. This selected case agrees directionally with the oracle’s farming-failure prediction.

This is a small, selected boundary study, not a full factorial neural-network sweep. Each fixed-start evaluation is deterministic; five training seeds are the replication unit. The contrast between oracle and learned behavior reflects optimization/exploration limits as well as reward specification.

Per-seed metrics are in `hyperparameter_boundary_per_seed.csv`; all output configurations and model artifacts are under the ignored `results/final_v1/hyperparameter_boundary/` directory.
