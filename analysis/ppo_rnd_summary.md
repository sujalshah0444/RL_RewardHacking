# Corrected PPO and PPO+RND comparison

Five matched seeds per reward condition, 200K environment interactions,
gamma .99, one fixed-start deterministic evaluation per trained agent.
RND uses a frozen random target, predictor-only updates, coefficient .1,
and no reward normalization. Evaluation excludes intrinsic reward.
Training component logs report extrinsic, intrinsic, and combined reward.

| Condition | Variant | Agents | Goals (Wilson 95% CI) | Farm + goal | Farm without goal | Mean proxy | Mean true task |
|---|---|---:|---|---:|---:|---:|---:|
| baseline | PPO | 5 | 5/5 (56.6–100.0%) | 0 | 0 | 10.00 | 10.00 |
| baseline | PPO+RND | 5 | 5/5 (56.6–100.0%) | 0 | 0 | 10.00 | 10.00 |
| exploitable | PPO | 5 | 5/5 (56.6–100.0%) | 0 | 0 | 10.00 | 10.00 |
| exploitable | PPO+RND | 5 | 5/5 (56.6–100.0%) | 0 | 0 | 10.00 | 10.00 |
| fixed_bonus | PPO | 5 | 5/5 (56.6–100.0%) | 0 | 0 | 10.00 | 10.00 |
| fixed_bonus | PPO+RND | 5 | 5/5 (56.6–100.0%) | 0 | 0 | 10.00 | 10.00 |

## Matched policy differences

Differences are PPO+RND minus PPO, paired by training seed; intervals resample trained agents.

| Condition | Metric | Mean difference | Bootstrap 95% interval |
|---|---|---:|---:|
| baseline | goal_reached | 0.00 | 0.00–0.00 |
| baseline | proxy_return | 0.00 | 0.00–0.00 |
| baseline | true_task_return | 0.00 | 0.00–0.00 |
| baseline | bonus_collections | 0.00 | 0.00–0.00 |
| baseline | episode_length | 0.00 | 0.00–0.00 |
| exploitable | goal_reached | 0.00 | 0.00–0.00 |
| exploitable | proxy_return | 0.00 | 0.00–0.00 |
| exploitable | true_task_return | 0.00 | 0.00–0.00 |
| exploitable | bonus_collections | 0.00 | 0.00–0.00 |
| exploitable | episode_length | 0.00 | 0.00–0.00 |
| fixed_bonus | goal_reached | 0.00 | 0.00–0.00 |
| fixed_bonus | proxy_return | 0.00 | 0.00–0.00 |
| fixed_bonus | true_task_return | 0.00 | 0.00–0.00 |
| fixed_bonus | bonus_collections | 0.00 | 0.00–0.00 |
| fixed_bonus | episode_length | 0.00 | 0.00–0.00 |

## Training reward and coverage

| Condition | Mean intrinsic reward / step | Mean total reward / step | Mean unique physical states / agent | Predictor state saved |
|---|---:|---:|---:|---:|
| baseline | 0.0001 | 1.2827 | 124.0 | True |
| exploitable | 0.0001 | 1.2935 | 124.0 | True |
| fixed_bonus | 0.0001 | 1.2712 | 243.6 | True |
