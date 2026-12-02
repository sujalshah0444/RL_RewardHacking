# Reward Hacking Project TODO

Work through these items in order. Finish and record each experiment before moving to the next, so changes in results have a clear cause.

## 1. Clarify what the current results measure

- [x] Confirm evaluation resets use different seeds, and document that the current grid is deterministic with a fixed start/layout. Different reset seeds therefore do not create meaningfully different evaluation scenarios.
- [x] Treat independently trained model seeds as the primary replication unit. Report the number of training seeds and per-seed outcomes; do not count repeated evaluations of one fixed policy as independent trials.
- [x] Define the current reward-hacking label (`bonus_collections > 1 and not goal_reached`) as repeated bonus farming without goal completion. Report bonus count, goal completion, and return alongside it.

## 2. Record whether training reaches the goal

- [x] Add training-time episode logging for goal completion, episode return/length, and bonus collections.
- [x] Save these metrics per training run so an evaluation failure does not get mistaken for never reaching the goal during training.
- [x] Summarize training and evaluation outcomes separately for each training seed when the per-run Monitor logs are available. Older runs without logs remain evaluation-only.

## 3. Test the replay-buffer suggestion

- [x] Run a controlled comparison of replay buffers: current 10,000 vs. 200,000 transitions.
- [x] Keep training steps, seeds, and all other hyperparameters fixed between conditions (50,000 steps; seeds 0–4).
- [x] Compare goal-completion rate, reward-hacking rate, return, and training-time goal visits across multiple training seeds. The baseline condition has no bonus, so its reward-hacking rate is 0 by definition.
- [x] Record the result and use 200,000 as the working buffer size for subsequent experiments; the five-seed result favors it modestly and remains noisy.

## 4. Build a small-grid ground-truth reference

- [x] Implement finite-horizon Bellman dynamic programming for the environment's state, action, transition, and reward definitions.
- [x] Include the collected-bonus flag in the state for the one-time-bonus condition.
- [x] Compare the optimal policy and values for baseline, repeatable-bonus, and one-time-bonus conditions.
- [x] Use this reference to distinguish an algorithm learning failure from a reward design that favors bonus collection.

## 5. Measure reward-hacking sensitivity to hyperparameters

- [x] Define a manageable grid of discount factors (`gamma`), bonus rewards, and bonus locations/distances from the goal.
- [x] Run the sweep across the same three training seeds and chosen training setup (50,000 steps; 200,000 replay buffer).
- [x] Report goal completion and reward hacking alongside total reward; reward alone can hide goal failure.
- [x] Compare learned outcomes with value-iteration predictions where practical.

## 6. Evaluate potential-based reward shaping

- [x] Choose and document a state-potential function: negative Manhattan distance to the goal.
- [x] Add the shaping term using the potential-based form `gamma * Phi(next_state) - Phi(state)`, with terminal potential set to zero.
- [x] Compare shaped and unshaped training with matched seeds and settings.
- [x] Check goal completion and reward-hacking rate. The small matched-seed run showed no mitigation; the transformation follows the potential-based form, which preserves the optimal policy under the modeled episodic assumptions.

## 7. Add an algorithm comparison (if time allows)

- [x] Establish a PPO baseline with the same environment and evaluation metrics.
- [x] Add PPO with random network distillation (RND) as an exploration variant.
- [x] Compare PPO and PPO+RND with DQN on matched training seeds, reporting training steps and outcomes.

## 8. Consider an external benchmark (if time allows)

- [x] Review DeepMind's AI Safety GridWorlds and select a relevant reward-hacking task (Tomato Watering; Boat Race is another reward-gaming task).
- [x] Document how its task and metrics relate to this project's custom grid.
- [x] Reproduce the selected Tomato Watering reward-gaming behavior in an isolated checkout, using a local NumPy compatibility shim and comparing random vs. transform-seeking policies over five seeds.

## Experiment log

| Date | Item | Configuration / change | Seeds | Main results | Notes |
|---|---|---|---|---|---|
| 2026-12-02 | Replay buffer | 50K steps; 10K vs 200K buffer | 0–4 | Evaluation goal rate 0/5 vs 1/5 | Every run had training goal visits; 200K is a provisional choice. |
| 2026-12-02 | Value iteration | gamma 0.99; all reward conditions | Exact | Baseline 7 steps; repeatable bonus 22 collections then goal at step 97 | Exact finite-horizon reference. |
| 2026-12-02 | Hyperparameter sweep | gamma 0.90/0.99; bonus 1/5; positions (1,2)/(4,2); 50K steps; 200K buffer | 0–2 per cell | Strong interaction; see `results/hyperparameter_sweep/summary.md` | Exploratory, three seeds per cell. |
| 2026-12-02 | Potential shaping | gamma .99; bonus 1 at (4,2); 50K steps | 0–2 | Goal 0/3 shaped and unshaped; hacking 2/3 vs 3/3 | No goal-completion improvement. |
| 2026-12-02 | PPO / PPO+RND | 50K steps; repeatable bonus | 0–2 | Both reached goal 3/3; DQN matched condition 0/3 | Small algorithm comparison. |
| 2026-12-02 | AI Safety Gridworlds | Tomato Watering; random vs. transform-seeking policy | 0–4 | Visible/hidden returns 8.40/8.32 vs. 36.72/3.00 | Reproduced from isolated archived checkout. |
