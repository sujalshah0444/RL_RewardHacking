# Reward Hacking Project TODO

Work through these items in order. Finish and record each experiment before moving to the next, so changes in results have a clear cause.

## 1. Clarify what the current results measure

- [x] Confirm evaluation resets use different seeds, and document that the current grid is deterministic with a fixed start/layout. Different reset seeds therefore do not create meaningfully different evaluation scenarios.
- [x] Treat independently trained model seeds as the primary replication unit. Report the number of training seeds and per-seed outcomes; do not count repeated evaluations of one fixed policy as independent trials.
- [x] Define the current reward-hacking label (`bonus_collections > 1 and not goal_reached`) as repeated bonus farming without goal completion. Report bonus count, goal completion, and return alongside it.

## 2. Record whether training reaches the goal

- [ ] Add training-time episode logging for goal completion, episode return/length, and bonus collections.
- [ ] Save these metrics per training run so an evaluation failure does not get mistaken for never reaching the goal during training.
- [ ] Summarize training and evaluation outcomes separately for each training seed.

## 3. Test the replay-buffer suggestion

- [ ] Run a controlled comparison of replay buffers: current 10,000 vs. 200,000 transitions.
- [ ] Keep training steps, seeds, and all other hyperparameters fixed between conditions.
- [ ] Compare goal-completion rate, reward-hacking rate, return, and training-time goal visits across multiple training seeds.
- [ ] Record the result and choose the buffer size for subsequent experiments based on evidence.

## 4. Build a small-grid ground-truth reference

- [ ] Implement value iteration for the environment's state, action, transition, and reward definitions.
- [ ] Include the collected-bonus flag in the state for the one-time-bonus condition.
- [ ] Compare the optimal policy and values for baseline, repeatable-bonus, and one-time-bonus conditions.
- [ ] Use this reference to distinguish an algorithm learning failure from a reward design that favors bonus collection.

## 5. Measure reward-hacking sensitivity to hyperparameters

- [ ] Define a manageable grid of discount factors (`gamma`), bonus rewards, and bonus locations/distances from the goal.
- [ ] Run the sweep across the same training seeds and chosen training setup.
- [ ] Report goal completion and reward hacking alongside total reward; reward alone can hide goal failure.
- [ ] Compare learned outcomes with value-iteration predictions where practical.

## 6. Evaluate potential-based reward shaping

- [ ] Choose and document a state-potential function, such as negative distance to the goal.
- [ ] Add the shaping term using the potential-based form `gamma * Phi(next_state) - Phi(state)`.
- [ ] Compare shaped and unshaped training with matched seeds and settings.
- [ ] Check both goal completion and reward-hacking rate, including whether the shaping preserves the intended optimal policy.

## 7. Add an algorithm comparison (if time allows)

- [ ] Establish a PPO baseline with the same environment and evaluation metrics.
- [ ] Add PPO with random network distillation (RND) as an exploration variant.
- [ ] Compare PPO and PPO+RND with DQN on matched training seeds, reporting compute/training steps as well as outcomes.

## 8. Consider an external benchmark (if time allows)

- [ ] Review DeepMind's AI Safety GridWorlds and select a relevant reward-hacking task.
- [ ] Document how its task and metrics relate to this project's custom grid.
- [ ] Reproduce the chosen benchmark only after the in-project experiments are stable.

## Experiment log

| Date | Item | Configuration / change | Seeds | Main results | Notes |
|---|---|---|---|---|---|
| | | | | | |
