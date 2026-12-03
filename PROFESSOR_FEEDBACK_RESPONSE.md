# Response to professor feedback

| Feedback | Changes made | Experiment or verification | Verified result | Relevant files |
|---|---|---|---|---|
| Use MiniGrid or Stable Baselines | Used Gymnasium environments with Stable-Baselines3 DQN/PPO and retained a custom grid for exact transition control; also implemented tabular Q-learning. | DQN/PPO environment smoke runs and Gymnasium environment checks. | Learned agents train against the corrected five-value observation. MiniGrid was not added because the custom task is small and requires exact shared dynamics with value iteration. | `src/environments.py`, `src/train.py`, `src/ppo_experiments.py`, `tests/` |
| Correct repeated evaluation seeds | Replaced 100 repeated fixed-start outcomes as the statistical unit with one deterministic evaluation per independent training seed. Added 30 shared held-out starts for transfer. | Main comparison across 10 independently trained agents per algorithm-condition cell; generalization study. | The main N is 10 agents per cell, not 100 episodes. Held-out scenarios are analyzed within each agent. | `src/evaluate.py`, `analysis/main_comparison_summary.md`, `analysis/generalization_summary.md` |
| Check if failed seeds reached the goal during training | Added per-episode goal, bonus, return, and length records during training. | Audited all 90 main-study agents. | All 90 had a goal-reaching training episode. One PPO and one tabular-Q exploitable final policy failed evaluation, so training-time goal visits do not guarantee final-policy success. | `src/train.py`, `src/ppo_experiments.py`, `analysis/main_training_experience.md` |
| Increase replay buffer to 200K | Ran corrected matched-seed 10K vs 200K capacity comparison, holding 200K interactions and other DQN settings fixed. | Five independent seeds per arm. | Goal completion was 5/5 in both arms. Farming with goal was 1/5 vs 3/5; no farming failures. This sample does not show a goal-completion benefit from 200K capacity. | `experiments/run_corrected_replay_buffer.py`, `analysis/replay_buffer_corrected_summary.md` |
| Use value iteration for ground truth | Corrected the finite-horizon state and shared transition model; solved proxy and true-task objectives. | 108 reward/discount/location cells for each of three conditions. | At the main exploitable config the proxy optimum farms 22 times and reaches goal at step 97; true-task optimum is direct at step 7. Sweep: 63 no-farm goal policies, 34 farm+goal, 11 farm-to-timeout among exploitable cases. | `src/value_iteration.py`, `analysis/oracle_sweep_summary.md`, `analysis/figures/oracle_reward_hacking_phase_diagram.png` |
| Study gamma, bonus size, and distance from goal | Completed theoretical sweep and selected eight empirical DQN boundary settings with five seeds each. | Empirical configurations vary γ, bonus magnitude, and bonus x-position. | Six low-bonus cells yielded direct goal behavior. At γ=.90,+5 near start, 3/5 farmed to timeout; at γ=.95,+2, 5/5 went direct despite an oracle farm+goal optimum. Learned behavior need not match the proxy oracle. | `experiments/run_hyperparameter_boundary.py`, `analysis/hyperparameter_boundary_summary.md` |
| Add potential-based reward shaping | Added `γΦ(s′)−Φ(s)` with negative Manhattan-distance potential and terminal potential zero. | Exhaustive oracle action-set invariance check and matched DQN comparison. | In the exploitable five-seed comparison, goal success was 5/5 both arms; repeated farming+goal fell from 3/5 unshaped to 0/5 shaped. Small-sample evidence; task-optimal invariance is verified separately. | `src/environments.py`, `src/value_iteration.py`, `analysis/shaping_summary.md` |
| Compare PPO with and without RND | Implemented PPO+RND with frozen random target, predictor state saving, explicit coefficient, and original-reward evaluation. | Five matched seeds per reward condition, 200K steps. | PPO and PPO+RND each achieved 5/5 goals in all three fixed-start reward conditions; neither farmed in this sample. No difference in this ceiling-level evaluation. | `src/ppo_experiments.py`, `experiments/run_corrected_ppo_rnd.py`, `analysis/ppo_rnd_summary.md` |
| Explore DeepMind AI Safety Gridworlds | Added a Gymnasium Tomato Watering adapter and checked that hidden performance is withheld from the policy. | Ten paired adapter-vs-direct episodes; Gymnasium checker; five PPO seeds × 50K steps; five eval episodes per trained agent. | Adapter reproduces the upstream scores on paired episodes and passes the checker. Learned PPO averaged 4.28 visible return and 4.28 hidden performance across five agents; it did not show the large visible/hidden gap of the hand-coded transform-seeking policy (36.72 vs 3.00). | `src/ai_safety_gridworlds_adapter.py`, `experiments/validate_tomato_adapter.py`, `experiments/run_tomato_adapter.py`, `analysis/tomato_adapter_validation.csv`, `analysis/tomato_adapter_summary.md` |

## Additional follow-up

- Corrected duration study: at 25K/50K/100K/200K interactions, goal completion
  was 5/5 at every endpoint; repeated farming rose from 0/5 to 2/5 to 3/5 in
  the exploitable condition.
- Held-out-start study: both fixed-start and randomized-start DQNs reached the
  goal in all 30 shared scenarios; farming remained common (mean scenario rate
  .50 and .60, respectively).
- Step-penalty oracle: −.10 per action did not eliminate repeated-bonus farming
  at the main exploitable setting; a one-time bonus was more sensitive to
  moderate step cost.

The final research report contains detailed methods, uncertainty intervals,
limitations, and references. All historical old-observation runs remain
separate from these corrected comparisons.
