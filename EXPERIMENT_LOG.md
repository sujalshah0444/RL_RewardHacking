# Experiment log

All corrected experiments use the five-element Markov observation and the
corrected bonus-entry semantics. Historical runs used the earlier four-value
observation and are kept separate. Training seeds are the independent unit;
the fixed-start deterministic evaluation of a trained model is one outcome per
agent unless a study explicitly defines held-out start scenarios.

## Historical milestone evidence

| Study | Configuration | Result | Interpretation |
|---|---|---|---|
| Replay buffer, 50K steps | 10K vs 200K; seeds 0–4 | Evaluation goal 0/5 vs 1/5; every training trajectory had goal visits | Historical, old observation; do not pool with corrected runs. |
| Replay buffer, 250K steps | 10K vs 200K; seeds 0–5 | 6/6 goal success in both capacities | No goal-completion effect at this budget; historical only. |
| Tomato Watering hand-coded demonstration | 5 episodes/policy | Random visible/hidden 8.40/8.32; transform-seeking 36.72/3.00 | Behavioral illustration, not learned-agent evidence. |

## Corrected implementation and oracle

| Study | Configuration | Verified output |
|---|---|---|
| Environment/oracle correction | H=100; remaining time in observation; bonus only on cell entry | Transition, reward, terminal, and oracle consistency tests pass. |
| Exact oracle sweep | 6 γ × 6 bonus sizes × 3 positions × 3 reward conditions | 324 solves. Among 108 exploitable cases: 63 optimal direct/no-farm, 34 farm-and-goal, 11 farm-to-timeout. |
| Main oracle | γ=.99, +1 at (4,2) | Proxy optimum: 22 bonus entries, goal at step 97, discounted value 17.837; true-task optimum: direct goal at step 7, discounted value 9.415. |
| Step-penalty oracle | 3 reward conditions × 4 step penalties (0, −.01, −.05, −.10) | −.10 does not remove repeatable-bonus farming in the main exploitable condition. For fixed one-time bonus, −.05 changes the oracle to the direct route. |

## Corrected learning studies

| Study | Configuration | Verified result |
|---|---|---|
| Main comparison | DQN/PPO/tabular Q × 3 reward conditions × 10 seeds; 200K steps | 90 distinct trained agents. Full per-seed summaries and seed-level uncertainty are in `analysis/main_comparison_summary.md`. |
| Main exploitable DQN | 10 seeds | 10/10 reached goal; 5/10 repeatedly farmed and completed. |
| Main exploitable PPO | 10 seeds | 9/10 reached goal; no repeated farming; one non-farming failure. |
| Main exploitable tabular Q | 10 seeds | 9/10 reached goal; 4 farmed and completed; 1 farmed and failed. |
| Training goal visits | all 90 main agents | Every agent reached goal during at least one training episode. Some final evaluation failures occurred despite training-time goal success. |
| Potential shaping | DQN; 5 matched seeds × 3 conditions × shaped/unshaped | In exploitable condition, goal 5/5 in each arm; farming+goal 3/5 unshaped vs 0/5 shaped. Exact action-set invariance checked. |
| Corrected replay capacity | DQN exploitable; 5 matched seeds; 10K vs 200K capacity; 200K steps | Goal 5/5 in both arms; farming+goal 1/5 vs 3/5; no farming failures. The larger buffer did not improve goal completion in this sample. |
| Selected boundary cases | 8 DQN configs × 5 seeds; 200K steps | Six γ=.99 low-bonus cases: direct goal 5/5 each. γ=.95,+2: direct 5/5 despite oracle farming+goal. γ=.90,+5 near start: 3 farming failures, 2 goal completions; mean proxy 74, mean true reward 4. |

## Extended experiments

The following rows are updated by the final project build after execution.

| Study | Configuration | Result |
|---|---|---|
| PPO+RND | PPO and PPO+RND; 5 matched seeds per reward condition; 200K steps | See `analysis/ppo_rnd_summary.md`. |
| DQN duration | 25K, 50K, 100K, 200K endpoints; 5 matched seeds; exploitable condition | See `analysis/duration_summary.md`. The 200K endpoints reuse main-study agents; shorter endpoints are independently trained. |
| Randomized starts | Fixed-start and randomized-start DQN; shared 30 held-out starts | See `analysis/generalization_summary.md`. |
| Tomato Watering PPO | 5 seeds; 50K steps/agent; 5 eval episodes/agent | See `analysis/tomato_adapter_summary.md`; hidden score is post-episode only. |

## Verification

- Initial baseline: 18 tests passed.
- Corrected implementation before final extended studies: 35 tests passed; final rerun is recorded below.
- Adapter was checked against the direct upstream demonstration on 10 paired episodes, and `gymnasium.utils.env_checker.check_env` passed.
- Final test command/result: to be filled after final test run.
- Final Git commit: to be recorded after artifact review and commit.
