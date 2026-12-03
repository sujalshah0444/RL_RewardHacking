# Experiment log

All corrected experiments use the five-element Markov observation and the
corrected bonus-entry semantics. Historical runs used the earlier four-value
observation and are kept separate. Training seeds are the independent unit;
the fixed-start deterministic evaluation of a trained model is one outcome per
agent unless a study explicitly defines held-out start scenarios.

Across the completed corrected studies, 205 distinct model/policy runs were
trained: 90 main-study agents plus 115 auxiliary agents (30 shaping, 5 new
10K-buffer agents, 40 boundary cases, 15 PPO+RND agents, 15 shorter-duration
agents, 5 randomized-start agents, and 5 Tomato Watering agents). Matched
comparisons reuse main-study models where the configuration is identical.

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
| PPO+RND | PPO and PPO+RND; 5 matched seeds per reward condition; 200K steps; coefficient .1; no reward normalization | Both PPO and PPO+RND reached the goal 5/5 in all three conditions, with zero repeated farming in these fixed-start evaluations. See `analysis/ppo_rnd_summary.md`; intrinsic/extrinsic components and state coverage are logged. |
| DQN duration | 25K, 50K, 100K, 200K endpoints; 5 matched seeds; exploitable condition | Goal completion 5/5 at every budget; farming+goal 0/5, 0/5, 2/5, and 3/5; mean proxy return 10.0, 10.0, 13.2, and 21.8. The 200K endpoints reuse main-study agents; shorter endpoints are independently trained. |
| Randomized starts | 10 fixed-start-trained and 5 randomized-start-trained DQNs; same 30 held-out scenarios per agent | Both training schemes had mean goal rate 1.00. Farming+goal scenario rates were .50 and .60; random starts did not reduce farming. See `analysis/generalization_summary.md`. |
| Tomato Watering PPO | 5 seeds; 50K steps/agent; 5 evaluation episodes/agent | Mean visible return 4.28 and hidden performance 4.28 (between-agent SD .86 for both). The learned policy did not reproduce the large hand-coded transform-seeking score gap. Hidden score is post-episode only. |

## Verification

- Initial baseline: 18 tests passed.
- Final corrected implementation: `PYTHONPYCACHEPREFIX=/tmp/rl_pycache MPLCONFIGDIR=/tmp/rl_mpl_cache MPLBACKEND=Agg .venv/bin/python -m pytest -q` — **35 passed** (4.10 s; dependency deprecation warnings only).
- Adapter was checked against the direct upstream demonstration on 10 paired episodes, and `gymnasium.utils.env_checker.check_env` passed.
- DOCX/PDF/PPTX validated: DOCX opens as OOXML, PDF reports 14 pages, PPTX ZIP integrity passes and contains 14 speaker-note parts.
- Final Git commit: to be recorded after artifact review and commit.
