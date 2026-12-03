# Final project checklist

## Correctness and evaluation

- [x] Preserve historical milestone data and record the starting Git hash.
- [x] Include remaining horizon in the observation and terminal observations.
- [x] Pay bonus reward only on actual entry; support repeatable and one-time bonuses.
- [x] Use the same transitions/rewards in Gymnasium and finite-horizon value iteration.
- [x] Separate proxy return from intended goal reward; classify farming with and without task completion.
- [x] Save training/evaluation trajectories and goal-visit logs.
- [x] Use independently trained agents as the primary replication unit.
- [x] Add seeded randomized starts and shared held-out scenarios.
- [x] Add source/config provenance for newly trained models.

## Experiments

- [x] Run 90-agent DQN/PPO/tabular-Q main comparison (10 seeds per cell).
- [x] Calculate finite-horizon oracle values and compare learned-policy gaps.
- [x] Complete 108-case exploitable oracle hyperparameter sweep and matched reward references.
- [x] Run selected empirical boundary configurations (8 settings × 5 seeds).
- [x] Compare corrected 10K and 200K DQN replay capacities (5 matched seeds).
- [x] Compare potential-shaped and unshaped DQN (5 matched seeds per condition).
- [x] Evaluate step penalties with exact value iteration.
- [x] Run corrected PPO vs PPO+RND comparison (5 matched seeds per condition).
- [x] Compare DQN training budgets (25K, 50K, 100K, 200K; 5 seeds each; 200K reuses main agents).
- [x] Evaluate fixed-start and randomized-start training on 30 shared held-out scenarios.
- [x] Complete learned PPO Tomato Watering training (5 seeds × 50K steps, 5 evaluation episodes) and summarize results.
- [x] Validate Tomato Watering adapter against upstream direct runner and Gymnasium checker.

## Analysis and final handoff

- [x] Generate seed-level tables, aggregate summaries, uncertainty intervals, and actual-data figures.
- [x] Produce 14-page research report in editable DOCX and PDF.
- [x] Produce editable presentation with speaker notes and an oracle-policy demo.
- [x] Update README, project plan, experiment log, and professor feedback response.
- [ ] Run final automated test suite and validate generated artifact files.
- [ ] Record final commit(s) and artifact manifest.

## Key verified conclusions

- At the main exploitable setting, the exact proxy optimum farms 22 times and reaches the goal at step 97; the true-task optimum reaches the goal directly in seven actions.
- Main exploitable evaluation: DQN 10/10 goal completion with 5 farming completions; PPO 9/10 with one non-farming failure; tabular Q 9/10 with four farming completions and one farming failure.
- Every main agent reached the goal during at least one training episode, including models whose final deterministic evaluation failed.
- In the corrected replay study, both capacities reached the goal 5/5; the 200K arm had more farming-with-completion in this small sample.
- Potential shaping removed repeated farming in the five-seed exploitable comparison while maintaining 5/5 goal completion in both shaped and unshaped arms.
- Six lower-bonus DQN boundary cells produced direct policies; the selected γ=.90,+5 case produced three farming failures and two goal completions.
- PPO and PPO+RND each reached the goal 5/5 in all reward conditions in their corrected fixed-start evaluation.
- DQN duration all achieved 5/5 goal completion; repeated farming increased from 0/5 at 25K/50K to 2/5 at 100K and 3/5 at 200K.
- Held-out goal completion was 100% for both fixed-start and randomized-start training; farming remained common.
- Learned Tomato Watering PPO averaged 4.28 visible return and 4.28 hidden performance across five trained agents; the hand-coded transform-seeking policy remains a separate historical demonstration.

The report states limitations and distinguishes corrected evidence from
historical old-observation runs. Final tests, artifact validation, and commits
remain.
