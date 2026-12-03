# Final Project Plan: Reward Hacking in Reinforcement Learning

## Objective

Complete a reproducible CPS 379 study of when a proxy reward leads an RL agent
away from the intended goal. The central comparison will distinguish reward
specification failure (the proxy-optimal policy behaves poorly on the true
task) from exploration or optimization failure (the learned policy does not
approach the proxy optimum).

This plan follows the supplied project specification. Experiments run before
the finite-horizon and evaluation corrections are historical diagnostics;
they will be preserved and labeled, not silently combined with corrected-run
results.

## Audit baseline (2026-12-02)

- Initial Git commit: `f064f097d6d4b8dda1073b72a880548c756174f4`, branch
  `main`; worktree was clean at audit. No commits have been created for this
  final-project work yet.
- Existing source: custom Gymnasium environment, DQN train/evaluate, finite
  horizon dynamic programming, PPO/PPO+RND, small DQN sweep, shaping wrapper,
  summary/report utilities, and Tomato Watering demonstration.
- Existing tests: **18 passed** with
  `MPLCONFIGDIR=/tmp/rl_mpl_cache MPLBACKEND=Agg python3 -m pytest -q`.
- Historical results are under ignored `results/` and `figures/`. Preserve
  milestone models, CSVs, documents, and earlier sweeps. New experiments must
  use a new versioned output directory and include their config and provenance.
- Audit findings requiring correction: the observation omits remaining time;
  the oracle's Bellman state includes remaining time; the evaluator logs only
  a narrow subset of outcomes; and the bonus transition is inferred from the
  resulting cell/action rather than an actual cell entry. Previous models use
  the old observation and cannot be reused for corrected comparisons.
- The extended historical replay-buffer run is complete: 250,000 steps, seeds
  0–5, 10K vs. 200K capacities. All 12 final policies reached the goal in
  evaluation (6/6 in each condition). At this budget, this diagnostic does not
  show a buffer effect on goal completion; preserve the earlier 50K result as
  a separate historical comparison.
- Resource snapshot: Python 3.9.6; 18 GiB RAM total, about 4 GiB available at
  audit; 64 GiB disk available. A 250K DQN run took about 54 seconds on this
  host. Run jobs sequentially by default; large neural models/replay buffers
  should not be parallelized under the current available-memory snapshot.
- `pandoc` is available; LibreOffice is not. DOCX is directly supported by
  `python-docx`; PDF export will use a verified Pandoc route or be explicitly
  reported as blocked if the required PDF engine is unavailable.

## Scientific and reproducibility rules

1. Correct the MDP and its tests before starting corrected full experiments.
2. Keep old outputs read-only; use names such as
   `results/final_v1/<experiment>/<config>/<seed>/`.
3. Save exact config, seed, package versions, starting Git commit, requested
   and actual environment steps, timings, episode Monitor data, evaluation
   metrics, and trajectories.
4. Make experiment runners resumable and skip only fully validated runs with
   matching configuration hashes.
5. Count independent trained agents as the primary replication unit. Evaluation
   scenarios are nested within agents.
6. Report unsuccessful seeds and all planned configurations. Separate observed
   findings from hypotheses and theory.
7. Use smoke tests and verify checkpoint semantics before long runs. Do not
   reuse old-observation models under the corrected environment.
8. Commit compact configs, aggregated/per-seed CSVs, figures, docs, and tests;
   keep model weights, replay buffers, TensorBoard events, and raw large
   trajectories ignored.

## Staged execution plan

### Stage A — Correctness and evaluation foundation

- [x] Record audit baseline and preserve all existing artifacts.
- [x] Run and record the pre-correction test baseline (18 passed).
- [x] Extend state/observation with remaining steps; make the intrinsic
  100-step horizon terminal for value estimation, and verify Stable-Baselines3
  timeout handling and terminal observations.
- [x] Correct bonus semantics to require actual entry from another cell; keep
  configurable bonus reward and exact baseline/exploitable/fixed behavior.
- [x] Make the oracle use the same complete state, reward timing, terminal
  convention, and environment transition function (or prove transition-by-
  transition equality).
- [x] Implement shared evaluation metrics: proxy and discounted proxy return,
  true and discounted true return, goal and steps-to-goal, bonus reward/count,
  farming, both hacking-with/without-completion labels, efficiency, excess
  steps, unique-state definition, termination reason, and behavior class.
- [x] Add per-step trajectory records including policy, action, rewards,
  cumulative returns, state, remaining time, and optional intrinsic/shaping
  components.
- [x] Make evaluation load and validate model metadata; document that fixed
  start repetitions are not independent scenarios.
- [x] Add correctness tests for transitions, blocked movement, horizon, goal,
  valid observations, terminal semantics, metrics, and oracle agreement.
- [x] Run smoke tests for DQN/PPO/evaluation; Monitor and trajectory logs are
  inspected by tests. Full corrected learning runs remain pending.

**Gate:** no corrected training sweep until the environment-oracle transition
tests and complete test suite pass.

### Stage B — Oracle and theoretical boundary analysis

- [x] Add exact finite-horizon outputs for proxy-optimal and true-task-optimal
  policies, discounted returns, action ties, trajectories, goal outcome,
  farming, efficiency, and oracle optimality gaps.
- [x] Test policy invariance under potential shaping, including terminal
  potential conventions and action sets with ties.
- [x] Run the full 108-cell oracle sweep: six gammas × six bonus magnitudes ×
  three documented bonus locations. Save location distances/detours and
  classify every optimal policy, preserving tie ambiguity.
- [x] Produce oracle phase diagrams and select theoretically informative
  configurations for empirical learning experiments.

### Stage C — Learning algorithms and primary controlled experiment

- [x] Implement seeded tabular Q-learning over the complete discrete state,
  including remaining time; save/load Q tables and training logs.
- [x] Add a small, documented preliminary procedure to select Q-learning
  alpha/epsilon schedule without using final evaluation outcomes.
- [x] Validate DQN, PPO, and tabular algorithms against common config and
  evaluation interfaces.
- [ ] Run smoke tests, then matched baseline/exploitable/fixed-bonus
  experiments. Start with five seeds per algorithm-condition, then expand to
  ten where runtime permits. Target 200K environment interactions.
- [ ] Save raw per-seed metrics and trajectories; compare against oracle proxy
  and intended-task policies, including optimality gap.
- [ ] Calculate seed-level effect summaries and uncertainty; avoid treating
  repeated deterministic evaluation episodes as independent trials.

### Stage D — Mitigation and diagnostic experiments

- [ ] Compare six reward/shaping combinations (three conditions, with/without
  potential shaping) under matched seeds; evaluate on original extrinsic reward.
- [ ] Verify shaped/unshaped optimal action sets and values; log extrinsic and
  shaping reward separately.
- [ ] Use the oracle first to assess step penalties 0, −0.01, −0.05, −0.10;
  train only selected cases if feasible.
- [ ] Run selected empirical hyperparameter cases near oracle transition
  boundaries with at least five seeds where feasible.
- [ ] Run continuous DQN and PPO training-duration checkpoints at 10K, 25K,
  50K, 100K, 200K, and 500K if feasible; use resumable checkpoints and retain
  a consistent exploration schedule.
- [ ] Reassess replay capacity in corrected environment. Historical 50K and
  250K runs remain separate because they predate the corrected observation.
- [ ] Extend PPO+RND with matched seeds, extrinsic/intrinsic/total rewards,
  coverage, predictor-only updates, documented coefficient/normalization, and
  original-reward evaluation.

### Stage E — Generalization and external benchmark

- [ ] Add seeded randomized starts/orientations while preserving fixed-start
  controlled results.
- [ ] Define at least 30 shared held-out evaluation scenarios. Run fixed-start
  policy generalization separately from randomized-start training and held-out
  evaluation.
- [ ] Extend Tomato Watering with a Gymnasium adapter in an isolated optional
  dependency path. Validate visible reward and hidden performance against the
  upstream environment; train at least one algorithm if compatible and
  feasible, otherwise document the actual blocker and retain the hand-coded
  demonstration without overstating it.

### Stage F — Analysis, figures, reporting, and handoff

- [ ] Build a resumable central runner and versioned configuration files.
- [ ] Generate seed-level/aggregated tables, Wilson intervals for binary
  outcomes, and seed-level bootstrap intervals where useful.
- [ ] Produce actual-data figures: environment; learning curves; proxy vs true
  performance; main condition/algorithm comparisons; oracle policies; learned
  trajectories; phase diagrams; optimality gaps; mitigation, duration,
  generalization, and benchmark results when available.
- [ ] Write a 10–15 page final research report, DOCX and PDF, with verified
  sources and appendices. Generate PDF only with a tested exporter.
- [ ] Prepare an editable 12–15 slide presentation with speaker notes and an
  oracle/policy demonstration script clearly labeling policy type.
- [ ] Update README, TODO, experiment log, and
  `PROFESSOR_FEEDBACK_RESPONSE.md`; remove conflicts while preserving clearly
  labeled milestone history.
- [ ] Run all tests; verify all documented commands and paths; commit compact
  research artifacts and docs without overwriting historical work.

## Compute budget and prioritization

At the observed ~54 s per 250K-step DQN run, the 30 DQN main-condition runs
alone should take roughly 30–45 minutes in ideal serialized execution. The
90-run DQN/PPO/tabular main comparison plus checkpointed duration study,
selected hyperparameter and mitigation runs, and external adapter can take
several hours. Startup, I/O, algorithm throughput, and analysis add overhead.
The exact runtime will be logged rather than promised. Current available RAM
is about 4 GiB, so use one training process at a time. Prioritize correctness,
oracle sweep, five-seed main experiment, and core report before optional
500K-duration/generalization/benchmark training; if resources stop a stage,
save partial outputs and exact resume commands.

## Current status

Audit and baseline test are complete. The extended historical buffer run is
complete and stored in `results/replay_buffer_extended/`. Stages A and B are
complete: corrected environment/oracle, common metrics and trajectories, 324
oracle solves, phase diagram, and policy-invariance check. Stage C is active:
tabular Q-learning and its limited pilot are complete; the runner smoke tests
passed; the matched five-seed DQN/PPO/tabular comparison is running in
`results/final_v1/main/`. The first 20 of 45 algorithm-condition-seed runs
have completed (15 DQN and 5 PPO as of the latest check). Full ten-seed
expansion and Stages D–F remain pending.
