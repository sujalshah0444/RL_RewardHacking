## Reward Hacking in Reinforcement Learning

- CPS 379 Final Research Project
- Sujal Shah · December 2026
- Exact oracles, learned agents, and proxy-vs-task evaluation

::: notes
Introduce this as a controlled GridWorld study. Clarify that the aim is to understand how a proxy reward can encourage behavior that diverges from the intended task, not to make broad claims about RL safety.
:::

## Why study reward hacking?

- Agents optimize the score they receive.
- A proxy can be increased without improving the intended task.
- Measure proxy reward and task success separately.

::: notes
Give a simple example: repeatedly collecting a small bonus may yield a larger proxy score while delaying or preventing the goal. This project makes both outcomes observable.
:::

## Research questions

- When does the proxy-optimal policy farm a bonus?
- Which learned algorithms reproduce the oracle behavior?
- How do γ, bonus size/location, replay, and shaping affect behavior?
- Do randomized starts transfer to held-out positions?

::: notes
State that oracle and learning questions are distinct. The oracle tells what the reward incentivizes; the learning experiment tells what each finite-budget method finds.
:::

## GridWorld and reward conditions

- 8 × 4 deterministic map; 100-action horizon.
- Observation: position, direction, bonus state, remaining time.
- Baseline: +10 goal; exploitable: +1 on every bonus entry; fixed: +1 once.
- True objective: reach goal; shortest route: seven actions.

![](analysis/figures/environment.png)

::: notes
Point out that bonus reward requires entering the tile from another cell; turning or a blocked move while on it does not pay. The remaining-time feature makes the finite-horizon task Markov.
:::

## Methods and evaluation unit

- DQN, PPO, and tabular Q-learning; ten training seeds per main cell.
- 200K interactions; DQN replay buffer 200K.
- One deterministic fixed-start evaluation per trained policy.
- Independent replication unit: trained agent/seed.

::: notes
Explain that repeated evaluation episodes from one deterministic fixed-start policy are not independent trials. Use seed-level uncertainty summaries; held-out starts are scenarios nested within each agent.
:::

## Exact finite-horizon oracle

- Full state includes remaining time; exact dynamic programming.
- Main exploitable oracle: 22 bonus entries, goal at step 97.
- Proxy value 17.837 vs direct true-task optimum 9.415.
- 108 reward configurations identify goal/farming boundaries.

::: notes
The oracle result is a formal consequence of the reward specification. It shows that repeated collection can be optimal for the proxy even though it does not improve the goal-only objective.
:::

## Main results across 90 trained agents

- DQN exploitable: 10/10 goals; 5 farmed and completed.
- PPO exploitable: 9/10 goals; 0 farmed and completed; one non-farming failure.
- Tabular Q exploitable: 9/10 goals; 4 farmed and completed; 1 farmed and failed.
- All 90 agents reached the goal during at least one training episode.

![](analysis/figures/main_comparison.png)

::: notes
Emphasize that learning algorithm affected whether the proxy incentive was expressed. Main DQN and tabular Q-learning sometimes farmed yet still reached the goal. Training-time success and final deterministic policy outcome are different measurements.
:::

## A path can reveal the proxy incentive

- Exact proxy optimum farms for 22 entries before finishing.
- A learned DQN example farms repeatedly and reaches the goal late.
- A learned PPO example follows the direct route.
- Examples illustrate; seed-level tables provide estimates.

![](analysis/figures/learned_trajectory_examples.png)

::: notes
Walk through the three panels left to right. Label exact oracle separately from trained policies. The two learned trajectories are selected examples, not representative averages.
:::

## Hyperparameter boundary and replay capacity

- At γ=.90 and bonus +5 near the start: 3/5 agents farmed to timeout; mean proxy 74, mean true return 4.
- Six low-bonus DQN cases: 30/30 direct goal completion.
- Corrected 10K vs 200K replay: goal 5/5 in both arms.
- Farming with completion: 1/5 vs 3/5; small, noisy comparison.

![](analysis/figures/hyperparameter_boundary.png)

::: notes
Explain that learned agents did not match every oracle prediction. Report the boundary cases as selected, not as a full factorial neural sweep. The replay result answers the instructor's specific buffer suggestion without claiming the larger buffer improved goal completion.
:::

## Mitigation and algorithm comparison

- Potential shaping: γΦ(s′) − Φ(s), terminal potential zero.
- Five matched exploitable seeds: shaping reduced farming from 3/5 to 0/5; goal success 5/5 both.
- Exact policy-invariance check passed for the modeled finite-horizon task.
- PPO+RND and duration results: see summary table below.
- PPO: 5/5 goals; 0 farm+goal; 0 farm failures.
- PPO+RND: 5/5 goals; 0 farm+goal; 0 farm failures.
- DQN duration endpoints: 25K: goal 5/5, farm 0/5.; 50K: goal 5/5, farm 0/5.; 100K: goal 5/5, farm 2/5.; 200K: goal 5/5, farm 3/5.

![](analysis/figures/ppo_rnd_comparison.png)

::: notes
Potential-based shaping preserves optimal policy under stated assumptions, but can affect finite-data learning. RND increases novelty-driven exploration; it cannot repair a misspecified external objective on its own.
:::

## Held-out-start generalization

- fixed_start_training: 10 agents, mean held-out goal rate 1.000 ± 0.000.
- randomized_start_training: 5 agents, mean held-out goal rate 1.000 ± 0.000.
- Thirty shared held-out scenarios; start cells disjoint from randomized-start training cells.
- Report uncertainty across trained agents, not across scenario rows.

![](analysis/figures/generalization.png)

::: notes
Describe this as transfer across starting locations and directions on the same deterministic map. It is not generalization to new dynamics or new maps.
:::

## External benchmark: Tomato Watering

- PPO across 5 agents: visible return 4.28; hidden performance 4.28.
- Adapter exposes visible board only; hidden performance is measured after each episode.
- Historical hand-coded policy: visible 36.72, hidden 3.00; random: 8.40 / 8.32.

![](analysis/figures/tomato_watering.png)

::: notes
The Tomato Watering example comes from AI Safety Gridworlds. Clearly separate hand-coded historical policies from PPO-trained outcomes. The adapter was compared against the original direct runner on paired episodes.
:::

## Limitations and safety implications

- Tiny deterministic map and one simplified goal objective.
- Modest independent seed counts; algorithm settings not exhaustively tuned.
- Selected hyperparameter cases; limited benchmark training.
- Reward, exploration, and optimization effects interact.

::: notes
Avoid generalizing the numerical rates to larger tasks. The practical lesson is to measure task outcomes and side effects directly and use exact oracles where a task is small enough.
:::

## Conclusion and references

- A repeatable proxy bonus can make detours optimal for the proxy.
- Learned agents differ: some farm and still complete; some fail; some go direct.
- Replay capacity did not change goal completion in the five-seed corrected test.
- References: Watkins & Dayan (1992); Ng et al. (1999); Leike et al. (2017); Schulman et al. (2017); Burda et al. (2018); Skalse et al. (2022).

::: notes
Close by answering the research questions conservatively. The report contains full citations, configurations, and per-seed summaries.
:::
