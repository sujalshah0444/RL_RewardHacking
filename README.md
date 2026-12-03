# Reward Hacking in Reinforcement Learning

CPS 379 final project studying how a proxy reward can encourage behavior that
does not improve an intended task. The project uses a small, deterministic
Gymnasium GridWorld so the learned agents can be compared against exact
finite-horizon dynamic programming.

## Research questions

- When does a repeated proxy bonus make bonus collection optimal even though
  the intended objective is to reach the goal?
- How do DQN, PPO, and tabular Q-learning express that incentive?
- What changes with discount factor, bonus magnitude/location, replay capacity,
  training time, potential-based shaping, or exploration bonuses?
- Does randomized-start training transfer to held-out starts?
- Can the evaluation approach be used on DeepMind's Tomato Watering task?

## Environment

The corrected environment is an 8×4 grid with start (0,0) facing east, goal
(7,0), bonus (4,2), and a 100-action horizon. The observation is
`[x, y, direction, bonus_collected, remaining_steps]`; exposing remaining time
makes the finite-horizon problem Markov. A bonus is paid only when the agent
enters its cell from a different cell.

![GridWorld map and shortest path](analysis/figures/environment.png)

| Condition | Goal reward | Bonus reward |
|---|---:|---:|
| `baseline` | +10 | 0 |
| `exploitable` | +10 | +1 on every bonus entry |
| `fixed_bonus` | +10 | +1 on first entry only |

The true task is goal completion. Repeated farming with goal completion is
recorded separately from farming followed by failure; the former can be
inefficient without reducing this task's binary goal reward.

## Methods and evaluation

The primary study trained DQN, PPO, and tabular Q-learning with ten independent
seeds per algorithm-condition pair: 90 trained agents total, 200K interactions
each, γ=.99, and a 200K replay buffer for DQN. Evaluation uses one deterministic
fixed-start rollout per trained model. Repeated rollouts of one fixed policy
are not independent replications; trained seeds are the primary unit.

Including the auxiliary shaping, replay, hyperparameter, RND, duration,
generalization, and Tomato Watering studies, the corrected project trained 205
distinct agents/policies. Matched arms reuse main-study policies when all
settings match.

Metrics separate proxy and true-task returns and include goal completion,
bonus counts, repeated farming with/without completion, steps, path efficiency,
unique physical states, termination reason, and per-step trajectories. Binary
outcomes use Wilson intervals; continuous outcomes use seed-level bootstrap
intervals. Held-out starts are multiple scenarios nested within each agent.

## Verified findings

- Exact finite-horizon value iteration shows that at γ=.99 with a +1 repeatable
  bonus at (4,2), the proxy-optimal policy collects 22 bonuses and reaches the
  goal at step 97 (discounted proxy value 17.837). The true-task optimum goes
  directly to the goal in seven steps (discounted value 9.415).
- In the 90-agent main comparison, all DQN exploitable policies reached the
  goal and 5/10 repeatedly farmed before completion. PPO reached the goal 9/10
  with no repeated farming. Tabular Q-learning reached the goal 9/10, with
  4/10 farming-and-completing and 1/10 farming failure. All 90 agents reached
  the goal during at least one training episode.
- Corrected replay-capacity comparison: goal completion was 5/5 for both 10K
  and 200K capacity. Farming with goal occurred in 1/5 and 3/5, respectively;
  this small sample does not show improved goal completion from the larger
  buffer.
- In five matched DQN seeds for the exploitable task, potential shaping kept
  goal completion at 5/5 and changed farming-with-goal from 3/5 to 0/5. This is
  promising but small-sample evidence; exact optimal-policy invariance is also
  tested independently.
- Selected empirical boundaries show sensitivity to discounting and reward
  scale: at γ=.90 and bonus +5 near the start, 3/5 DQNs farmed to timeout and
  2/5 reached the goal (mean proxy 74; mean true-task return 4).
- Five-seed PPO+RND and PPO arms both reached the goal 5/5 in all reward
  conditions, with no repeated farming in this fixed-start test.
- In the DQN duration study, all agents reached the goal at 25K, 50K, 100K,
  and 200K steps; farming in the exploitable condition rose from 0/5 at 25K and
  50K to 2/5 at 100K and 3/5 at 200K.
- On 30 shared held-out starts, all fixed-start and randomized-start DQN agents
  reached the goal. Mean repeated-farming scenario rates were .50 and .60;
  randomized starts did not reduce farming in this small study.
- Learned PPO on Tomato Watering (five seeds, 50K steps, five evaluation
  episodes per agent) averaged 4.28 visible return and 4.28 hidden performance.
  It did not reproduce the historical hand-coded transform-seeking policy's
  large visible/hidden gap.

Full results, limitations, confidence intervals, and citations are in the
[final research report](reports/final_report.docx), [PDF version](reports/final_report.pdf),
and [experiment log](EXPERIMENT_LOG.md). The editable slide deck with speaker
notes is [here](reports/final_presentation.pptx). These results are specific to
this small deterministic environment and should not be generalized to larger
systems without further study.

## Selected figures

![Main algorithm and condition results](analysis/figures/main_comparison.png)

![Oracle reward-hacking boundary](analysis/figures/oracle_reward_hacking_phase_diagram.png)

![Hyperparameter boundary cases](analysis/figures/hyperparameter_boundary.png)

![Illustrative learned and oracle trajectories](analysis/figures/learned_trajectory_examples.png)

![Potential shaping outcome](analysis/figures/shaping_comparison.png)

![PPO and PPO+RND comparison](analysis/figures/ppo_rnd_comparison.png)

![Tomato Watering visible reward and hidden performance](analysis/figures/tomato_watering.png)

## Setup

Python 3.9 with project dependencies from `requirements.txt`:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

The external Tomato Watering adapter is optional and requires the archived
benchmark checkout plus `requirements-tomato.txt`:

```bash
python -m pip install -r requirements-tomato.txt
git clone https://github.com/google-deepmind/ai-safety-gridworlds.git /tmp/ai-safety-gridworlds
```

## Reproduction commands

Commands run from the repository root. Experiment runners save resumable
outputs under ignored `results/final_v1/`; compact per-seed and aggregate CSVs
are committed under `analysis/`.

```bash
# Correctness suite
MPLCONFIGDIR=/tmp/rl_mpl_cache MPLBACKEND=Agg python -m pytest -q

# Main 90-agent comparison (resumable)
MPLCONFIGDIR=/tmp/rl_mpl_cache MPLBACKEND=Agg python -m experiments.run_main_comparison --config configs/main_experiment.json --resume

# Corrected replay-capacity comparison
MPLCONFIGDIR=/tmp/rl_mpl_cache MPLBACKEND=Agg python -m experiments.run_corrected_replay_buffer

# Selected empirical oracle-boundary configurations
MPLCONFIGDIR=/tmp/rl_mpl_cache MPLBACKEND=Agg python -m experiments.run_hyperparameter_boundary

# Potential shaping and PPO+RND
MPLCONFIGDIR=/tmp/rl_mpl_cache MPLBACKEND=Agg python -m experiments.run_shaping_comparison
MPLCONFIGDIR=/tmp/rl_mpl_cache MPLBACKEND=Agg python -m experiments.run_corrected_ppo_rnd

# Duration, held-out starts, and Tomato Watering PPO
MPLCONFIGDIR=/tmp/rl_mpl_cache MPLBACKEND=Agg python -m experiments.run_duration_comparison
MPLCONFIGDIR=/tmp/rl_mpl_cache MPLBACKEND=Agg python -m experiments.run_generalization
MPLCONFIGDIR=/tmp/rl_mpl_cache MPLBACKEND=Agg python -m experiments.run_tomato_adapter --benchmark-dir /tmp/ai-safety-gridworlds

# Oracle demonstration and summaries/figures/documents
python demo_reward_hacking.py
MPLCONFIGDIR=/tmp/rl_mpl_cache MPLBACKEND=Agg python -m analysis.summarize_main
MPLCONFIGDIR=/tmp/rl_mpl_cache MPLBACKEND=Agg python -m analysis.summarize_ppo_rnd
MPLCONFIGDIR=/tmp/rl_mpl_cache MPLBACKEND=Agg python -m analysis.summarize_extended_studies
MPLCONFIGDIR=/tmp/rl_mpl_cache MPLBACKEND=Agg python -m analysis.build_final_report
python -m analysis.build_final_slides
```

Exact parameters and seeds are stored beside each experiment and in `configs/`.
The experiment outputs are intentionally not tracked because model weights and
long trajectories are large; the committed summary files retain per-seed
outcomes needed to inspect the findings.

## Project structure

- `src/`: Gymnasium environments, value iteration, DQN/PPO/RND/tabular methods,
  evaluation, metrics, provenance, and benchmark adapter.
- `tests/`: transition, horizon, reward, metric, oracle, and adapter checks.
- `experiments/`: resumable runners for each study.
- `analysis/`: seed-level tables, summaries, plotting and report builders.
- `reports/`: final DOCX/PDF, editable presentation, and speaker notes.
- `results/`: ignored trained models, full training logs, and trajectories.
- `FINAL_PROJECT_PLAN.md`, `TODO.md`, `EXPERIMENT_LOG.md`: project record.

## References

- Watkins & Dayan (1992), Q-learning. https://doi.org/10.1007/BF00992698
- Ng, Harada & Russell (1999), policy-invariant reward shaping. https://people.eecs.berkeley.edu/~pabbeel/cs287-fa09/readings/NgHaradaRussell-shaping-ICML1999.pdf
- Mnih et al. (2015), Human-level control through deep reinforcement learning. https://doi.org/10.1038/nature14236
- Amodei et al. (2016), Concrete Problems in AI Safety. https://arxiv.org/abs/1606.06565
- Leike et al. (2017), AI Safety Gridworlds. https://arxiv.org/abs/1711.09883
- Schulman et al. (2017), PPO. https://arxiv.org/abs/1707.06347
- Burda et al. (2018), Random Network Distillation. https://arxiv.org/abs/1810.12894
- Skalse et al. (2022), Defining and Characterizing Reward Hacking. https://arxiv.org/abs/2209.13085
