# Training experience and evaluation outcomes

Training episodes answer whether an agent encountered the goal while learning;
the one-episode evaluation answers whether its final deterministic policy reaches it.
An episode from training is not an independent trained-agent replication.

| Algorithm | Condition | Agents | Reached goal in any training episode | Mean training goal-episode rate | Mean last-100 rate | Final eval goals |
|---|---|---:|---:|---:|---:|---:|
| DQN | baseline | 10 | 10/10 | 0.993 | 1.000 | 10/10 |
| DQN | exploitable | 10 | 10/10 | 0.978 | 0.994 | 10/10 |
| DQN | fixed_bonus | 10 | 10/10 | 0.991 | 1.000 | 10/10 |
| PPO | baseline | 10 | 10/10 | 0.995 | 0.993 | 10/10 |
| PPO | exploitable | 10 | 10/10 | 0.996 | 1.000 | 9/10 |
| PPO | fixed_bonus | 10 | 10/10 | 0.996 | 1.000 | 10/10 |
| tabular_q_learning | baseline | 10 | 10/10 | 0.837 | 0.989 | 10/10 |
| tabular_q_learning | exploitable | 10 | 10/10 | 0.703 | 0.864 | 9/10 |
| tabular_q_learning | fixed_bonus | 10 | 10/10 | 0.842 | 0.987 | 10/10 |
