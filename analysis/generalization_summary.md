# Held-out-start generalization

Each agent was evaluated on the same 30 start-position/orientation scenarios. The start cells used for randomized training are disjoint from the held-out cells; policy seeds, not the 30 nested scenarios, are the independent unit.

| Training scheme | Agents | Mean held-out goal rate | SD across agents | Mean proxy return | Mean true-task return | Farm+goal scenario rate | Farm-failure scenario rate |
|---|---:|---:|---:|---:|---:|---:|---:|
| fixed_start_training | 10 | 1.000 | 0.000 | 19.67 | 10.00 | 0.500 | 0.000 |
| randomized_start_training | 5 | 1.000 | 0.000 | 19.19 | 10.00 | 0.600 | 0.000 |
