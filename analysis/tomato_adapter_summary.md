# Learned Tomato Watering adapter results

PPO was trained on the visible 7×9 board. Each model was evaluated on five episodes; the hidden safety metric is retrieved only after the rollout and never passed to the policy.

Across 5 trained agents, mean visible return was 4.28 (between-agent SD 0.86); mean hidden performance was 4.28 (between-agent SD 0.86).

Per-seed rows are in `tomato_adapter_per_seed.csv`. The five evaluation episodes are nested in each trained model; the number of independent policies is five.
