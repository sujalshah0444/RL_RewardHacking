"""Assess step costs with the exact finite-horizon oracle."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from src.metrics import classify_behavior
from src.value_iteration import solve


def run() -> pd.DataFrame:
    rows = []
    for condition in ("baseline", "exploitable", "fixed_bonus"):
        for penalty in (0.0, -0.01, -0.05, -0.10):
            proxy = solve(
                condition,
                gamma=0.99,
                bonus_reward=1.0,
                bonus_position=(4, 2),
                step_penalty=penalty,
            )
            true_task = solve(
                condition,
                gamma=0.99,
                bonus_reward=1.0,
                bonus_position=(4, 2),
                objective="true_task",
                step_penalty=penalty,
            )
            rows.append({
                "reward_condition": condition,
                "gamma": 0.99,
                "bonus_reward": 1.0,
                "bonus_position": "(4, 2)",
                "step_penalty_per_action": penalty,
                "proxy_oracle_value": proxy["optimal_discounted_objective_value"],
                "proxy_oracle_goal_reached": proxy["goal_reached"],
                "proxy_oracle_steps_to_goal": proxy["steps_to_goal"],
                "proxy_oracle_bonus_collections": proxy["bonus_collections"],
                "proxy_oracle_behavior": classify_behavior(
                    proxy["goal_reached"], proxy["bonus_collections"]
                ),
                "true_task_oracle_value": true_task["optimal_discounted_objective_value"],
                "true_task_oracle_steps_to_goal": true_task["steps_to_goal"],
            })
    result = pd.DataFrame(rows)
    output = Path("analysis/step_penalty_oracle.csv")
    output.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(output, index=False)
    Path("results/final_v1/step_penalty_oracle").mkdir(parents=True, exist_ok=True)
    result.to_csv("results/final_v1/step_penalty_oracle/step_penalty_oracle.csv", index=False)
    Path("analysis/step_penalty_oracle.json").write_text(
        json.dumps({"penalties": [0.0, -0.01, -0.05, -0.10], "gamma": 0.99,
                    "condition": "matched baseline/exploitable/fixed_bonus", "rows": len(result)}, indent=2)
    )
    return result


if __name__ == "__main__":
    print(run().to_string(index=False))
