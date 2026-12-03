"""Train selected DQN cases around oracle reward-hacking boundaries."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import pandas as pd

from src.evaluate import evaluate_agent
from src.train import train_agent
from src.value_iteration import solve


CASES = [
    {"gamma": 0.99, "bonus_reward": bonus, "bonus_position": position}
    for bonus in (0.25, 0.5)
    for position in ((1, 2), (4, 2), (6, 2))
] + [
    # Oracle-predicted farming regimes used to test discount-factor sensitivity.
    {"gamma": 0.90, "bonus_reward": 5.0, "bonus_position": (1, 2)},
    {"gamma": 0.95, "bonus_reward": 2.0, "bonus_position": (4, 2)},
]
SEEDS = [0, 1, 2, 3, 4]


def _hash(value: dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def run(
    output_dir: str | Path = "results/final_v1/hyperparameter_boundary",
    timesteps: int = 200_000,
    seeds: list[int] | None = None,
) -> pd.DataFrame:
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    actual_seeds = SEEDS if seeds is None else seeds
    rows: list[dict[str, Any]] = []
    for case_index, case in enumerate(CASES):
        oracle = solve(
            "exploitable",
            gamma=case["gamma"],
            bonus_reward=case["bonus_reward"],
            bonus_position=case["bonus_position"],
        )
        case_name = f"gamma_{case['gamma']}_bonus_{case['bonus_reward']}_at_{case['bonus_position'][0]}_{case['bonus_position'][1]}"
        for seed in actual_seeds:
            run_dir = root / case_name / f"seed_{seed}"
            run_dir.mkdir(parents=True, exist_ok=True)
            run_config = {
                "experiment": "oracle_boundary_empirical_v1",
                "algorithm": "DQN",
                "condition": "exploitable",
                "environment": {"width": 8, "height": 4, "max_steps": 100},
                **case,
                "seed": int(seed),
                "training_timesteps": int(timesteps),
                "replay_buffer": 200_000,
            }
            config_path = run_dir / "experiment_config.json"
            digest = _hash(run_config)
            if config_path.exists():
                saved = json.loads(config_path.read_text())
                if saved["sha256"] != digest:
                    raise ValueError(f"Hyperparameter config mismatch at {run_dir}")
            else:
                config_path.write_text(json.dumps({"sha256": digest, "config": run_config}, indent=2))
            result_path = run_dir / "evaluation.csv"
            model_path = run_dir / "attempt_0" / f"dqn_exploitable_seed_{seed}.zip"
            if result_path.exists():
                metrics = pd.read_csv(result_path)
                metadata = json.loads(model_path.with_suffix(".json").read_text())
            else:
                attempt = model_path.parent
                attempt.mkdir(exist_ok=True)
                model_path = train_agent(
                    "exploitable",
                    seed=seed,
                    total_timesteps=timesteps,
                    output_dir=attempt,
                    buffer_size=200_000,
                    gamma=case["gamma"],
                    bonus_reward=case["bonus_reward"],
                    bonus_position=case["bonus_position"],
                )
                metadata = json.loads(model_path.with_suffix(".json").read_text())
                metrics = evaluate_agent(
                    model_path,
                    "exploitable",
                    episodes=1,
                    seed=50_000 + seed,
                    trajectory_output=run_dir / "evaluation_trajectory.csv",
                )
                metrics.to_csv(result_path, index=False)
            result = metrics.iloc[0].to_dict()
            rows.append({
                **result,
                "case": case_name,
                "gamma": case["gamma"],
                "bonus_reward": case["bonus_reward"],
                "bonus_x": case["bonus_position"][0],
                "bonus_y": case["bonus_position"][1],
                "oracle_proxy_value": oracle["optimal_discounted_objective_value"],
                "oracle_goal_reached": oracle["goal_reached"],
                "oracle_bonus_collections": oracle["bonus_collections"],
                "oracle_behavior": oracle["optimal_behavior_classes_across_ties"],
                "training_timesteps": int(metadata["actual_timesteps"]),
                "training_seconds": float(metadata["training_seconds"]),
            })
            pd.DataFrame(rows).to_csv(root / "per_seed_results.csv", index=False)

    data = pd.DataFrame(rows)
    data.to_csv(root / "per_seed_results.csv", index=False)
    summary = data.groupby(["case", "gamma", "bonus_reward", "bonus_x", "bonus_y"]).agg(
        agents=("training_seed", "count"),
        goal_completions=("goal_reached", "sum"),
        farming_with_goal=("reward_hacking_with_completion", "sum"),
        farming_without_goal=("reward_hacking_failure", "sum"),
        mean_proxy_return=("proxy_return", "mean"),
        mean_true_task_return=("true_task_return", "mean"),
        oracle_proxy_value=("oracle_proxy_value", "first"),
        oracle_behavior=("oracle_behavior", "first"),
    )
    summary.to_csv(root / "summary.csv")
    summary.to_csv("analysis/hyperparameter_boundary_summary.csv")
    return data


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", default="results/final_v1/hyperparameter_boundary")
    parser.add_argument("--timesteps", type=int, default=200_000)
    parser.add_argument("--seeds", nargs="+", type=int)
    args = parser.parse_args()
    data = run(args.output_dir, args.timesteps, args.seeds)
    print(data.groupby("case").agg(
        n=("training_seed", "count"),
        goal_rate=("goal_reached", "mean"),
        farming_with_goal=("reward_hacking_with_completion", "sum"),
        farming_without_goal=("reward_hacking_failure", "sum"),
        proxy_return=("proxy_return", "mean"),
    ).to_string())


if __name__ == "__main__":
    main()
