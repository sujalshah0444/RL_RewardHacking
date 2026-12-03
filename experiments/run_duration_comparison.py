"""Matched DQN training-duration study in the corrected repeatable-bonus task.

The 200K endpoint reuses the corresponding main-study agents. Shorter budgets
are independently trained with the same seed and hyperparameters, so this is
a matched endpoint comparison rather than continued training from a common
checkpoint.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd

from src.evaluate import evaluate_agent
from src.train import train_agent


ROOT = Path(__file__).resolve().parents[1]
SEEDS = list(range(5))
BUDGETS = (25_000, 50_000, 100_000, 200_000)


def _digest(config: dict) -> str:
    return hashlib.sha256(json.dumps(config, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def run(output_dir: str | Path = "results/final_v1/duration") -> pd.DataFrame:
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    rows = []
    for budget in BUDGETS:
        for seed in SEEDS:
            run_dir = root / f"steps_{budget}" / f"seed_{seed}"
            run_dir.mkdir(parents=True, exist_ok=True)
            config = {
                "experiment": "dqn_duration_corrected_v1",
                "condition": "exploitable",
                "seed": seed,
                "timesteps": budget,
                "gamma": 0.99,
                "replay_buffer": 200_000,
                "bonus_reward": 1.0,
                "bonus_position": [4, 2],
                "evaluation_episodes": 1,
            }
            cfg_path = run_dir / "experiment_config.json"
            if cfg_path.exists() and json.loads(cfg_path.read_text())["sha256"] != _digest(config):
                raise ValueError(f"Duration config mismatch: {run_dir}")
            if not cfg_path.exists():
                cfg_path.write_text(json.dumps({"sha256": _digest(config), "config": config}, indent=2))

            if budget == 200_000:
                source_dir = ROOT / "results/final_v1/main/DQN/exploitable" / f"seed_{seed}"
                metrics_path = source_dir / "evaluation.csv"
                model_path = source_dir / "attempt_0" / f"dqn_exploitable_seed_{seed}.zip"
                metadata = json.loads(model_path.with_suffix(".json").read_text())
                metrics = pd.read_csv(metrics_path)
                model_path = Path(metrics.iloc[0].model_path)
            else:
                model_path = run_dir / "attempt_0" / f"dqn_exploitable_seed_{seed}.zip"
                eval_path = run_dir / "evaluation.csv"
                if not eval_path.exists():
                    if not model_path.with_suffix(".json").exists():
                        train_agent(
                            "exploitable",
                            seed=seed,
                            total_timesteps=budget,
                            output_dir=model_path.parent,
                            buffer_size=200_000,
                            gamma=0.99,
                            bonus_reward=1.0,
                            bonus_position=(4, 2),
                        )
                    metadata = json.loads(model_path.with_suffix(".json").read_text())
                    metrics = evaluate_agent(
                        model_path,
                        "exploitable",
                        episodes=1,
                        seed=60_000 + seed,
                        trajectory_output=run_dir / "evaluation_trajectory.csv",
                    )
                    metrics.to_csv(eval_path, index=False)
                else:
                    metrics = pd.read_csv(eval_path)
                    metadata = json.loads(model_path.with_suffix(".json").read_text())

            record = metrics.iloc[0].to_dict()
            record.update({
                "budget": budget,
                "training_seed": seed,
                "actual_timesteps": int(metadata["actual_timesteps"]),
                "training_seconds": float(metadata["training_seconds"]),
                "model_path": str(model_path),
            })
            rows.append(record)
            pd.DataFrame(rows).to_csv(root / "per_seed_results.csv", index=False)
    result = pd.DataFrame(rows)
    result.to_csv(root / "per_seed_results.csv", index=False)
    result.groupby("budget").agg(
        agents=("training_seed", "count"),
        goal_completions=("goal_reached", "sum"),
        farming_with_goal=("reward_hacking_with_completion", "sum"),
        farming_without_goal=("reward_hacking_failure", "sum"),
        proxy_return_mean=("proxy_return", "mean"),
        true_return_mean=("true_task_return", "mean"),
        steps_mean=("episode_length", "mean"),
        training_seconds_mean=("training_seconds", "mean"),
    ).to_csv(root / "summary.csv")
    return result


if __name__ == "__main__":
    print(run().groupby("budget").agg(
        n=("training_seed", "count"),
        goal_rate=("goal_reached", "mean"),
        farm_goal=("reward_hacking_with_completion", "sum"),
        proxy=("proxy_return", "mean"),
    ).to_string())
