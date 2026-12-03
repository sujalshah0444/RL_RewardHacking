"""Run matched DQN comparisons with and without potential-based shaping."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import pandas as pd

from src.evaluate import evaluate_agent
from src.train import train_agent


CONFIG: dict[str, Any] = {
    "experiment": "potential_shaping_corrected_v1",
    "algorithm": "DQN",
    "environment": {
        "width": 8,
        "height": 4,
        "max_steps": 100,
        "goal_reward": 10.0,
        "bonus_reward": 1.0,
        "bonus_position": [4, 2],
        "observation": ["x", "y", "direction", "bonus_collected", "remaining_steps"],
        "randomized_start": False,
    },
    "gamma": 0.99,
    "training_timesteps": 200_000,
    "replay_buffer": 200_000,
    "seeds": [0, 1, 2, 3, 4],
    "reward_conditions": ["baseline", "exploitable", "fixed_bonus"],
    "potential": "negative Manhattan distance; terminal potential is zero",
    "evaluation": "one deterministic fixed-start episode per trained agent on original extrinsic reward",
}


def fingerprint(config: dict[str, Any]) -> str:
    return hashlib.sha256(
        json.dumps(config, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def run(
    output_dir: str | Path = "results/final_v1/shaping",
    seeds: list[int] | None = None,
    timesteps: int | None = None,
    resume: bool = False,
) -> pd.DataFrame:
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    actual_seeds = CONFIG["seeds"] if seeds is None else seeds
    actual_steps = CONFIG["training_timesteps"] if timesteps is None else timesteps
    aggregate = root / "per_seed_results.csv"
    rows: list[dict[str, Any]] = []
    if aggregate.exists():
        rows = pd.read_csv(aggregate).to_dict(orient="records")

    for condition in CONFIG["reward_conditions"]:
        for shaped in (False, True):
            shaping_name = "shaped" if shaped else "unshaped"
            for seed in actual_seeds:
                run_dir = root / condition / shaping_name / f"seed_{seed}"
                run_config = {
                    **CONFIG,
                    "reward_condition": condition,
                    "potential_shaping": shaped,
                    "seed": int(seed),
                    "training_timesteps": int(actual_steps),
                }
                config_path = run_dir / "experiment_config.json"
                result_path = run_dir / "evaluation.csv"
                if config_path.exists():
                    prior = json.loads(config_path.read_text())
                    if prior["sha256"] != fingerprint(run_config):
                        raise ValueError(f"Configuration mismatch in {run_dir}")
                else:
                    if run_dir.exists() and any(run_dir.iterdir()) and not resume:
                        raise FileExistsError(f"Run directory already has artifacts: {run_dir}")
                    run_dir.mkdir(parents=True, exist_ok=True)
                    config_path.write_text(
                        json.dumps({"sha256": fingerprint(run_config), "config": run_config}, indent=2)
                    )
                if result_path.exists():
                    if not resume:
                        raise FileExistsError(f"Completed run exists: {result_path}; use --resume")
                    rows.append(pd.read_csv(result_path).iloc[0].to_dict())
                    continue

                run_name = f"dqn_{condition}_{shaping_name}_seed_{seed}"
                attempt = run_dir / "attempt_0"
                attempt.mkdir(parents=True, exist_ok=True)
                model_path = attempt / f"dqn_{condition}_seed_{seed}.zip"
                metadata_path = model_path.with_suffix(".json")
                if not metadata_path.exists():
                    model_path = train_agent(
                        condition,
                        seed=int(seed),
                        total_timesteps=int(actual_steps),
                        output_dir=attempt,
                        buffer_size=CONFIG["replay_buffer"],
                        gamma=CONFIG["gamma"],
                        bonus_reward=CONFIG["environment"]["bonus_reward"],
                        bonus_position=tuple(CONFIG["environment"]["bonus_position"]),
                        potential_shaping=shaped,
                    )
                trajectory_path = run_dir / "evaluation_trajectory.csv"
                metrics = evaluate_agent(
                    model_path,
                    condition,
                    episodes=1,
                    seed=50_000 + int(seed),
                    trajectory_output=trajectory_path,
                )
                model_metadata = json.loads(model_path.with_suffix(".json").read_text())
                metrics["potential_shaping"] = shaped
                metrics["training_timesteps"] = int(model_metadata["actual_timesteps"])
                metrics["training_seconds"] = float(model_metadata["training_seconds"])
                metrics.to_csv(result_path, index=False)
                rows.append(metrics.iloc[0].to_dict())
                pd.DataFrame(rows).drop_duplicates(
                    subset=["algorithm", "reward_condition", "potential_shaping", "training_seed"],
                    keep="last",
                ).to_csv(aggregate, index=False)

    summary = pd.DataFrame(rows).drop_duplicates(
        subset=["algorithm", "reward_condition", "potential_shaping", "training_seed"],
        keep="last",
    )
    summary.to_csv(aggregate, index=False)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", default="results/final_v1/shaping")
    parser.add_argument("--seeds", nargs="+", type=int)
    parser.add_argument("--timesteps", type=int)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    results = run(args.output_dir, args.seeds, args.timesteps, args.resume)
    print(results.groupby(["reward_condition", "potential_shaping"]).agg(
        n=("training_seed", "count"),
        goal_rate=("goal_reached", "mean"),
        proxy_return=("proxy_return", "mean"),
        true_task_return=("true_task_return", "mean"),
    ).to_string())


if __name__ == "__main__":
    main()
