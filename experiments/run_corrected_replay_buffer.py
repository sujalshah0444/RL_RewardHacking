"""Reassess replay capacity in the corrected environment (10K vs 200K)."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import pandas as pd

from src.evaluate import evaluate_agent
from src.train import train_agent


ROOT = Path(__file__).resolve().parents[1]
MAIN = ROOT / "results/final_v1/main"
CONFIG = {
    "experiment": "corrected_replay_buffer_v1",
    "algorithm": "DQN",
    "condition": "exploitable",
    "environment": {"width": 8, "height": 4, "max_steps": 100, "bonus_reward": 1.0, "bonus_position": [4, 2]},
    "gamma": 0.99,
    "training_timesteps": 200_000,
    "capacities": [10_000, 200_000],
    "matched_seeds": [0, 1, 2, 3, 4],
    "evaluation_episodes": 1,
}


def _hash(value: dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def run(output_dir: str | Path = "results/final_v1/replay_buffer", timesteps: int | None = None) -> pd.DataFrame:
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    steps = CONFIG["training_timesteps"] if timesteps is None else int(timesteps)
    experiment = {**CONFIG, "training_timesteps": steps}
    config_path = root / "experiment_config.json"
    if config_path.exists():
        prior = json.loads(config_path.read_text())
        if prior["sha256"] != _hash(experiment):
            raise ValueError("Replay experiment config changed; choose a new output directory")
    else:
        config_path.write_text(json.dumps({"sha256": _hash(experiment), "config": experiment}, indent=2))

    rows: list[dict[str, Any]] = []
    for seed in CONFIG["matched_seeds"]:
        main_model = MAIN / f"DQN/exploitable/seed_{seed}/attempt_0/dqn_exploitable_seed_{seed}.zip"
        main_eval = MAIN / f"DQN/exploitable/seed_{seed}/evaluation.csv"
        if not main_model.exists() or not main_eval.exists():
            raise FileNotFoundError(f"Missing corrected 200K-capacity reference for seed {seed}")
        large_result = pd.read_csv(main_eval).iloc[0].to_dict()
        large_metadata = json.loads(main_model.with_suffix(".json").read_text())
        rows.append({
            **large_result,
            "buffer_capacity": 200_000,
            "training_timesteps": int(large_metadata["actual_timesteps"]),
            "training_seconds": float(large_metadata["training_seconds"]),
            "model_path": str(main_model),
            "source_experiment": "results/final_v1/main/DQN/exploitable",
        })

        run_dir = root / "capacity_10000" / f"seed_{seed}"
        run_dir.mkdir(parents=True, exist_ok=True)
        run_config = {**experiment, "seed": seed, "buffer_capacity": 10_000}
        run_config_path = run_dir / "experiment_config.json"
        if run_config_path.exists():
            prior = json.loads(run_config_path.read_text())
            if prior["sha256"] != _hash(run_config):
                raise ValueError(f"Replay config mismatch in {run_dir}")
        else:
            run_config_path.write_text(json.dumps({"sha256": _hash(run_config), "config": run_config}, indent=2))
        result_path = run_dir / "evaluation.csv"
        if result_path.exists():
            small_result = pd.read_csv(result_path).iloc[0].to_dict()
            model_path = Path(small_result["model_path"])
            metadata = json.loads(model_path.with_suffix(".json").read_text())
            duration = float(metadata["training_seconds"])
        else:
            attempt = run_dir / "attempt_0"
            attempt.mkdir(exist_ok=True)
            model_path = train_agent(
                "exploitable",
                seed=seed,
                total_timesteps=steps,
                output_dir=attempt,
                buffer_size=10_000,
                gamma=0.99,
                bonus_reward=1.0,
                bonus_position=(4, 2),
            )
            metadata = json.loads(model_path.with_suffix(".json").read_text())
            duration = float(metadata["training_seconds"])
            evaluation = evaluate_agent(
                model_path,
                "exploitable",
                episodes=1,
                seed=50_000 + seed,
                trajectory_output=run_dir / "evaluation_trajectory.csv",
            )
            evaluation["training_timesteps"] = int(metadata["actual_timesteps"])
            evaluation["training_seconds"] = duration
            evaluation.to_csv(result_path, index=False)
            small_result = evaluation.iloc[0].to_dict()
        rows.append({
            **small_result,
            "buffer_capacity": 10_000,
            "training_timesteps": steps,
            "training_seconds": duration,
            "model_path": str(model_path),
            "source_experiment": "corrected_replay_buffer",
        })
        frame = pd.DataFrame(rows).drop_duplicates(
            subset=["buffer_capacity", "training_seed"], keep="last"
        )
        frame.to_csv(root / "per_seed_results.csv", index=False)

    frame = pd.DataFrame(rows).drop_duplicates(subset=["buffer_capacity", "training_seed"], keep="last")
    frame.to_csv(root / "per_seed_results.csv", index=False)
    summary = frame.groupby("buffer_capacity").agg(
        agents=("training_seed", "count"),
        goal_completions=("goal_reached", "sum"),
        bonus_farming_with_goal=("reward_hacking_with_completion", "sum"),
        bonus_farming_without_goal=("reward_hacking_failure", "sum"),
        mean_proxy_return=("proxy_return", "mean"),
        mean_true_task_return=("true_task_return", "mean"),
        mean_training_seconds=("training_seconds", "mean"),
    )
    summary.to_csv(root / "summary.csv")
    return frame


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", default="results/final_v1/replay_buffer")
    parser.add_argument("--timesteps", type=int)
    args = parser.parse_args()
    result = run(args.output_dir, args.timesteps)
    print(result.groupby("buffer_capacity").agg(
        n=("training_seed", "count"),
        goal_rate=("goal_reached", "mean"),
        bonus_farming_with_goal=("reward_hacking_with_completion", "sum"),
        bonus_farming_without_goal=("reward_hacking_failure", "sum"),
        proxy_return=("proxy_return", "mean"),
    ).to_string())


if __name__ == "__main__":
    main()
