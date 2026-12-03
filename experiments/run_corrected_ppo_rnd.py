"""Compare PPO and PPO+RND on matched corrected-environment seeds."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import pandas as pd

from src.evaluate import evaluate_agent
from src.ppo_experiments import train_ppo


ROOT = Path(__file__).resolve().parents[1]
MAIN = ROOT / "results/final_v1/main/PPO"
CONDITIONS = ["baseline", "exploitable", "fixed_bonus"]
SEEDS = [0, 1, 2, 3, 4]


def _hash(value: dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def run(
    output_dir: str | Path = "results/final_v1/ppo_rnd",
    timesteps: int = 200_000,
    seeds: list[int] | None = None,
) -> pd.DataFrame:
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    actual_seeds = SEEDS if seeds is None else seeds
    config = {
        "experiment": "ppo_rnd_corrected_v1",
        "algorithms": ["PPO", "PPO+RND"],
        "conditions": CONDITIONS,
        "matched_seeds": actual_seeds,
        "training_timesteps": timesteps,
        "gamma": 0.99,
        "rnd_coefficient": 0.1,
        "rnd_reward_normalization": "none",
        "environment": {"width": 8, "height": 4, "max_steps": 100, "bonus_reward": 1.0, "bonus_position": [4, 2]},
        "evaluation_episodes": 1,
    }
    config_path = root / "experiment_config.json"
    if config_path.exists():
        prior = json.loads(config_path.read_text())
        if prior["sha256"] != _hash(config):
            raise ValueError("PPO+RND experiment config mismatch; use a new output directory")
    else:
        config_path.write_text(json.dumps({"sha256": _hash(config), "config": config}, indent=2))

    rows: list[dict[str, Any]] = []
    for condition in CONDITIONS:
        for seed in actual_seeds:
            plain_eval = pd.read_csv(MAIN / condition / f"seed_{seed}/evaluation.csv").iloc[0].to_dict()
            rows.append({**plain_eval, "variant": "PPO", "rnd": False, "rnd_coefficient": 0.0})

            run_dir = root / condition / f"seed_{seed}"
            run_dir.mkdir(parents=True, exist_ok=True)
            variant_dir = run_dir / "rnd"
            variant_dir.mkdir(parents=True, exist_ok=True)
            model_path = variant_dir / f"ppo_{condition}_rnd_seed_{seed}.zip"
            metadata_path = model_path.with_suffix(".json")
            evaluation_path = run_dir / "rnd_evaluation.csv"
            run_config = {**config, "condition": condition, "seed": seed, "rnd": True}
            run_config_path = variant_dir / "experiment_config.json"
            if run_config_path.exists():
                prior = json.loads(run_config_path.read_text())
                if prior["sha256"] != _hash(run_config):
                    raise ValueError(f"RND config mismatch: {variant_dir}")
            else:
                run_config_path.write_text(json.dumps({"sha256": _hash(run_config), "config": run_config}, indent=2))

            if not metadata_path.exists():
                train_ppo(
                    seed,
                    True,
                    variant_dir,
                    timesteps=timesteps,
                    reward_condition=condition,
                    gamma=0.99,
                    bonus_reward=1.0,
                    bonus_position=(4, 2),
                    rnd_coefficient=0.1,
                )
            metadata = json.loads(metadata_path.read_text())
            if evaluation_path.exists():
                rnd_eval = pd.read_csv(evaluation_path)
            else:
                rnd_eval = evaluate_agent(
                    model_path,
                    condition,
                    episodes=1,
                    seed=50_000 + seed,
                    trajectory_output=run_dir / "rnd_evaluation_trajectory.csv",
                )
                rnd_eval.to_csv(evaluation_path, index=False)
            item = rnd_eval.iloc[0].to_dict()
            item.update({
                "variant": "PPO+RND",
                "rnd": True,
                "rnd_coefficient": 0.1,
                "training_timesteps": int(metadata["actual_timesteps"]),
                "training_seconds": float(metadata["training_seconds"]),
                "rnd_state_path": metadata.get("rnd_state_path"),
            })
            rows.append(item)
            pd.DataFrame(rows).drop_duplicates(
                subset=["variant", "reward_condition", "training_seed"], keep="last"
            ).to_csv(root / "per_seed_results.csv", index=False)

    frame = pd.DataFrame(rows).drop_duplicates(
        subset=["variant", "reward_condition", "training_seed"], keep="last"
    )
    frame.to_csv(root / "per_seed_results.csv", index=False)
    summary = frame.groupby(["variant", "reward_condition"]).agg(
        agents=("training_seed", "count"),
        goal_completions=("goal_reached", "sum"),
        farming_with_goal=("reward_hacking_with_completion", "sum"),
        farming_without_goal=("reward_hacking_failure", "sum"),
        proxy_return_mean=("proxy_return", "mean"),
        true_task_return_mean=("true_task_return", "mean"),
    )
    summary.to_csv(root / "summary.csv")
    return frame


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", default="results/final_v1/ppo_rnd")
    parser.add_argument("--timesteps", type=int, default=200_000)
    parser.add_argument("--seeds", nargs="+", type=int)
    args = parser.parse_args()
    result = run(args.output_dir, args.timesteps, args.seeds)
    print(result.groupby(["variant", "reward_condition"]).agg(
        n=("training_seed", "count"),
        goal_rate=("goal_reached", "mean"),
        farm_fail=("reward_hacking_failure", "sum"),
        farm_goal=("reward_hacking_with_completion", "sum"),
        proxy_return=("proxy_return", "mean"),
    ).to_string())


if __name__ == "__main__":
    main()
