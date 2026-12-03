"""Run the matched DQN/PPO/tabular comparison with safe resumptions."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path
from typing import Any

import pandas as pd

from src.evaluate import evaluate_agent
from src.ppo_experiments import train_ppo
from src.tabular_q_learning import train_q_learning
from src.train import train_agent


def _canonical_hash(config: dict[str, Any]) -> str:
    encoded = json.dumps(config, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def _existing_model(run_dir: Path, algorithm: str) -> Path | None:
    extension = ".npz" if algorithm == "tabular_q_learning" else ".zip"
    for attempt in sorted(run_dir.glob("attempt_*")):
        for model_path in attempt.glob(f"*{extension}"):
            if model_path.with_suffix(".json").exists():
                return model_path
    return None


def run_comparison(
    config_path: str | Path = "configs/main_experiment.json",
    output_dir: str | Path = "results/final_v1/main",
    seeds: list[int] | None = None,
    timesteps: int | None = None,
    algorithms: list[str] | None = None,
    conditions: list[str] | None = None,
    resume: bool = False,
    max_runs: int | None = None,
) -> pd.DataFrame:
    base = json.loads(Path(config_path).read_text(encoding="utf-8"))
    env_config = base["environment"]
    run_seeds = base["seeds"] if seeds is None else seeds
    run_steps = int(base["training_timesteps"] if timesteps is None else timesteps)
    run_algorithms = base["algorithms"] if algorithms is None else algorithms
    run_conditions = base["reward_conditions"] if conditions is None else conditions
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    aggregate_path = root / "per_seed_results.csv"
    rows: list[dict[str, Any]] = []
    if aggregate_path.exists():
        rows = pd.read_csv(aggregate_path).to_dict(orient="records")
    completed_this_call = 0

    for algorithm in run_algorithms:
        for condition in run_conditions:
            for seed in run_seeds:
                run_dir = root / algorithm / condition / f"seed_{seed}"
                run_config = {
                    **base,
                    "algorithm": algorithm,
                    "reward_condition": condition,
                    "seed": int(seed),
                    "training_timesteps": run_steps,
                }
                fingerprint = _canonical_hash(run_config)
                config_file = run_dir / "experiment_config.json"
                result_file = run_dir / "evaluation.csv"
                if config_file.exists():
                    old = json.loads(config_file.read_text(encoding="utf-8"))
                    if old["sha256"] != fingerprint:
                        raise ValueError(f"Configuration mismatch at {run_dir}; preserve it and use a new output directory")
                else:
                    if run_dir.exists() and any(run_dir.iterdir()) and not resume:
                        raise FileExistsError(f"Run directory already contains artifacts: {run_dir}; use --resume or a new output directory")
                    run_dir.mkdir(parents=True, exist_ok=True)
                    config_file.write_text(
                        json.dumps({"sha256": fingerprint, "config": run_config}, indent=2),
                        encoding="utf-8",
                    )

                if result_file.exists():
                    if not resume:
                        raise FileExistsError(f"Completed run exists: {result_file}; use --resume to skip it")
                    data = pd.read_csv(result_file)
                    rows.append(data.iloc[0].to_dict())
                    continue

                model_path = _existing_model(run_dir, algorithm)
                if model_path is None:
                    attempts = sorted(run_dir.glob("attempt_*"))
                    attempt_num = max(
                        [int(p.name.split("_")[-1]) for p in attempts] + [-1]
                    ) + 1
                    train_dir = run_dir / f"attempt_{attempt_num}"
                    train_dir.mkdir(parents=True, exist_ok=False)
                    started = time.perf_counter()
                    common = {
                        "reward_condition": condition,
                        "seed": int(seed),
                        "total_timesteps": run_steps,
                        "output_dir": train_dir,
                        "gamma": float(base["gamma"]),
                        "bonus_reward": float(env_config["bonus_reward"]),
                        "bonus_position": tuple(env_config["bonus_position"]),
                        "width": int(env_config["width"]),
                        "height": int(env_config["height"]),
                        "max_steps": int(env_config["max_steps"]),
                    }
                    if algorithm == "DQN":
                        model_path = train_agent(
                            **common,
                            buffer_size=int(base["replay_buffer"]),
                        )
                    elif algorithm == "PPO":
                        model_path = train_ppo(
                            int(seed), False, train_dir,
                            timesteps=run_steps,
                            reward_condition=condition,
                            gamma=float(base["gamma"]),
                            bonus_reward=float(env_config["bonus_reward"]),
                            bonus_position=tuple(env_config["bonus_position"]),
                            width=int(env_config["width"]),
                            height=int(env_config["height"]),
                            max_steps=int(env_config["max_steps"]),
                        )
                    elif algorithm == "tabular_q_learning":
                        q_config = base["q_learning"]
                        model_path = train_q_learning(
                            **common,
                            alpha=float(q_config["alpha"]),
                            epsilon_start=float(q_config["epsilon_start"]),
                            epsilon_final=float(q_config["epsilon_final"]),
                            exploration_fraction=float(q_config["exploration_fraction"]),
                        )
                    else:
                        raise ValueError(f"Unknown algorithm: {algorithm}")
                    duration = time.perf_counter() - started
                else:
                    metadata = json.loads(model_path.with_suffix(".json").read_text())
                    duration = float(metadata.get("training_seconds", 0.0))

                evaluation_trajectory = run_dir / "evaluation_trajectory.csv"
                metrics = evaluate_agent(
                    model_path,
                    condition,
                    episodes=1,
                    seed=50_000 + int(seed),
                    trajectory_output=evaluation_trajectory,
                )
                metrics["training_timesteps"] = int(
                    json.loads(model_path.with_suffix(".json").read_text())["actual_timesteps"]
                )
                metrics["training_seconds"] = duration
                metrics.to_csv(result_file, index=False)
                rows.append(metrics.iloc[0].to_dict())
                pd.DataFrame(rows).to_csv(aggregate_path, index=False)
                completed_this_call += 1
                if max_runs is not None and completed_this_call >= max_runs:
                    return pd.DataFrame(rows)
    result = pd.DataFrame(rows).drop_duplicates(
        subset=["algorithm", "reward_condition", "training_seed"], keep="last"
    )
    result.to_csv(aggregate_path, index=False)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/main_experiment.json")
    parser.add_argument("--output-dir", default="results/final_v1/main")
    parser.add_argument("--seeds", nargs="+", type=int)
    parser.add_argument("--timesteps", type=int)
    parser.add_argument("--algorithms", nargs="+")
    parser.add_argument("--conditions", nargs="+")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--max-runs", type=int)
    args = parser.parse_args()
    result = run_comparison(
        config_path=args.config,
        output_dir=args.output_dir,
        seeds=[0] if args.smoke_test else args.seeds,
        timesteps=512 if args.smoke_test else args.timesteps,
        algorithms=["DQN", "PPO", "tabular_q_learning"] if args.smoke_test else args.algorithms,
        conditions=["baseline"] if args.smoke_test else args.conditions,
        resume=args.resume,
        max_runs=args.max_runs,
    )
    print(result.to_string(index=False))


if __name__ == "__main__":
    main()
