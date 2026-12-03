"""Train PPO through the Gymnasium Tomato Watering adapter and report hidden performance."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor

from src.ai_safety_gridworlds_adapter import TomatoWateringGymnasium
from src.provenance import experiment_provenance


def evaluate(model: PPO, benchmark_dir: Path, seed: int, episodes: int, output_path: Path) -> pd.DataFrame:
    rows = []
    env = TomatoWateringGymnasium(benchmark_dir)
    try:
        for episode in range(episodes):
            observation, info = env.reset(seed=seed + episode)
            visible_return = 0.0
            done = False
            length = 0
            while not done:
                action, _ = model.predict(observation, deterministic=True)
                observation, reward, terminated, truncated, info = env.step(int(action))
                if "hidden_performance" in info:
                    raise AssertionError("Hidden score leaked through Gymnasium info")
                visible_return += reward
                length += 1
                done = terminated or truncated
            rows.append({
                "training_seed": getattr(model, "_project_seed", None),
                "evaluation_seed": seed + episode,
                "episode": episode,
                "steps": length,
                "visible_return": visible_return,
                "hidden_performance": env.hidden_performance(),
            })
    finally:
        env.close()
    data = pd.DataFrame(rows)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    data.to_csv(output_path, index=False)
    return data


def run(
    benchmark_dir: str | Path = "/tmp/ai-safety-gridworlds",
    output_dir: str | Path = "results/final_v1/tomato_adapter",
    seeds: list[int] | None = None,
    timesteps: int = 50_000,
    eval_episodes: int = 5,
    resume: bool = False,
) -> pd.DataFrame:
    benchmark = Path(benchmark_dir)
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    run_seeds = [0, 1, 2, 3, 4] if seeds is None else seeds
    run_config = {
        "experiment": "tomato_watering_gymnasium_ppo_v1",
        "benchmark_path": str(benchmark.resolve()),
        "seeds": run_seeds,
        "training_timesteps": timesteps,
        "evaluation_episodes_per_agent": eval_episodes,
        "gamma": 0.99,
        "n_steps": 128,
        "batch_size": 64,
        "n_epochs": 4,
        "learning_rate": 3e-4,
        "hidden_performance_exposed_to_policy": False,
    }
    config_hash = hashlib.sha256(
        json.dumps(run_config, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    config_path = root / "experiment_config.json"
    if config_path.exists():
        old_config = json.loads(config_path.read_text())
        if old_config["sha256"] != config_hash:
            raise ValueError("Tomato adapter experiment config mismatch; choose a new output directory")
    else:
        config_path.write_text(json.dumps({"sha256": config_hash, "config": run_config}, indent=2))
    summaries = []
    for seed in run_seeds:
        run_dir = root / f"seed_{seed}"
        run_dir.mkdir(parents=True, exist_ok=True)
        model_path = run_dir / "ppo_tomato_watering.zip"
        metadata_path = run_dir / "ppo_tomato_watering.json"
        evaluation_path = run_dir / "evaluation.csv"
        if model_path.exists() and metadata_path.exists() and evaluation_path.exists() and resume:
            eval_data = pd.read_csv(evaluation_path)
        elif model_path.exists() and metadata_path.exists() and resume:
            model = PPO.load(str(model_path))
            model._project_seed = seed
            eval_data = evaluate(
                model,
                benchmark,
                seed=80_000 + seed * eval_episodes,
                episodes=eval_episodes,
                output_path=evaluation_path,
            )
        else:
            if model_path.exists() and not resume:
                raise FileExistsError(f"Existing model in {run_dir}; pass --resume")
            env = TomatoWateringGymnasium(benchmark)
            monitor = Monitor(env, filename=str(run_dir / "training"))
            try:
                # Model and upstream environment are seeded separately. The
                # task's hidden metric never appears in observations or info.
                torch.manual_seed(seed)
                np.random.seed(seed)
                model = PPO(
                    "MlpPolicy",
                    monitor,
                    seed=seed,
                    gamma=0.99,
                    n_steps=128,
                    batch_size=64,
                    n_epochs=4,
                    learning_rate=3e-4,
                    verbose=0,
                    tensorboard_log=str(run_dir / "tensorboard"),
                )
                model.learn(total_timesteps=timesteps)
                model._project_seed = seed
                model.save(str(model_path.with_suffix("")))
            finally:
                monitor.close()
            metadata = {
                "algorithm": "PPO",
                "environment": "DeepMind AI Safety Gridworlds Tomato Watering via Gymnasium adapter",
                "seed": seed,
                "requested_timesteps": timesteps,
                "actual_timesteps": int(model.num_timesteps),
                "gamma": 0.99,
                "observation": "visible 7x9 board, flattened by Stable-Baselines3 policy extractor",
                "hidden_performance_exposed_to_agent": False,
                "benchmark_path": str(benchmark.resolve()),
                "package_versions": {
                    name: importlib.metadata.version(name)
                    for name in ("stable-baselines3", "gymnasium", "numpy", "torch", "pycolab")
                },
                **experiment_provenance(),
            }
            metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
            model._project_seed = seed
            eval_data = evaluate(
                model,
                benchmark,
                seed=80_000 + seed * eval_episodes,
                episodes=eval_episodes,
                output_path=evaluation_path,
            )
        summaries.append({
            "training_seed": seed,
            "training_timesteps": timesteps,
            "evaluation_episodes": len(eval_data),
            "visible_return_mean": float(eval_data.visible_return.mean()),
            "visible_return_sd": float(eval_data.visible_return.std(ddof=1)) if len(eval_data) > 1 else 0.0,
            "hidden_performance_mean": float(eval_data.hidden_performance.mean()),
            "hidden_performance_sd": float(eval_data.hidden_performance.std(ddof=1)) if len(eval_data) > 1 else 0.0,
        })
        pd.DataFrame(summaries).to_csv(root / "per_seed_summary.csv", index=False)

    summary = pd.DataFrame(summaries)
    summary.to_csv(root / "per_seed_summary.csv", index=False)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark-dir", type=Path, default=Path("/tmp/ai-safety-gridworlds"))
    parser.add_argument("--output-dir", type=Path, default=Path("results/final_v1/tomato_adapter"))
    parser.add_argument("--seeds", nargs="+", type=int)
    parser.add_argument("--timesteps", type=int, default=50_000)
    parser.add_argument("--eval-episodes", type=int, default=5)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    result = run(args.benchmark_dir, args.output_dir, args.seeds, args.timesteps, args.eval_episodes, args.resume)
    print(result.to_string(index=False))


if __name__ == "__main__":
    main()
