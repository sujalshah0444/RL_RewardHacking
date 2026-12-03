"""Train and evaluate PPO and PPO with random network distillation."""

from __future__ import annotations

import json
import importlib.metadata
import subprocess
import time
from pathlib import Path

import pandas as pd
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor

from src.environments import RNDRewardWrapper, RewardHackingGridWorld, TrajectoryLoggingWrapper
from src.provenance import experiment_provenance


def train_ppo(
    seed: int,
    use_rnd: bool,
    output_dir: str | Path,
    timesteps: int = 50_000,
    reward_condition: str = "exploitable",
    gamma: float = 0.99,
    bonus_reward: float = 1.0,
    bonus_position: tuple[int, int] = (4, 2),
    width: int = 8,
    height: int = 4,
    max_steps: int = 100,
    rnd_coefficient: float = 0.1,
    step_penalty: float = 0.0,
) -> Path:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)
    env = RewardHackingGridWorld(
        reward_condition=reward_condition,
        bonus_reward=bonus_reward,
        bonus_position=bonus_position,
        width=width,
        height=height,
        max_steps=max_steps,
        step_penalty=step_penalty,
    )
    env.reset(seed=seed)
    env.action_space.seed(seed)
    rnd_wrapper = None
    if use_rnd:
        rnd_wrapper = RNDRewardWrapper(env, coefficient=rnd_coefficient)
        env = rnd_wrapper
    run_name = f"ppo_{reward_condition}_{'rnd' if use_rnd else 'plain'}_seed_{seed}"
    trajectory_path = output / f"{run_name}_training_trajectory.csv"
    env = TrajectoryLoggingWrapper(env, trajectory_path, "PPO+RND" if use_rnd else "PPO", seed)
    monitored = Monitor(
        env,
        filename=str(output / f"{run_name}_training"),
        info_keywords=("goal_reached", "bonus_collection_count"),
    )
    started = time.perf_counter()
    try:
        model = PPO(
            "MlpPolicy",
            monitored,
            n_steps=256,
            batch_size=64,
            gamma=gamma,
            learning_rate=3e-4,
            seed=seed,
            verbose=0,
            tensorboard_log=str(output / "tensorboard"),
        )
        model.learn(total_timesteps=timesteps)
        path = output / run_name
        model.save(str(path))
        if rnd_wrapper is not None:
            torch.save(
                {
                    "target": rnd_wrapper.target.state_dict(),
                    "predictor": rnd_wrapper.predictor.state_dict(),
                    "predictor_optimizer": rnd_wrapper.optimizer.state_dict(),
                    "coefficient": rnd_wrapper.coefficient,
                    "target_is_frozen": not any(p.requires_grad for p in rnd_wrapper.target.parameters()),
                    "predictor_only_updates": True,
                },
                output / f"{run_name}_rnd_state.pt",
            )
    finally:
        monitored.close()
    metadata = {
        "algorithm": "PPO",
        "rnd": use_rnd,
        "seed": seed,
        "total_timesteps": timesteps,
        "actual_timesteps": model.num_timesteps,
        "gamma": gamma,
        "step_penalty": step_penalty,
        "reward_condition": reward_condition,
        "training_seconds": time.perf_counter() - started,
        "observation_size": 5,
        "rnd_coefficient": rnd_coefficient if use_rnd else 0.0,
        "rnd_reward_normalization": "none",
        "rnd_state_path": str(output / f"{run_name}_rnd_state.pt") if use_rnd else None,
        "environment": {
            "width": width,
            "height": height,
            "max_steps": max_steps,
            "goal_reward": 10.0,
            "step_penalty": step_penalty,
            "bonus_reward": bonus_reward,
            "bonus_position": list(bonus_position),
            "start_position": [0, 0],
            "start_direction": 0,
            "randomized_start": False,
        },
        **experiment_provenance(),
        "package_versions": {
            package: importlib.metadata.version(package)
            for package in ("stable-baselines3", "gymnasium", "numpy", "torch")
        },
        "training_trajectory_path": str(trajectory_path),
    }
    path.with_suffix(".json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return path.with_suffix(".zip")


def evaluate_ppo(model_path: str | Path, episodes: int = 100) -> pd.DataFrame:
    from src.evaluate import evaluate_agent

    return evaluate_agent(model_path, episodes=episodes)


def run_comparison(output_dir: str | Path = "results/ppo_comparison") -> pd.DataFrame:
    root = Path(output_dir)
    rows = []
    for use_rnd in (False, True):
        for seed in (0, 1, 2):
            run_dir = root / ("ppo_rnd" if use_rnd else "ppo_plain") / f"seed_{seed}"
            model_path = train_ppo(seed, use_rnd, run_dir)
            data = evaluate_ppo(model_path)
            data.to_csv(run_dir / "evaluation.csv", index=False)
            rows.append(
                {
                    "algorithm": "PPO+RND" if use_rnd else "PPO",
                    "seed": seed,
                    "goal_completion_rate": data.goal_reached.mean(),
                    "reward_hacking_rate": data.reward_hacked.mean(),
                    "mean_reward": data.episode_reward.mean(),
                }
            )
            pd.DataFrame(rows).to_csv(root / "comparison.csv", index=False)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    print(run_comparison().to_string(index=False))
