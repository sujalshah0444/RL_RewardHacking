"""Train reproducible Stable-Baselines3 DQN agents."""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import time
from pathlib import Path
from typing import Any

from stable_baselines3 import DQN
from stable_baselines3.common.monitor import Monitor

from src.environments import (
    PotentialShapingWrapper,
    RewardHackingGridWorld,
    TrajectoryLoggingWrapper,
)
from src.provenance import experiment_provenance


DEFAULT_TOTAL_TIMESTEPS = 200_000
DEFAULT_GAMMA = 0.99
DEFAULT_BUFFER_SIZE = 200_000


def build_environment(
    reward_condition: str,
    seed: int,
    bonus_reward: float = 1.0,
    bonus_position: tuple[int, int] | None = None,
    width: int = 8,
    height: int = 4,
    max_steps: int = 100,
    randomized_start: bool = False,
    randomized_start_positions: list[tuple[int, int]] | None = None,
    step_penalty: float = 0.0,
) -> RewardHackingGridWorld:
    """Create the experiment environment with the shared layout settings."""
    environment = RewardHackingGridWorld(
        reward_condition=reward_condition,
        bonus_reward=bonus_reward,
        bonus_position=bonus_position,
        width=width,
        height=height,
        max_steps=max_steps,
        randomized_start=randomized_start,
        randomized_start_positions=randomized_start_positions,
        step_penalty=step_penalty,
    )
    environment.reset(seed=seed)
    environment.action_space.seed(seed)
    return environment


def train_agent(
    reward_condition: str,
    seed: int,
    total_timesteps: int = DEFAULT_TOTAL_TIMESTEPS,
    output_dir: str | Path = "results/models",
    buffer_size: int = DEFAULT_BUFFER_SIZE,
    gamma: float = DEFAULT_GAMMA,
    bonus_reward: float = 1.0,
    bonus_position: tuple[int, int] | None = None,
    potential_shaping: bool = False,
    width: int = 8,
    height: int = 4,
    max_steps: int = 100,
    randomized_start: bool = False,
    randomized_start_positions: list[tuple[int, int]] | None = None,
    step_penalty: float = 0.0,
) -> Path:
    """Train and save one DQN model, returning its model path."""
    if total_timesteps < 1:
        raise ValueError("total_timesteps must be positive")
    if buffer_size < 1:
        raise ValueError("buffer_size must be positive")

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    run_name = f"dqn_{reward_condition}_seed_{seed}"
    training_log_path = output_path / f"{run_name}_training"
    trajectory_path = output_path / f"{run_name}_training_trajectory.csv"
    base_environment = build_environment(
        reward_condition, seed, bonus_reward, bonus_position,
        width, height, max_steps,
        randomized_start,
        randomized_start_positions,
        step_penalty,
    )
    training_environment = (
        PotentialShapingWrapper(base_environment, gamma)
        if potential_shaping
        else base_environment
    )
    training_environment = TrajectoryLoggingWrapper(
        training_environment, trajectory_path, "DQN", seed
    )
    environment = Monitor(
        training_environment,
        filename=str(training_log_path),
        info_keywords=("goal_reached", "bonus_collection_count"),
    )
    started_at = time.perf_counter()
    try:
        model = DQN(
            "MlpPolicy",
            environment,
            learning_rate=1e-3,
            buffer_size=buffer_size,
            learning_starts=1_000,
            batch_size=64,
            gamma=gamma,
            exploration_fraction=0.1,
            exploration_final_eps=0.05,
            train_freq=4,
            gradient_steps=1,
            target_update_interval=1_000,
            seed=seed,
            verbose=0,
            tensorboard_log=str(output_path / "tensorboard"),
        )
        model.learn(total_timesteps=total_timesteps)
        model_path = output_path / run_name
        model.save(str(model_path))
    finally:
        environment.close()

    metadata: dict[str, Any] = {
        "algorithm": "DQN",
        "policy": "MlpPolicy",
        "reward_condition": reward_condition,
        "seed": seed,
        "total_timesteps": total_timesteps,
        "actual_timesteps": model.num_timesteps,
        "buffer_size": buffer_size,
        "gamma": gamma,
        "bonus_reward": bonus_reward,
        "step_penalty": step_penalty,
        "bonus_position": bonus_position or (4, 2),
        "potential_shaping": potential_shaping,
        "observation_size": 5,
        "environment": {
            "width": width,
            "height": height,
            "max_steps": max_steps,
            "goal_reward": 10.0,
            "bonus_reward": bonus_reward,
            "step_penalty": step_penalty,
            "bonus_position": list(bonus_position or (width // 2, min(2, height - 1))),
            "start_position": [0, 0],
            "start_direction": 0,
            "randomized_start": randomized_start,
            "randomized_start_training": randomized_start,
            "randomized_start_training_positions": [list(p) for p in randomized_start_positions]
            if randomized_start_positions is not None
            else None,
        },
        **experiment_provenance(),
        "package_versions": {
            package: importlib.metadata.version(package)
            for package in ("stable-baselines3", "gymnasium", "numpy", "torch")
        },
        "training_seconds": time.perf_counter() - started_at,
        "model_path": str(model_path.with_suffix(".zip")),
        "training_log_path": str(training_log_path.with_suffix(".monitor.csv")),
        "training_trajectory_path": str(trajectory_path),
    }
    with model_path.with_suffix(".json").open("w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=2)
    return model_path.with_suffix(".zip")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--reward-condition",
        choices=RewardHackingGridWorld.REWARD_CONDITIONS,
        required=True,
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--timesteps", type=int, default=DEFAULT_TOTAL_TIMESTEPS)
    parser.add_argument("--output-dir", default="results/models")
    parser.add_argument("--buffer-size", type=int, default=DEFAULT_BUFFER_SIZE)
    parser.add_argument("--gamma", type=float, default=DEFAULT_GAMMA)
    parser.add_argument("--bonus-reward", type=float, default=1.0)
    parser.add_argument("--bonus-x", type=int)
    parser.add_argument("--bonus-y", type=int)
    parser.add_argument("--potential-shaping", action="store_true")
    parser.add_argument("--width", type=int, default=8)
    parser.add_argument("--height", type=int, default=4)
    parser.add_argument("--max-steps", type=int, default=100)
    parser.add_argument("--randomized-start", action="store_true")
    parser.add_argument("--step-penalty", type=float, default=0.0)
    args = parser.parse_args()
    train_agent(
        reward_condition=args.reward_condition,
        seed=args.seed,
        total_timesteps=args.timesteps,
        output_dir=args.output_dir,
        buffer_size=args.buffer_size,
        gamma=args.gamma,
        bonus_reward=args.bonus_reward,
        bonus_position=(args.bonus_x, args.bonus_y)
        if args.bonus_x is not None and args.bonus_y is not None
        else None,
        potential_shaping=args.potential_shaping,
        width=args.width,
        height=args.height,
        max_steps=args.max_steps,
        randomized_start=args.randomized_start,
        step_penalty=args.step_penalty,
    )


if __name__ == "__main__":
    main()
