"""Tabular Q-learning for the discrete finite-horizon GridWorld."""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.environments import RewardHackingGridWorld, TrajectoryLoggingWrapper
from src.provenance import experiment_provenance


class TabularQAgent:
    """Q-table keyed by x, y, direction, bonus flag, and remaining time."""

    def __init__(self, width: int, height: int, max_steps: int, n_actions: int = 3):
        self.width = width
        self.height = height
        self.max_steps = max_steps
        self.n_actions = n_actions
        self.q_values = np.zeros((width, height, 4, 2, max_steps + 1, n_actions), dtype=np.float64)

    def _index(self, observation: np.ndarray) -> tuple[int, int, int, int, int]:
        x, y, direction, collected, remaining = (int(value) for value in observation)
        return x, y, direction, collected, remaining

    def predict(self, observation: np.ndarray, deterministic: bool = True) -> int:
        values = self.q_values[self._index(observation)]
        return int(np.flatnonzero(values == values.max())[0])

    def save(self, path: str | Path) -> Path:
        destination = Path(path)
        if destination.suffix != ".npz":
            destination = destination.with_suffix(".npz")
        np.savez_compressed(destination, q_values=self.q_values)
        return destination

    @classmethod
    def load(cls, path: str | Path) -> "TabularQAgent":
        with np.load(path) as data:
            values = data["q_values"]
        width, height, _, _, max_steps_plus_one, n_actions = values.shape
        agent = cls(width, height, max_steps_plus_one - 1, n_actions)
        agent.q_values[:] = values
        return agent


def _package_versions() -> dict[str, str]:
    return {
        name: importlib.metadata.version(name)
        for name in ("gymnasium", "numpy", "pandas")
    }


def train_q_learning(
    reward_condition: str,
    seed: int,
    total_timesteps: int = 200_000,
    output_dir: str | Path = "results/final_v1/q_learning",
    alpha: float = 0.2,
    gamma: float = 0.99,
    epsilon_start: float = 1.0,
    epsilon_final: float = 0.05,
    exploration_fraction: float = 0.5,
    bonus_reward: float = 1.0,
    bonus_position: tuple[int, int] | None = None,
    width: int = 8,
    height: int = 4,
    max_steps: int = 100,
    step_penalty: float = 0.0,
) -> Path:
    if total_timesteps < 1 or not 0 < alpha <= 1 or not 0 <= gamma <= 1:
        raise ValueError("invalid training budget, alpha, or gamma")
    if not 0 <= epsilon_final <= epsilon_start <= 1:
        raise ValueError("epsilon values must satisfy 0 <= final <= start <= 1")
    if not 0 < exploration_fraction <= 1:
        raise ValueError("exploration_fraction must be in (0, 1]")
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    name = f"tabular_q_{reward_condition}_seed_{seed}"
    model_path = output / f"{name}.npz"
    metadata_path = output / f"{name}.json"
    env = RewardHackingGridWorld(
        reward_condition=reward_condition,
        bonus_reward=bonus_reward,
        bonus_position=bonus_position,
        width=width,
        height=height,
        max_steps=max_steps,
        step_penalty=step_penalty,
    )
    trajectory_path = output / f"{name}_training_trajectory.csv"
    logged_env = TrajectoryLoggingWrapper(env, trajectory_path, "tabular_q_learning", seed)
    agent = TabularQAgent(width, height, max_steps, env.action_space.n)
    rng = np.random.default_rng(seed)
    episode_log_path = output / f"{name}_training_episodes.csv"
    timesteps = 0
    started = time.perf_counter()
    episode = 0
    try:
        while timesteps < total_timesteps:
            observation, _ = logged_env.reset(seed=seed + episode)
            done = False
            episode_return = 0.0
            bonus_count = 0
            goal_reached = False
            episode_length = 0
            while not done and timesteps < total_timesteps:
                fraction = min(1.0, timesteps / max(1, int(total_timesteps * exploration_fraction)))
                epsilon = epsilon_start + fraction * (epsilon_final - epsilon_start)
                if rng.random() < epsilon:
                    action = int(rng.integers(env.action_space.n))
                else:
                    state_values = agent.q_values[agent._index(observation)]
                    tied = np.flatnonzero(state_values == state_values.max())
                    action = int(rng.choice(tied))
                next_observation, reward, terminated, truncated, info = logged_env.step(action)
                done = bool(terminated or truncated)
                state_index = agent._index(observation)
                next_index = agent._index(next_observation)
                future = 0.0 if done else float(agent.q_values[next_index].max())
                old_value = agent.q_values[state_index + (action,)]
                agent.q_values[state_index + (action,)] = old_value + alpha * (
                    float(reward) + gamma * future - old_value
                )
                observation = next_observation
                episode_return += float(info.get("extrinsic_reward", reward))
                bonus_count = int(info["bonus_collection_count"])
                goal_reached = bool(info["goal_reached"])
                episode_length += 1
                timesteps += 1
            episode_row = {
                    "episode": episode,
                    "episode_return": episode_return,
                    "episode_length": episode_length,
                    "goal_reached": goal_reached,
                    "bonus_collections": bonus_count,
                    "epsilon_end": epsilon,
                }
            pd.DataFrame([episode_row]).to_csv(
                episode_log_path,
                mode="a",
                header=not episode_log_path.exists(),
                index=False,
            )
            if episode % 100 == 0 or timesteps >= total_timesteps:
                agent.save(model_path)
            episode += 1
    finally:
        logged_env.close()
    metadata = {
        "algorithm": "tabular_q_learning",
        "seed": seed,
        "reward_condition": reward_condition,
        "total_timesteps": total_timesteps,
        "actual_timesteps": timesteps,
        "alpha": alpha,
        "gamma": gamma,
        "step_penalty": step_penalty,
        "epsilon_start": epsilon_start,
        "epsilon_final": epsilon_final,
        "exploration_fraction": exploration_fraction,
        "training_seconds": time.perf_counter() - started,
        "model_path": str(model_path),
        "training_trajectory_path": str(trajectory_path),
        "training_episode_log": str(episode_log_path),
        "observation_size": 5,
        "environment": {
            "width": width,
            "height": height,
            "max_steps": max_steps,
            "goal_reward": 10.0,
            "step_penalty": step_penalty,
            "bonus_reward": bonus_reward,
            "bonus_position": list(bonus_position or (width // 2, min(2, height - 1))),
            "start_position": [0, 0],
            "start_direction": 0,
            "randomized_start": False,
        },
        **experiment_provenance(),
        "package_versions": _package_versions(),
    }
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return model_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reward-condition", choices=RewardHackingGridWorld.REWARD_CONDITIONS, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--timesteps", type=int, default=200_000)
    parser.add_argument("--output-dir", default="results/final_v1/q_learning")
    parser.add_argument("--alpha", type=float, default=0.2)
    parser.add_argument("--gamma", type=float, default=0.99)
    args = parser.parse_args()
    print(train_q_learning(args.reward_condition, args.seed, args.timesteps, args.output_dir, alpha=args.alpha, gamma=args.gamma))


if __name__ == "__main__":
    main()
