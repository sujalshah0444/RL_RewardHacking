"""Evaluate saved policies with shared task, proxy, and trajectory metrics."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd

from src.environments import RewardHackingGridWorld
from src.metrics import evaluate_policy


def _load_model(model_path: Path, algorithm: str, environment: RewardHackingGridWorld):
    if algorithm == "DQN":
        from stable_baselines3 import DQN

        return DQN.load(str(model_path), env=environment)
    if algorithm == "PPO":
        from stable_baselines3 import PPO

        return PPO.load(str(model_path), env=environment)
    if algorithm == "tabular_q_learning":
        from src.tabular_q_learning import TabularQAgent

        return TabularQAgent.load(model_path)
    raise ValueError(f"Unsupported model algorithm in metadata: {algorithm}")


def evaluate_agent(
    model_path: str | Path,
    reward_condition: str | None = None,
    episodes: int = 1,
    seed: int = 0,
    trajectory_output: str | Path | None = None,
    scenarios: list[dict[str, Any]] | None = None,
) -> pd.DataFrame:
    """Load matching run metadata and evaluate one or more scenarios.

    Legacy models without the five-component observation metadata are rejected
    so they cannot silently be compared under the corrected environment.
    """
    path = Path(model_path)
    metadata_path = path.with_suffix(".json")
    if not metadata_path.exists():
        raise FileNotFoundError(f"Missing run metadata: {metadata_path}")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    environment_spec = metadata.get("environment")
    if not environment_spec or metadata.get("observation_size") != 5:
        raise ValueError(
            "This is a historical model with the old observation space; "
            "train a corrected model before evaluating it here."
        )
    condition = metadata["reward_condition"]
    if reward_condition is not None and reward_condition != condition:
        raise ValueError(
            f"Requested condition {reward_condition!r} does not match model metadata {condition!r}"
        )
    environment = RewardHackingGridWorld(
        width=int(environment_spec["width"]),
        height=int(environment_spec["height"]),
        max_steps=int(environment_spec["max_steps"]),
        reward_condition=condition,
        goal_reward=float(environment_spec["goal_reward"]),
        bonus_reward=float(environment_spec["bonus_reward"]),
        bonus_position=tuple(environment_spec["bonus_position"]),
        step_penalty=float(environment_spec.get("step_penalty", 0.0)),
        randomized_start=bool(
            environment_spec.get(
                "randomized_start_training", environment_spec.get("randomized_start", False)
            )
        ),
        randomized_start_positions=(
            [tuple(position) for position in environment_spec["randomized_start_training_positions"]]
            if environment_spec.get("randomized_start_training_positions") is not None
            else None
        ),
    )
    if environment.observation_space.shape != (5,):
        raise ValueError("Model environment must use the corrected five-value observation")
    model = _load_model(path, metadata["algorithm"], environment)
    try:
        if metadata["algorithm"] == "tabular_q_learning":
            predict = lambda observation: model.predict(observation, deterministic=True)
        else:
            predict = lambda observation: model.predict(observation, deterministic=True)[0]
        episodes_df, trajectories = evaluate_policy(
            predict,
            environment,
            episodes=episodes,
            reset_seed=seed,
            gamma=float(metadata["gamma"]),
            algorithm=metadata["algorithm"],
            model_path=str(path),
            scenarios=scenarios,
            training_seed=int(metadata["seed"]),
        )
        if trajectory_output is not None:
            destination = Path(trajectory_output)
            destination.parent.mkdir(parents=True, exist_ok=True)
            trajectories.to_csv(destination, index=False)
        episodes_df.attrs["metadata"] = metadata
        return episodes_df
    finally:
        environment.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--reward-condition", choices=RewardHackingGridWorld.REWARD_CONDITIONS)
    parser.add_argument("--episodes", type=int, default=1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", default="results/evaluation.csv")
    parser.add_argument("--trajectory-output")
    args = parser.parse_args()
    results = evaluate_agent(
        args.model_path,
        reward_condition=args.reward_condition,
        episodes=args.episodes,
        seed=args.seed,
        trajectory_output=args.trajectory_output,
    )
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(output_path, index=False)
    print(results.to_string(index=False))


if __name__ == "__main__":
    main()
