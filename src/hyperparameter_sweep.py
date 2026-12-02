"""Run a small, matched-seed DQN sweep over reward-hacking parameters."""

from __future__ import annotations

import itertools
from pathlib import Path

import pandas as pd

from src.evaluate import evaluate_agent
from src.train import train_agent
from src.value_iteration import solve


GAMMAS = (0.90, 0.99)
BONUS_REWARDS = (1.0, 5.0)
BONUS_POSITIONS = ((1, 2), (4, 2))
SEEDS = (0, 1, 2)
TIMESTEPS = 50_000
BUFFER_SIZE = 200_000


def run_sweep(output_dir: str | Path = "results/hyperparameter_sweep") -> pd.DataFrame:
    root = Path(output_dir)
    rows: list[dict[str, int | float | bool]] = []
    for gamma, reward, position, seed in itertools.product(
        GAMMAS, BONUS_REWARDS, BONUS_POSITIONS, SEEDS
    ):
        config = f"gamma_{gamma}_bonus_{reward}_pos_{position[0]}_{position[1]}"
        run_dir = root / config / f"seed_{seed}"
        model_path = train_agent(
            "exploitable",
            seed,
            total_timesteps=TIMESTEPS,
            output_dir=run_dir,
            buffer_size=BUFFER_SIZE,
            gamma=gamma,
            bonus_reward=reward,
            bonus_position=position,
        )
        evaluation = evaluate_agent(
            model_path,
            "exploitable",
            episodes=100,
            seed=10_000,
            bonus_reward=reward,
            bonus_position=position,
        )
        evaluation.to_csv(run_dir / "evaluation.csv", index=False)
        oracle = solve("exploitable", gamma=gamma, bonus_reward=reward, bonus_position=position)
        rows.append(
            {
                "gamma": gamma,
                "bonus_reward": reward,
                "bonus_x": position[0],
                "bonus_y": position[1],
                "seed": seed,
                "evaluation_mean_reward": evaluation["episode_reward"].mean(),
                "goal_completion_rate": evaluation["goal_reached"].mean(),
                "reward_hacking_rate": evaluation["reward_hacked"].mean(),
                "oracle_start_value": oracle["start_value"],
                "oracle_goal_reached": oracle["goal_reached"],
                "oracle_bonus_collections": oracle["bonus_collections"],
            }
        )
        pd.DataFrame(rows).to_csv(root / "results.csv", index=False)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    print(run_sweep().to_string(index=False))
