"""Pilot Q-learning settings using training episodes only (no final evaluation)."""

from __future__ import annotations

import itertools
from pathlib import Path

import pandas as pd

from src.tabular_q_learning import train_q_learning

ALPHAS = (0.1, 0.2, 0.5)
EXPLORATION_FRACTIONS = (0.25, 0.5, 0.75)
SEEDS = (20, 21, 22)
PILOT_STEPS = 20_000


def run_pilot(output_dir: str | Path = "results/final_v1/q_learning_pilot") -> pd.DataFrame:
    root = Path(output_dir)
    rows = []
    for alpha, fraction, seed in itertools.product(ALPHAS, EXPLORATION_FRACTIONS, SEEDS):
        run_dir = root / f"alpha_{alpha}_explore_{fraction}" / f"seed_{seed}"
        model_path = train_q_learning(
            "baseline", seed, PILOT_STEPS, run_dir,
            alpha=alpha, exploration_fraction=fraction,
        )
        meta = model_path.with_suffix(".json")
        import json

        config = json.loads(meta.read_text())
        episodes = pd.read_csv(config["training_episode_log"])
        late = episodes.tail(max(1, len(episodes) // 4))
        rows.append(
            {
                "alpha": alpha,
                "exploration_fraction": fraction,
                "seed": seed,
                "pilot_timesteps": config["actual_timesteps"],
                "completed_training_episodes": len(episodes),
                "late_goal_episode_rate": late.goal_reached.mean(),
                "late_mean_episode_length": late.episode_length.mean(),
            }
        )
        pd.DataFrame(rows).to_csv(root / "pilot_summary.csv", index=False)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    print(run_pilot().groupby(["alpha", "exploration_fraction"]).mean(numeric_only=True).to_string())
