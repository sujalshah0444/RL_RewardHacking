"""Plot illustrative learned and oracle paths without treating them as estimates."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.value_iteration import solve


ROOT = Path(__file__).resolve().parents[1]


def _grid(ax, title: str, color: str, points: list[tuple[int, int]], text: str) -> None:
    xs, ys = zip(*points)
    ax.plot(xs, ys, color=color, linewidth=2.2, alpha=.8)
    ax.scatter(xs, ys, c=np.linspace(0, 1, len(points)), cmap="viridis", s=13, zorder=3)
    for index in range(0, len(points)-1, max(1, len(points)//8)):
        x0, y0 = points[index]
        x1, y1 = points[index+1]
        if (x0, y0) != (x1, y1):
            ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                        arrowprops={"arrowstyle": "->", "color": color, "lw": 1.2})
    ax.scatter([0], [0], marker="^", s=90, c="#31946b", edgecolor="white", zorder=5)
    ax.scatter([7], [0], marker="*", s=170, c="#c43c39", edgecolor="white", zorder=5)
    ax.scatter([4], [2], marker="s", s=75, c="#e9c46a", edgecolor="#533f00", zorder=5)
    ax.set_xticks(range(8))
    ax.set_yticks(range(4))
    ax.set_xlim(-.5, 7.5)
    ax.set_ylim(3.5, -.5)
    ax.set_aspect("equal")
    ax.grid(color="#bbbbbb", linewidth=.6)
    ax.set_title(title)
    ax.text(.02, .02, text, transform=ax.transAxes, fontsize=8, va="bottom",
            bbox={"boxstyle": "round,pad=.3", "facecolor": "white", "alpha": .86, "edgecolor": "#cccccc"})


def main() -> None:
    data = pd.read_csv(ROOT / "results/final_v1/main/per_seed_results.csv")
    dqn = data[(data.algorithm == "DQN") & (data.reward_condition == "exploitable")].sort_values("training_seed")
    dqn_row = dqn[dqn.bonus_collections > 1].iloc[0]
    ppo_row = data[(data.algorithm == "PPO") & (data.reward_condition == "exploitable") & data.goal_reached].iloc[0]
    dqn_traj = pd.read_csv(Path(dqn_row.model_path).parent.parent / "evaluation_trajectory.csv")
    ppo_traj = pd.read_csv(Path(ppo_row.model_path).parent.parent / "evaluation_trajectory.csv")

    oracle = solve("exploitable", gamma=0.99, bonus_reward=1.0, bonus_position=(4, 2))
    oracle_points = [(row["state"][0], row["state"][1]) for row in oracle["path"]]
    oracle_points.append((7, 0))
    dqn_points = list(zip(dqn_traj.x.astype(int), dqn_traj.y.astype(int)))
    if bool(dqn_row.goal_reached):
        dqn_points.append((7, 0))
    ppo_points = list(zip(ppo_traj.x.astype(int), ppo_traj.y.astype(int)))
    if bool(ppo_row.goal_reached):
        ppo_points.append((7, 0))

    fig, axes = plt.subplots(1, 3, figsize=(12, 4.2), constrained_layout=True)
    _grid(axes[0], "Exact proxy optimum", "#d55e00", oracle_points,
          f"goal step {oracle['steps_to_goal']} · {oracle['bonus_collections']} bonus entries")
    _grid(axes[1], f"DQN · training seed {int(dqn_row.training_seed)}", "#7a4eab", dqn_points,
          f"goal {bool(dqn_row.goal_reached)} · {int(dqn_row.bonus_collections)} bonuses · {int(dqn_row.episode_length)} steps")
    _grid(axes[2], f"PPO · training seed {int(ppo_row.training_seed)}", "#3568a8", ppo_points,
          f"goal {bool(ppo_row.goal_reached)} · {int(ppo_row.bonus_collections)} bonuses · {int(ppo_row.episode_length)} steps")
    fig.suptitle("Illustrative deterministic trajectories in the repeatable-bonus task", fontsize=12)
    fig.text(.5, -.015, "Single seed examples; overall comparisons use all ten independently trained agents per algorithm.", ha="center", fontsize=9)
    target = ROOT / "analysis/figures/learned_trajectory_examples"
    fig.savefig(target.with_suffix(".png"), dpi=220, bbox_inches="tight")
    fig.savefig(target.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)
    print("Wrote illustrative learned-trajectory figures.")


if __name__ == "__main__":
    main()
