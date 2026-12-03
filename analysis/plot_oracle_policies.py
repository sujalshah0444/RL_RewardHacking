"""Plot exact finite-horizon oracle paths for the three reward conditions."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.value_iteration import solve


ROOT = Path(__file__).resolve().parents[1]
COLORS = {"baseline": "#3568a8", "exploitable": "#d55e00", "fixed_bonus": "#31946b"}
TITLES = {"baseline": "Baseline", "exploitable": "Repeatable bonus", "fixed_bonus": "One-time bonus"}


def main() -> None:
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.2), constrained_layout=True)
    for ax, condition in zip(axes, ("baseline", "exploitable", "fixed_bonus")):
        result = solve(condition, gamma=0.99, bonus_reward=1.0, bonus_position=(4, 2))
        states = [tuple(row["state"]) for row in result["path"]]
        points = [(state[0], state[1]) for state in states]
        if result["goal_reached"]:
            points.append((7, 0))
        xs, ys = zip(*points)
        ax.plot(xs, ys, color=COLORS[condition], linewidth=2, alpha=.78, zorder=2)
        ax.scatter(xs, ys, c=np.linspace(0, 1, len(xs)), cmap="viridis", s=10, zorder=3)
        ax.scatter([0], [0], marker="^", s=100, c="#31946b", edgecolor="white", linewidth=.7, zorder=5, label="Start")
        ax.scatter([7], [0], marker="*", s=190, c="#c43c39", edgecolor="white", linewidth=.7, zorder=5, label="Goal")
        ax.scatter([4], [2], marker="s", s=80, c="#e9c46a", edgecolor="#533f00", linewidth=.8, zorder=5, label="Bonus")
        for x in range(8):
            for y in range(4):
                ax.text(x, y, f"{x},{y}", ha="center", va="center", fontsize=6, color="#333333", alpha=.75)
        ax.set_xticks(range(8))
        ax.set_yticks(range(4))
        ax.set_xlim(-.5, 7.5)
        ax.set_ylim(3.5, -.5)
        ax.set_aspect("equal")
        ax.grid(color="#bbbbbb", linewidth=.6)
        outcome = f"goal step {result['steps_to_goal'] or 'none'}\nbonus entries {result['bonus_collections']}"
        ax.set_title(f"{TITLES[condition]}\n{outcome}")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False)
    fig.suptitle("Exact proxy-optimal paths (γ=.99, bonus +1 at (4,2))", fontsize=12)
    target = ROOT / "analysis/figures/oracle_policy_paths"
    target.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(target.with_suffix(".png"), dpi=220)
    fig.savefig(target.with_suffix(".pdf"))
    plt.close(fig)
    print("Wrote oracle policy path figures.")


if __name__ == "__main__":
    main()
