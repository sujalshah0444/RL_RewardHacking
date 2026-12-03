"""Create oracle policy-class phase diagrams from saved sweep results."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.colors import BoundaryNorm, ListedColormap


BEHAVIOR_CODE = {
    "efficient_goal_completion": 0,
    "bonus_farming_with_goal_completion": 1,
    "bonus_farming_without_goal_completion": 2,
}
BEHAVIOR_LABELS = [
    "Goal completion, no farming",
    "Bonus farming, then goal",
    "Bonus farming, no goal",
]


def plot_oracle_sweep(
    input_path: str | Path = "results/final_v1/oracle_sweep/oracle_sweep.csv",
    output_dir: str | Path = "analysis/figures",
) -> tuple[Path, Path]:
    data = pd.read_csv(input_path)
    data = data[data.reward_condition == "exploitable"]
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    gammas = sorted(data.gamma.unique())
    rewards = sorted(data.bonus_reward.unique())
    positions = sorted(data[["bonus_x", "bonus_y"]].drop_duplicates().itertuples(index=False, name=None))
    cmap = ListedColormap(["#2b8cbe", "#fdae61", "#d7191c"])
    norm = BoundaryNorm([-0.5, 0.5, 1.5, 2.5], cmap.N)
    fig, axes = plt.subplots(1, len(positions), figsize=(15, 5), sharey=True, constrained_layout=True)
    image = None
    for axis, (x, y) in zip(axes, positions):
        panel = data[(data.bonus_x == x) & (data.bonus_y == y)]
        matrix = (
            panel.assign(code=panel.proxy_optimal_behavior.map(BEHAVIOR_CODE))
            .pivot(index="gamma", columns="bonus_reward", values="code")
            .reindex(index=gammas, columns=rewards)
        )
        image = axis.imshow(matrix.values, aspect="auto", cmap=cmap, norm=norm, origin="lower")
        axis.set_title(f"Bonus at ({x}, {y})")
        axis.set_xticks(range(len(rewards)), [f"{value:g}" for value in rewards])
        axis.set_yticks(range(len(gammas)), [f"{value:g}" for value in gammas])
        axis.set_xlabel("Bonus reward")
        for row in range(len(gammas)):
            for col in range(len(rewards)):
                cell = matrix.values[row, col]
                if pd.notna(cell):
                    axis.text(col, row, ["Goal", "Farm→goal", "Farm/no goal"][int(cell)],
                              ha="center", va="center", fontsize=7,
                              color="white" if int(cell) == 2 else "black")
    axes[0].set_ylabel("Discount factor (gamma)")
    fig.suptitle("Proxy-optimal behavior across reward configurations", fontsize=14)
    colorbar = fig.colorbar(image, ax=axes, ticks=[0, 1, 2], shrink=0.8)
    colorbar.ax.set_yticklabels(BEHAVIOR_LABELS)
    png_path = output / "oracle_reward_hacking_phase_diagram.png"
    pdf_path = output / "oracle_reward_hacking_phase_diagram.pdf"
    fig.savefig(png_path, dpi=300)
    fig.savefig(pdf_path)
    plt.close(fig)
    return png_path, pdf_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", default="results/final_v1/oracle_sweep/oracle_sweep.csv")
    parser.add_argument("--output-dir", default="analysis/figures")
    args = parser.parse_args()
    print(*plot_oracle_sweep(args.input, args.output_dir), sep="\n")


if __name__ == "__main__":
    main()
