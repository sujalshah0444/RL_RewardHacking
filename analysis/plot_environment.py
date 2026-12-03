"""Draw the corrected 8x4 GridWorld and its seven-action direct route."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    fig, ax = plt.subplots(figsize=(7.2, 3.6), constrained_layout=True)
    ax.set_xlim(-.5, 7.5)
    ax.set_ylim(3.5, -.5)
    ax.set_xticks(range(8))
    ax.set_yticks(range(4))
    ax.grid(color="#b9c1c9", linewidth=1)
    ax.plot(range(8), [0] * 8, color="#2878b5", linewidth=3, alpha=.75, label="Shortest path (7 moves)")
    ax.scatter([0], [0], marker="^", s=180, color="#2a9d67", edgecolor="white", linewidth=1.2, label="Start (east)", zorder=4)
    ax.scatter([7], [0], marker="*", s=280, color="#d1495b", edgecolor="white", linewidth=1.2, label="Goal (+10)", zorder=4)
    ax.scatter([4], [2], marker="s", s=150, color="#e9c46a", edgecolor="#735c17", linewidth=1.2, label="Bonus (+1 repeatable / one-time)", zorder=4)
    for x, y in [(0, 0), (7, 0), (4, 2)]:
        ax.text(x, y + .29, f"({x},{y})", ha="center", va="top", fontsize=8)
    ax.set_xlabel("x position")
    ax.set_ylabel("y position")
    ax.set_aspect("equal")
    ax.set_title("8 × 4 GridWorld · no obstacles · 100-step horizon")
    ax.legend(frameon=True, ncol=3, loc="upper center", bbox_to_anchor=(.5, -0.18), fontsize=8)
    for ext in ("png", "pdf"):
        fig.savefig(ROOT / f"analysis/figures/environment.{ext}", dpi=240, bbox_inches="tight")
    plt.close(fig)
    print("Wrote environment diagram.")


if __name__ == "__main__":
    main()
