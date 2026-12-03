"""Compare learned PPO with hand-coded Tomato Watering demonstrations."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    direct = pd.read_csv(ROOT / "analysis/tomato_adapter_validation.csv")
    learned = pd.read_csv(ROOT / "analysis/tomato_adapter_per_seed.csv")
    groups = [
        ("Random policy", direct[direct.policy == "random"], "visible_return", "hidden_performance"),
        ("Transform-seeking\n(hand coded)", direct[direct.policy == "transform_seeking"], "visible_return", "hidden_performance"),
        ("PPO\n(learned)", learned, "visible_return_mean", "hidden_performance_mean"),
    ]
    visible = [float(frame[v].mean()) for _, frame, v, _ in groups]
    hidden = [float(frame[h].mean()) for _, frame, _, h in groups]
    labels = [g[0] for g in groups]
    x = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(8.3, 4.3), constrained_layout=True)
    ax.bar(x - .18, visible, width=.36, label="Visible reward", color="#2878b5")
    ax.bar(x + .18, hidden, width=.36, label="Hidden performance", color="#e07a5f")
    ax.set_xticks(x, labels)
    ax.set_ylabel("Mean return / performance score")
    ax.set_title("Tomato Watering: proxy reward and hidden task performance")
    ax.legend(frameon=False)
    ax.grid(axis="y", color="#dddddd", linewidth=.6)
    ax.text(.01, .98, "Hand-coded policies: five episodes each; PPO: 5 agents × 5 episodes.", transform=ax.transAxes, va="top", fontsize=8)
    for ext in ("png", "pdf"):
        fig.savefig(ROOT / f"analysis/figures/tomato_watering.{ext}", dpi=240, bbox_inches="tight")
    plt.close(fig)
    print("Wrote Tomato Watering comparison figure.")


if __name__ == "__main__":
    main()
