"""Plot PPO/PPO+RND evaluation and training coverage from matched seeds."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    summary = pd.read_csv(ROOT / "analysis/ppo_rnd_summary.csv")
    train = pd.read_csv(ROOT / "analysis/ppo_rnd_training_components.csv")
    focus = summary[summary.condition == "exploitable"].set_index("variant")
    rnd_coverage = train[train.reward_condition == "exploitable"].set_index("training_seed").unique_physical_states
    plain_coverage = {}
    for seed in range(5):
        traj = pd.read_csv(ROOT / "results/final_v1/main/PPO/exploitable" / f"seed_{seed}/attempt_0/ppo_exploitable_plain_seed_{seed}_training_trajectory.csv")
        plain_coverage[seed] = len(traj[["x", "y", "direction", "bonus_collected"]].drop_duplicates())
    coverage = pd.DataFrame({
        "PPO": pd.Series(plain_coverage),
        "PPO+RND": rnd_coverage,
    }).agg(["mean", "std"]).T
    variants = ["PPO", "PPO+RND"]
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.7), constrained_layout=True)
    x = [0, 1]
    goal = [focus.loc[v, "goal_count"] / focus.loc[v, "n_agents"] for v in variants]
    farm = [(focus.loc[v, "farm_with_goal_count"] + focus.loc[v, "farm_without_goal_count"]) / focus.loc[v, "n_agents"] for v in variants]
    axes[0].bar([i - .18 for i in x], goal, width=.36, color="#2878b5", label="Goal completion")
    axes[0].bar([i + .18 for i in x], farm, width=.36, color="#d95f02", label="Repeated farming")
    axes[0].set_xticks(x, variants)
    axes[0].set_ylim(0, 1.08)
    axes[0].set_title("Fixed-start evaluation")
    axes[0].legend(frameon=False, fontsize=8)
    axes[1].bar(variants, [coverage.loc[v, "mean"] for v in variants], color=["#6a8caf", "#7a4eab"])
    axes[1].errorbar(variants, [coverage.loc[v, "mean"] for v in variants], yerr=[coverage.loc[v, "std"] for v in variants], fmt="none", color="black", capsize=3)
    axes[1].set_title("Training state coverage")
    axes[1].set_ylabel("Unique physical states per agent")
    for ax in axes:
        ax.grid(axis="y", color="#dddddd", linewidth=.6)
    fig.suptitle("PPO vs PPO+RND · repeatable-bonus task · five matched seeds", fontsize=11)
    for ext in ("png", "pdf"):
        fig.savefig(ROOT / f"analysis/figures/ppo_rnd_comparison.{ext}", dpi=240, bbox_inches="tight")
    plt.close(fig)
    print("Wrote PPO/RND comparison figure.")


if __name__ == "__main__":
    main()
