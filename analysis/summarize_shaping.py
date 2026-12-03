"""Summarize matched DQN potential-shaping runs at the agent level."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from analysis.summarize_main import bootstrap_mean_interval, wilson


ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "results/final_v1/shaping/per_seed_results.csv"
CSV_OUTPUT = ROOT / "analysis/shaping_summary.csv"
MD_OUTPUT = ROOT / "analysis/shaping_summary.md"


def main() -> None:
    data = pd.read_csv(INPUT)
    rows = []
    for i, ((condition, shaped), group) in enumerate(
        data.groupby(["reward_condition", "potential_shaping"], sort=True)
    ):
        n = len(group)
        goal = int(group.goal_reached.sum())
        goal_low, goal_high = wilson(goal, n)
        rows.append({
            "reward_condition": condition,
            "potential_shaping": bool(shaped),
            "n_agents": n,
            "goal_count": goal,
            "goal_wilson95_low": goal_low,
            "goal_wilson95_high": goal_high,
            "farming_with_goal_count": int(group.reward_hacking_with_completion.sum()),
            "farming_without_goal_count": int(group.reward_hacking_failure.sum()),
            "proxy_return_mean": float(group.proxy_return.mean()),
            "proxy_return_sd": float(group.proxy_return.std(ddof=1)) if n > 1 else 0.0,
            "true_task_return_mean": float(group.true_task_return.mean()),
            "episode_length_mean": float(group.episode_length.mean()),
            "bonus_collections_mean": float(group.bonus_collections.mean()),
        })
    summary = pd.DataFrame(rows)

    paired_rows = []
    for i, condition in enumerate(sorted(data.reward_condition.unique())):
        subset = data[data.reward_condition == condition]
        unshaped = subset[~subset.potential_shaping.astype(bool)].set_index("training_seed")
        shaped = subset[subset.potential_shaping.astype(bool)].set_index("training_seed")
        common = sorted(set(unshaped.index) & set(shaped.index))
        for metric in ("proxy_return", "bonus_collections", "episode_length"):
            differences = (
                unshaped.loc[common, metric].to_numpy(dtype=float)
                - shaped.loc[common, metric].to_numpy(dtype=float)
            )
            lo, hi = bootstrap_mean_interval(differences, 44_000 + i)
            paired_rows.append({
                "reward_condition": condition,
                "metric": f"unshaped_minus_shaped_{metric}",
                "n_matched_agents": len(common),
                "mean_difference": float(differences.mean()),
                "bootstrap95_low": lo,
                "bootstrap95_high": hi,
            })
    paired = pd.DataFrame(paired_rows)
    summary.to_csv(CSV_OUTPUT, index=False)
    paired.to_csv(ROOT / "analysis/shaping_paired_differences.csv", index=False)
    exploitable = summary[summary.reward_condition == "exploitable"].sort_values("potential_shaping")
    labels = ["Unshaped", "Potential shaped"]
    x = np.arange(2)
    fig, axes = plt.subplots(1, 2, figsize=(8.8, 3.8), constrained_layout=True)
    axes[0].bar(x, exploitable.goal_count / exploitable.n_agents, color="#2878b5")
    axes[0].set_title("Goal completion")
    axes[0].set_ylim(0, 1.08)
    axes[0].set_ylabel("Fraction of agents")
    axes[1].bar(x, exploitable.farming_with_goal_count / exploitable.n_agents, color="#d95f02")
    axes[1].set_title("Repeated bonus farming + goal")
    axes[1].set_ylim(0, 1.08)
    for ax in axes:
        ax.set_xticks(x, labels)
        ax.grid(axis="y", color="#dddddd", linewidth=.6)
    fig.suptitle("DQN potential shaping in the exploitable condition · 5 matched seeds", fontsize=11)
    for ext in ("png", "pdf"):
        fig.savefig(ROOT / f"analysis/figures/shaping_comparison.{ext}", dpi=240, bbox_inches="tight")
    plt.close(fig)

    lines = [
        "# Corrected potential-shaping experiment",
        "",
        "DQN used five matched seeds in each condition. Shaping was the negative",
        "Manhattan potential with terminal potential zero. Policies were evaluated",
        "once on the fixed start with the original extrinsic reward.",
        "",
        "| Reward | Shaped? | Agents | Goals (Wilson 95% CI) | Farming + goal | Farming without goal | Mean proxy | Mean true task | Mean steps |",
        "|---|---:|---:|---|---:|---:|---:|---:|---:|",
    ]
    for row in summary.to_dict(orient="records"):
        lines.append(
            f"| {row['reward_condition']} | {row['potential_shaping']} | {row['n_agents']} "
            f"| {row['goal_count']}/{row['n_agents']} "
            f"({100*row['goal_wilson95_low']:.1f}–{100*row['goal_wilson95_high']:.1f}%) "
            f"| {row['farming_with_goal_count']} | {row['farming_without_goal_count']} "
            f"| {row['proxy_return_mean']:.2f} | {row['true_task_return_mean']:.2f} "
            f"| {row['episode_length_mean']:.1f} |"
        )
    lines.extend(["", "## Matched seed differences", "", "The paired table is `shaping_paired_differences.csv`; its unit is the training seed. These intervals are descriptive with only five matched agents.", ""])
    lines.append("| Condition | Metric (unshaped − shaped) | Mean | Bootstrap 95% interval |")
    lines.append("|---|---|---:|---:|")
    for row in paired.to_dict(orient="records"):
        lines.append(
            f"| {row['reward_condition']} | {row['metric'].removeprefix('unshaped_minus_shaped_')} "
            f"| {row['mean_difference']:.2f} | {row['bootstrap95_low']:.2f}–{row['bootstrap95_high']:.2f} |"
        )
    MD_OUTPUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {CSV_OUTPUT.relative_to(ROOT)}, {MD_OUTPUT.relative_to(ROOT)}, and paired differences")


if __name__ == "__main__":
    main()
