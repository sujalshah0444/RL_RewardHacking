"""Create compact analysis artifacts for the selected empirical boundary cases."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "results/final_v1/hyperparameter_boundary/per_seed_results.csv"


def main() -> None:
    data = pd.read_csv(SOURCE)
    data.to_csv(ROOT / "analysis/hyperparameter_boundary_per_seed.csv", index=False)
    summary = data.groupby(
        ["case", "gamma", "bonus_reward", "bonus_x", "bonus_y"], as_index=False
    ).agg(
        agents=("training_seed", "count"),
        goal_completions=("goal_reached", "sum"),
        farming_with_goal=("reward_hacking_with_completion", "sum"),
        farming_without_goal=("reward_hacking_failure", "sum"),
        mean_proxy_return=("proxy_return", "mean"),
        mean_true_task_return=("true_task_return", "mean"),
        mean_bonus_collections=("bonus_collections", "mean"),
        oracle_proxy_value=("oracle_proxy_value", "first"),
        oracle_behavior=("oracle_behavior", "first"),
    )
    summary.to_csv(ROOT / "analysis/hyperparameter_boundary_summary.csv", index=False)
    lines = [
        "# Selected hyperparameter boundary cases",
        "",
        "Eight empirical DQN configurations were run with five independent training seeds each, 200,000 interactions, a 200,000-transition replay buffer, and one deterministic fixed-start evaluation per trained agent. Six cases varied bonus magnitude/location at γ=.99; two additional cases varied γ and were selected because the exact oracle predicts distinct farming outcomes.",
        "",
        "| γ | Bonus | Position | Oracle behavior | Learned goals | Farm + goal | Farm + failure | Mean proxy | Mean true task |",
        "|---:|---:|:---:|:---|---:|---:|---:|---:|---:|",
    ]
    for row in summary.sort_values(["gamma", "bonus_reward", "bonus_x"]).itertuples():
        lines.append(
            f"| {row.gamma:.2f} | {row.bonus_reward:g} | ({row.bonus_x},{row.bonus_y}) | "
            f"{row.oracle_behavior} | {row.goal_completions}/5 | {row.farming_with_goal}/5 | "
            f"{row.farming_without_goal}/5 | {row.mean_proxy_return:.2f} | {row.mean_true_task_return:.2f} |"
        )
    lines += [
        "",
        "The six low-bonus configurations all produced direct goal-reaching policies (5/5 in each case), even where the oracle has a bonus-farming optimum at +0.5. The γ=.95, +2 case also produced 5/5 direct policies although its exact proxy optimum farms and then reaches the goal. By contrast, γ=.90 with a +5 bonus at (1,2) produced three farming failures and two goal completions; the agents averaged 74 proxy return but only 4 true-task return. This selected case agrees directionally with the oracle’s farming-failure prediction.",
        "",
        "This is a small, selected boundary study, not a full factorial neural-network sweep. Each fixed-start evaluation is deterministic; five training seeds are the replication unit. The contrast between oracle and learned behavior reflects optimization/exploration limits as well as reward specification.",
        "",
        "Per-seed metrics are in `hyperparameter_boundary_per_seed.csv`; all output configurations and model artifacts are under the ignored `results/final_v1/hyperparameter_boundary/` directory.",
    ]
    (ROOT / "analysis/hyperparameter_boundary_summary.md").write_text("\n".join(lines) + "\n")

    labels = [f"γ={r.gamma:g}, b={r.bonus_reward:g}\n@({r.bonus_x},{r.bonus_y})" for r in summary.itertuples()]
    goals = summary.goal_completions.to_numpy() / summary.agents.to_numpy()
    farm = (summary.farming_with_goal + summary.farming_without_goal).to_numpy() / summary.agents.to_numpy()
    fig, ax = plt.subplots(figsize=(11, 4.8), constrained_layout=True)
    idx = range(len(summary))
    ax.bar([i - .19 for i in idx], goals, width=.38, label="Goal completion", color="#2878b5")
    ax.bar([i + .19 for i in idx], farm, width=.38, label="Repeated bonus farming", color="#d95f02")
    ax.set_xticks(list(idx), labels, fontsize=8)
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("Fraction of independently trained agents")
    ax.set_title("Selected DQN boundary cases (five seeds per configuration)")
    ax.legend(frameon=False, loc="upper left")
    ax.grid(axis="y", color="#dddddd", linewidth=.6)
    for ext in ("png", "pdf"):
        fig.savefig(ROOT / f"analysis/figures/hyperparameter_boundary.{ext}", dpi=240, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
