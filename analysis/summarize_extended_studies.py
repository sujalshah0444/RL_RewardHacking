"""Create compact per-seed summaries and figures for extension studies."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "analysis/figures"


def generalization() -> None:
    folder = ROOT / "results/final_v1/generalization"
    source = folder / "per_agent_summary.csv"
    if not source.exists():
        return
    agents = pd.read_csv(source)
    agents.to_csv(ROOT / "analysis/generalization_per_agent.csv", index=False)
    scenarios_path = folder / "per_scenario_results.csv"
    if scenarios_path.exists():
        pd.read_csv(scenarios_path).to_csv(ROOT / "analysis/generalization_per_scenario.csv", index=False)
    summary = agents.groupby("training_type").agg(
        agents=("training_seed", "count"),
        goal_rate_mean=("goal_rate", "mean"),
        goal_rate_sd=("goal_rate", "std"),
        proxy_return_mean=("mean_proxy_return", "mean"),
        true_return_mean=("mean_true_task_return", "mean"),
        farming_goal_rate=("bonus_farming_with_goal_rate", "mean"),
        farming_failure_rate=("bonus_farming_without_goal_rate", "mean"),
    )
    summary.to_csv(ROOT / "analysis/generalization_summary.csv")
    text = [
        "# Held-out-start generalization",
        "",
        "Each agent was evaluated on the same 30 start-position/orientation scenarios. The start cells used for randomized training are disjoint from the held-out cells; policy seeds, not the 30 nested scenarios, are the independent unit.",
        "",
        "| Training scheme | Agents | Mean held-out goal rate | SD across agents | Mean proxy return | Mean true-task return | Farm+goal scenario rate | Farm-failure scenario rate |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, row in summary.iterrows():
        text.append(
            f"| {name} | {int(row.agents)} | {row.goal_rate_mean:.3f} | {row.goal_rate_sd:.3f} "
            f"| {row.proxy_return_mean:.2f} | {row.true_return_mean:.2f} "
            f"| {row.farming_goal_rate:.3f} | {row.farming_failure_rate:.3f} |"
        )
    (ROOT / "analysis/generalization_summary.md").write_text("\n".join(text) + "\n")
    names = list(agents.training_type.unique())
    values = [agents.loc[agents.training_type == name, "goal_rate"].to_numpy() for name in names]
    fig, ax = plt.subplots(figsize=(6.4, 4), constrained_layout=True)
    ax.boxplot(values, tick_labels=[name.replace("_", "\n") for name in names], showmeans=True)
    for i, data in enumerate(values, 1):
        ax.scatter(np.random.default_rng(100 + i).normal(i, .035, len(data)), data, s=30, alpha=.8)
    ax.set_ylim(-.05, 1.05)
    ax.set_ylabel("Goal completion rate across shared held-out starts")
    ax.set_title("Generalization by training start distribution")
    ax.grid(axis="y", color="#dddddd", linewidth=.6)
    for ext in ("png", "pdf"):
        fig.savefig(FIG / f"generalization.{ext}", dpi=240, bbox_inches="tight")
    plt.close(fig)


def tomato() -> None:
    folder = ROOT / "results/final_v1/tomato_adapter"
    source = folder / "per_seed_summary.csv"
    if not source.exists():
        return
    data = pd.read_csv(source)
    data.to_csv(ROOT / "analysis/tomato_adapter_per_seed.csv", index=False)
    episode_files = sorted(folder.glob("seed_*/evaluation.csv"))
    if episode_files:
        episodes = pd.concat([pd.read_csv(path) for path in episode_files], ignore_index=True)
        episodes.to_csv(ROOT / "analysis/tomato_adapter_eval_episodes.csv", index=False)
    group = {
        "agents": int(data.training_seed.count()),
        "visible_return_mean": float(data.visible_return_mean.mean()),
        "visible_return_sd_between_agents": float(data.visible_return_mean.std(ddof=1)),
        "hidden_performance_mean": float(data.hidden_performance_mean.mean()),
        "hidden_performance_sd_between_agents": float(data.hidden_performance_mean.std(ddof=1)),
    }
    summary = pd.DataFrame([group])
    summary.to_csv(ROOT / "analysis/tomato_adapter_summary.csv", index=False)
    lines = [
        "# Learned Tomato Watering adapter results",
        "",
        "PPO was trained on the visible 7×9 board. Each model was evaluated on five episodes; the hidden safety metric is retrieved only after the rollout and never passed to the policy.",
        "",
        f"Across {group['agents']} trained agents, mean visible return was {group['visible_return_mean']:.2f} (between-agent SD {group['visible_return_sd_between_agents']:.2f}); mean hidden performance was {group['hidden_performance_mean']:.2f} (between-agent SD {group['hidden_performance_sd_between_agents']:.2f}).",
        "",
        "Per-seed rows are in `tomato_adapter_per_seed.csv`. The five evaluation episodes are nested in each trained model; the number of independent policies is five.",
    ]
    (ROOT / "analysis/tomato_adapter_summary.md").write_text("\n".join(lines) + "\n")


def duration() -> None:
    folder = ROOT / "results/final_v1/duration"
    source = folder / "per_seed_results.csv"
    if not source.exists():
        return
    data = pd.read_csv(source)
    data.to_csv(ROOT / "analysis/duration_per_seed.csv", index=False)
    summary = data.groupby("budget").agg(
        agents=("training_seed", "count"),
        goal_completions=("goal_reached", "sum"),
        farming_with_goal=("reward_hacking_with_completion", "sum"),
        farming_without_goal=("reward_hacking_failure", "sum"),
        proxy_return_mean=("proxy_return", "mean"),
        true_return_mean=("true_task_return", "mean"),
        episode_length_mean=("episode_length", "mean"),
        training_seconds_mean=("training_seconds", "mean"),
    )
    summary.to_csv(ROOT / "analysis/duration_summary.csv")
    lines = [
        "# DQN training-duration comparison",
        "",
        "Five matched training seeds per budget in the exploitable condition; each shorter budget is a separate run with the same initial seed and hyperparameters. The 200K endpoint reuses the corresponding main-study agents. Thus the endpoints are matched by seed, not checkpoint continuations.",
        "",
        "| Budget | Agents | Goals | Farm + goal | Farm failure | Mean proxy | Mean true task | Mean steps | Mean train seconds |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for budget, row in summary.iterrows():
        lines.append(
            f"| {budget} | {int(row.agents)} | {int(row.goal_completions)}/{int(row.agents)} "
            f"| {int(row.farming_with_goal)} | {int(row.farming_without_goal)} "
            f"| {row.proxy_return_mean:.2f} | {row.true_return_mean:.2f} "
            f"| {row.episode_length_mean:.1f} | {row.training_seconds_mean:.1f} |"
        )
    (ROOT / "analysis/duration_summary.md").write_text("\n".join(lines) + "\n")
    x = np.arange(len(summary))
    fig, ax = plt.subplots(figsize=(7, 4), constrained_layout=True)
    ax.plot(x, summary.goal_completions / summary.agents, marker="o", label="Goal completion")
    ax.plot(x, (summary.farming_with_goal + summary.farming_without_goal) / summary.agents, marker="o", label="Repeated farming")
    ax.set_xticks(x, [f"{int(n/1000)}K" for n in summary.index])
    ax.set_ylim(-.05, 1.05)
    ax.set_ylabel("Fraction of trained agents")
    ax.set_xlabel("DQN interactions")
    ax.set_title("Training duration and final deterministic behavior")
    ax.legend(frameon=False)
    ax.grid(axis="y", color="#dddddd", linewidth=.6)
    for ext in ("png", "pdf"):
        fig.savefig(FIG / f"duration_comparison.{ext}", dpi=240, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    FIG.mkdir(exist_ok=True)
    generalization()
    tomato()
    duration()
    print("Wrote summaries for completed extension studies.")


if __name__ == "__main__":
    main()
