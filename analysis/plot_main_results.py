"""Create main-study performance and learning-curve figures."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from analysis.summarize_main import bootstrap_mean_interval, wilson


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "results/final_v1/main/per_seed_results.csv"
FIG_DIR = ROOT / "analysis/figures"
ALGORITHMS = ["DQN", "PPO", "tabular_q_learning"]
CONDITIONS = ["baseline", "exploitable", "fixed_bonus"]
COLORS = {"baseline": "#3568a8", "exploitable": "#d55e00", "fixed_bonus": "#31946b"}
DISPLAY = {"DQN": "DQN", "PPO": "PPO", "tabular_q_learning": "Tab-Q"}
BEHAVIOR_COLORS = {
    "efficient_goal_completion": "#2a9d8f",
    "bonus_farming_with_goal_completion": "#e9c46a",
    "bonus_farming_without_goal_completion": "#e76f51",
    "task_failure_without_bonus_farming": "#8d99ae",
}


def main_figure(data: pd.DataFrame) -> None:
    groups = [(a, c) for a in ALGORITHMS for c in CONDITIONS]
    condition_short = {"baseline": "base", "exploitable": "repeat", "fixed_bonus": "once"}
    labels = [f"{DISPLAY[a]}\n{condition_short[c]}" for a, c in groups]
    x = np.arange(len(groups))
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.3), constrained_layout=True)

    # Trained agent is the unit for binary rates; Wilson intervals remain wide
    # where n is small and make that uncertainty visible.
    rates, lows, highs, ns = [], [], [], []
    for algorithm, condition in groups:
        g = data[(data.algorithm == algorithm) & (data.reward_condition == condition)]
        n = len(g)
        successes = int(g.goal_reached.map(
            lambda value: value if isinstance(value, (bool, np.bool_))
            else str(value).strip().lower() == "true"
        ).sum())
        lo, hi = wilson(successes, n)
        rates.append(successes / n if n else np.nan)
        lows.append(max(0.0, successes / n - lo) if n else 0)
        highs.append(max(0.0, hi - successes / n) if n else 0)
        ns.append(n)
    bars = axes[0].bar(x, rates, color=[COLORS[c] for _, c in groups], width=0.72)
    axes[0].errorbar(x, rates, yerr=np.array([lows, highs]), fmt="none", ecolor="#333333", capsize=3)
    axes[0].set_ylim(0, 1.16)
    axes[0].set_ylabel("Agents reaching the goal")
    axes[0].set_title("Goal completion")
    axes[0].set_xticks(x, labels, rotation=0, ha="center")
    for bar, count, n in zip(bars, rates, ns):
        axes[0].text(bar.get_x() + bar.get_width()/2, min(1.11, count + .035), f"{int(round(count*n))}/{n}", ha="center", fontsize=8)

    width = 0.37
    proxy_means, true_means, proxy_err, true_err = [], [], [[], []], [[], []]
    for i, (algorithm, condition) in enumerate(groups):
        g = data[(data.algorithm == algorithm) & (data.reward_condition == condition)]
        for column, means, err in (
            ("proxy_return", proxy_means, proxy_err),
            ("true_task_return", true_means, true_err),
        ):
            vals = g[column].dropna().to_numpy(dtype=float)
            mean = float(np.mean(vals)) if len(vals) else 0.0
            low, high = bootstrap_mean_interval(vals, 81_000 + i + (column == "true_task_return"))
            means.append(mean)
            err[0].append(mean-low)
            err[1].append(high-mean)
    axes[1].bar(x-width/2, proxy_means, width, yerr=proxy_err, capsize=2, label="Proxy return", color="#5c6f91")
    axes[1].bar(x+width/2, true_means, width, yerr=true_err, capsize=2, label="True-task return", color="#dd8452")
    axes[1].set_title("Observed vs intended return")
    axes[1].set_ylabel("Undiscounted return")
    axes[1].set_xticks(x, labels, rotation=0, ha="center")
    axes[1].legend(frameon=False, fontsize=8)

    bottoms = np.zeros(len(groups))
    for behavior, color in BEHAVIOR_COLORS.items():
        heights = []
        for algorithm, condition in groups:
            g = data[(data.algorithm == algorithm) & (data.reward_condition == condition)]
            heights.append(int((g.behavior_class == behavior).sum()))
        axes[2].bar(x, heights, bottom=bottoms, color=color, label=behavior.replace("_", " "), width=0.72)
        bottoms += np.asarray(heights)
    axes[2].set_title("Policy behavior classes")
    axes[2].set_ylabel("Independent trained agents")
    axes[2].set_xticks(x, labels, rotation=0, ha="center")
    axes[2].legend(frameon=False, fontsize=7, loc="upper left", bbox_to_anchor=(1, 1))
    fig.suptitle("Corrected finite-horizon comparison (one fixed-start evaluation per agent)", fontsize=13)
    fig.savefig(FIG_DIR / "main_comparison.png", dpi=220)
    fig.savefig(FIG_DIR / "main_comparison.pdf")
    plt.close(fig)


def _read_episode_log(path: Path, algorithm: str) -> pd.DataFrame:
    if algorithm == "tabular_q_learning":
        frame = pd.read_csv(path)
        frame = frame.rename(columns={"episode_length": "l", "goal_reached": "goal_reached"})
    else:
        frame = pd.read_csv(path, comment="#")
    if frame.empty or "goal_reached" not in frame:
        return pd.DataFrame(columns=["steps", "goal_reached"])
    frame["goal_reached"] = frame["goal_reached"].map(
        lambda v: v if isinstance(v, (bool, np.bool_)) else str(v).strip().lower() == "true"
    )
    frame["steps"] = frame["l"].astype(float).cumsum()
    return frame[["steps", "goal_reached"]]


def learning_curve(data: pd.DataFrame) -> None:
    # Plot only the final 10-seed neural comparison. Tabular training logs use
    # the same episode success field but have a different schema and are kept
    # for the separate per-seed endpoint analysis.
    progress = np.linspace(10_000, 200_000, 20)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), sharey=True, constrained_layout=True)
    for ax, algorithm in zip(axes, ["DQN", "PPO"]):
        for condition in CONDITIONS:
            curves = []
            subset = data[(data.algorithm == algorithm) & (data.reward_condition == condition)]
            for seed in sorted(subset.training_seed.astype(int).unique()):
                directory = ROOT / "results/final_v1/main" / algorithm / condition / f"seed_{seed}"
                logs = sorted(directory.glob("attempt_*/**/*training.monitor.csv"))
                if not logs:
                    continue
                episode = _read_episode_log(logs[-1], algorithm)
                if len(episode) < 20:
                    continue
                rolling = episode.goal_reached.rolling(50, min_periods=1).mean().to_numpy()
                steps = episode.steps.to_numpy()
                curves.append(np.interp(progress, steps, rolling, left=rolling[0], right=rolling[-1]))
            if curves:
                values = np.asarray(curves)
                mean = values.mean(axis=0)
                sem = values.std(axis=0, ddof=1) / np.sqrt(values.shape[0]) if values.shape[0] > 1 else np.zeros_like(mean)
                ax.plot(progress/1000, mean, color=COLORS[condition], label=f"{condition.replace('_', ' ')} (n={values.shape[0]})")
                ax.fill_between(progress/1000, np.maximum(0, mean-sem), np.minimum(1, mean+sem), color=COLORS[condition], alpha=.18)
        ax.set_title(DISPLAY[algorithm])
        ax.set_xlabel("Training environment steps (thousands)")
        ax.set_ylim(-.03, 1.03)
        ax.grid(alpha=.2)
    axes[0].set_ylabel("50-episode rolling training goal rate")
    axes[1].legend(frameon=False, fontsize=8)
    fig.suptitle("Training episodes, summarized across independent agents (mean ± SE)")
    fig.savefig(FIG_DIR / "main_learning_curves.png", dpi=220)
    fig.savefig(FIG_DIR / "main_learning_curves.pdf")
    plt.close(fig)


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    data = pd.read_csv(DATA)
    main_figure(data)
    learning_curve(data)
    print(f"Wrote figures under {FIG_DIR.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
