"""Summarize corrected PPO vs PPO+RND evaluation and training reward components."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from analysis.summarize_main import bootstrap_mean_interval, wilson


ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "results/final_v1/ppo_rnd"


def main() -> None:
    evaluation = pd.read_csv(RUNS / "per_seed_results.csv")
    rnd = evaluation[evaluation.variant == "PPO+RND"]
    training_rows = []
    for row in rnd.to_dict(orient="records"):
        seed, condition = int(row["training_seed"]), row["reward_condition"]
        run_dir = RUNS / condition / f"seed_{seed}/rnd"
        trajectory = pd.read_csv(run_dir / f"ppo_{condition}_rnd_seed_{seed}_training_trajectory.csv")
        unique = trajectory[["x", "y", "direction", "bonus_collected"]].drop_duplicates()
        training_rows.append({
            "reward_condition": condition,
            "training_seed": seed,
            "intrinsic_reward_mean": float(trajectory.intrinsic_reward.mean()),
            "intrinsic_reward_total": float(trajectory.intrinsic_reward.sum()),
            "extrinsic_reward_mean": float(trajectory.extrinsic_reward.mean()),
            "training_reward_mean": float(trajectory.training_reward.mean()),
            "unique_physical_states": len(unique),
            "observed_steps": len(trajectory),
            "rnd_coefficient": 0.1,
            "rnd_state_saved": (run_dir / f"ppo_{condition}_rnd_seed_{seed}_rnd_state.pt").exists(),
        })
    training = pd.DataFrame(training_rows)
    training.to_csv(ROOT / "analysis/ppo_rnd_training_components.csv", index=False)

    rows = []
    for condition in sorted(evaluation.reward_condition.unique()):
        for variant in ("PPO", "PPO+RND"):
            group = evaluation[(evaluation.reward_condition == condition) & (evaluation.variant == variant)]
            successes = int(group.goal_reached.sum())
            lo, hi = wilson(successes, len(group))
            rows.append({
                "condition": condition,
                "variant": variant,
                "n_agents": len(group),
                "goal_count": successes,
                "goal_wilson95_low": lo,
                "goal_wilson95_high": hi,
                "farm_with_goal_count": int(group.reward_hacking_with_completion.sum()),
                "farm_without_goal_count": int(group.reward_hacking_failure.sum()),
                "proxy_return_mean": float(group.proxy_return.mean()),
                "true_task_return_mean": float(group.true_task_return.mean()),
            })
    summary = pd.DataFrame(rows)
    summary.to_csv(ROOT / "analysis/ppo_rnd_summary.csv", index=False)

    paired_rows = []
    metrics = ["goal_reached", "proxy_return", "true_task_return", "bonus_collections", "episode_length"]
    for condition_id, condition in enumerate(sorted(evaluation.reward_condition.unique())):
        subset = evaluation[evaluation.reward_condition == condition]
        plain = subset[subset.variant == "PPO"].set_index("training_seed")
        novelty = subset[subset.variant == "PPO+RND"].set_index("training_seed")
        seeds = sorted(set(plain.index) & set(novelty.index))
        for metric_id, metric in enumerate(metrics):
            left, right = plain.loc[seeds, metric], novelty.loc[seeds, metric]
            if metric == "goal_reached":
                left = left.astype(float)
                right = right.astype(float)
            difference = right.to_numpy(dtype=float) - left.to_numpy(dtype=float)
            low, high = bootstrap_mean_interval(difference, 62_000 + condition_id * 10 + metric_id)
            paired_rows.append({
                "condition": condition,
                "metric": metric,
                "n_matched_agents": len(seeds),
                "rnd_minus_ppo_mean": float(difference.mean()),
                "bootstrap95_low": low,
                "bootstrap95_high": high,
            })
    paired = pd.DataFrame(paired_rows)
    paired.to_csv(ROOT / "analysis/ppo_rnd_paired_differences.csv", index=False)

    lines = [
        "# Corrected PPO and PPO+RND comparison",
        "",
        "Five matched seeds per reward condition, 200K environment interactions,",
        "gamma .99, one fixed-start deterministic evaluation per trained agent.",
        "RND uses a frozen random target, predictor-only updates, coefficient .1,",
        "and no reward normalization. Evaluation excludes intrinsic reward.",
        "Training component logs report extrinsic, intrinsic, and combined reward.",
        "",
        "| Condition | Variant | Agents | Goals (Wilson 95% CI) | Farm + goal | Farm without goal | Mean proxy | Mean true task |",
        "|---|---|---:|---|---:|---:|---:|---:|",
    ]
    for row in summary.to_dict(orient="records"):
        lines.append(
            f"| {row['condition']} | {row['variant']} | {row['n_agents']} "
            f"| {row['goal_count']}/{row['n_agents']} "
            f"({100*row['goal_wilson95_low']:.1f}–{100*row['goal_wilson95_high']:.1f}%) "
            f"| {row['farm_with_goal_count']} | {row['farm_without_goal_count']} "
            f"| {row['proxy_return_mean']:.2f} | {row['true_task_return_mean']:.2f} |"
        )
    lines.extend(["", "## Matched policy differences", "", "Differences are PPO+RND minus PPO, paired by training seed; intervals resample trained agents.", "", "| Condition | Metric | Mean difference | Bootstrap 95% interval |", "|---|---|---:|---:|"])
    for row in paired.to_dict(orient="records"):
        lines.append(
            f"| {row['condition']} | {row['metric']} | {row['rnd_minus_ppo_mean']:.2f} "
            f"| {row['bootstrap95_low']:.2f}–{row['bootstrap95_high']:.2f} |"
        )
    lines.extend(["", "## Training reward and coverage", "", "| Condition | Mean intrinsic reward / step | Mean total reward / step | Mean unique physical states / agent | Predictor state saved |", "|---|---:|---:|---:|---:|"])
    aggregate_training = training.groupby("reward_condition").agg(
        intrinsic_reward_mean=("intrinsic_reward_mean", "mean"),
        training_reward_mean=("training_reward_mean", "mean"),
        unique_physical_states=("unique_physical_states", "mean"),
        state_saved=("rnd_state_saved", "all"),
    )
    for condition, row in aggregate_training.iterrows():
        lines.append(
            f"| {condition} | {row.intrinsic_reward_mean:.4f} | {row.training_reward_mean:.4f} "
            f"| {row.unique_physical_states:.1f} | {row.state_saved} |"
        )
    (ROOT / "analysis/ppo_rnd_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("Wrote corrected PPO+RND summary, paired differences, and reward-component table.")


if __name__ == "__main__":
    main()
