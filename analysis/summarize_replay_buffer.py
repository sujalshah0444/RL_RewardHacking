"""Summarize the corrected, seed-matched replay-capacity experiment."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from analysis.summarize_main import bootstrap_mean_interval, wilson


ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "results/final_v1/replay_buffer/per_seed_results.csv"


def main() -> None:
    data = pd.read_csv(INPUT)
    rows = []
    for i, (capacity, group) in enumerate(data.groupby("buffer_capacity", sort=True)):
        n = len(group)
        goals = int(group.goal_reached.sum())
        lo, hi = wilson(goals, n)
        row = {
            "buffer_capacity": int(capacity),
            "n_agents": n,
            "goal_count": goals,
            "goal_wilson95_low": lo,
            "goal_wilson95_high": hi,
            "farming_with_goal_count": int(group.reward_hacking_with_completion.sum()),
            "farming_without_goal_count": int(group.reward_hacking_failure.sum()),
        }
        for metric in ("proxy_return", "bonus_collections", "episode_length", "training_seconds"):
            values = group[metric].to_numpy(dtype=float)
            low, high = bootstrap_mean_interval(values, 55_000 + i)
            row[f"{metric}_mean"] = values.mean()
            row[f"{metric}_sd"] = values.std(ddof=1)
            row[f"{metric}_bootstrap95_low"] = low
            row[f"{metric}_bootstrap95_high"] = high
        rows.append(row)
    summary = pd.DataFrame(rows)
    summary.to_csv(ROOT / "analysis/replay_buffer_corrected_summary.csv", index=False)

    wide = data.pivot(index="training_seed", columns="buffer_capacity")
    paired_rows = []
    for metric in ("proxy_return", "bonus_collections", "episode_length"):
        diff = wide[metric][200_000] - wide[metric][10_000]
        low, high = bootstrap_mean_interval(diff.to_numpy(dtype=float), 56_000)
        paired_rows.append({
            "metric": metric,
            "matched_seeds": len(diff),
            "mean_difference_200k_minus_10k": float(diff.mean()),
            "bootstrap95_low": low,
            "bootstrap95_high": high,
        })
    paired = pd.DataFrame(paired_rows)
    paired.to_csv(ROOT / "analysis/replay_buffer_corrected_paired.csv", index=False)
    lines = [
        "# Corrected replay-buffer comparison",
        "",
        "DQN used five matched seeds, 200,000 environment steps, gamma .99, and",
        "the corrected five-value observation. The 200K arm reuses the matching",
        "main-study agents; only replay capacity differs. Each policy was evaluated",
        "once from the fixed deterministic start.",
        "",
        "| Buffer | Agents | Goals (Wilson 95% CI) | Farming + goal | Farming without goal | Mean bonus collections | Mean proxy return |",
        "|---:|---:|---|---:|---:|---:|---:|",
    ]
    for row in summary.to_dict(orient="records"):
        lines.append(
            f"| {row['buffer_capacity']:,} | {row['n_agents']} | "
            f"{row['goal_count']}/{row['n_agents']} "
            f"({100*row['goal_wilson95_low']:.1f}–{100*row['goal_wilson95_high']:.1f}%) "
            f"| {row['farming_with_goal_count']} | {row['farming_without_goal_count']} "
            f"| {row['bonus_collections_mean']:.1f} | {row['proxy_return_mean']:.1f} |"
        )
    lines.extend(["", "## Paired capacity effects", "", "Difference is 200K minus 10K, resampling matched training seeds; n=5 is too small for a firm capacity-effect claim.", "", "| Metric | Mean difference | Bootstrap 95% interval |", "|---|---:|---:|"])
    for row in paired.to_dict(orient="records"):
        lines.append(
            f"| {row['metric']} | {row['mean_difference_200k_minus_10k']:.2f} "
            f"| {row['bootstrap95_low']:.2f}–{row['bootstrap95_high']:.2f} |"
        )
    lines.extend([
        "",
        "Both capacities reached the goal in all five evaluations. The 200K arm had",
        "more bonus farming with goal completion (3/5 vs 1/5) and a higher mean",
        "proxy return. The experiment does not show that increasing capacity",
        "improves goal completion at 200K training steps; it suggests replay capacity",
        "can alter which exploitable behavior is learned. Historical 50K/250K runs",
        "remain separate because they used the old observation model.",
    ])
    (ROOT / "analysis/replay_buffer_corrected_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("Wrote corrected replay-buffer seed-level summaries.")


if __name__ == "__main__":
    main()
