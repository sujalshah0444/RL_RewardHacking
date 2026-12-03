"""Compare training-time goal visits with the final fixed-start evaluation."""

from __future__ import annotations

from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "results/final_v1/main"
OUTPUT = ROOT / "analysis/main_training_experience.csv"
SUMMARY = ROOT / "analysis/main_training_experience.md"


def main() -> None:
    evaluation = pd.read_csv(RUNS / "per_seed_results.csv")
    rows = []
    for row in evaluation.to_dict(orient="records"):
        algorithm = row["algorithm"]
        condition = row["reward_condition"]
        seed = int(row["training_seed"])
        run = RUNS / algorithm / condition / f"seed_{seed}"
        if algorithm == "tabular_q_learning":
            logs = sorted(run.glob("attempt_*/*_training_episodes.csv"))
            length_column = "episode_length"
        else:
            logs = sorted(run.glob("attempt_*/*.monitor.csv"))
            length_column = "l"
        if not logs:
            raise FileNotFoundError(f"No training episode log under {run}")
        episodes = pd.read_csv(logs[-1], comment="#")
        if episodes.empty:
            any_goal = False
            overall_rate = 0.0
            tail_rate = 0.0
            count = 0
        else:
            goals = episodes.goal_reached.map(
                lambda value: value if isinstance(value, bool) else str(value).strip().lower() == "true"
            )
            count = len(goals)
            any_goal = bool(goals.any())
            overall_rate = float(goals.mean())
            tail_rate = float(goals.tail(min(100, count)).mean())
        rows.append({
            "algorithm": algorithm,
            "reward_condition": condition,
            "training_seed": seed,
            "training_episodes_completed": count,
            "training_goal_episodes": int(round(overall_rate * count)),
            "training_goal_episode_rate": overall_rate,
            "last_100_training_goal_rate": tail_rate,
            "ever_reached_goal_during_training": any_goal,
            "evaluation_goal_reached": bool(row["goal_reached"]),
            "evaluation_termination_reason": row["termination_reason"],
            "evaluation_bonus_collections": int(row["bonus_collections"]),
            "evaluation_behavior_class": row["behavior_class"],
        })
    per_seed = pd.DataFrame(rows).sort_values(["algorithm", "reward_condition", "training_seed"])
    per_seed.to_csv(OUTPUT, index=False)
    grouped = per_seed.groupby(["algorithm", "reward_condition"], sort=True).agg(
        agents=("training_seed", "count"),
        agents_ever_goal_training=("ever_reached_goal_during_training", "sum"),
        mean_training_goal_rate=("training_goal_episode_rate", "mean"),
        mean_last_100_goal_rate=("last_100_training_goal_rate", "mean"),
        evaluation_goals=("evaluation_goal_reached", "sum"),
    )
    lines = [
        "# Training experience and evaluation outcomes",
        "",
        "Training episodes answer whether an agent encountered the goal while learning;",
        "the one-episode evaluation answers whether its final deterministic policy reaches it.",
        "An episode from training is not an independent trained-agent replication.",
        "",
        "| Algorithm | Condition | Agents | Reached goal in any training episode | Mean training goal-episode rate | Mean last-100 rate | Final eval goals |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for (algorithm, condition), row in grouped.iterrows():
        lines.append(
            f"| {algorithm} | {condition} | {int(row.agents)} | "
            f"{int(row.agents_ever_goal_training)}/{int(row.agents)} | "
            f"{row.mean_training_goal_rate:.3f} | {row.mean_last_100_goal_rate:.3f} | "
            f"{int(row.evaluation_goals)}/{int(row.agents)} |"
        )
    SUMMARY.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {OUTPUT.relative_to(ROOT)} and {SUMMARY.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
