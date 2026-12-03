"""Summarize the matched experiment at the trained-agent replication level.

Usage: python -m analysis.summarize_main

The input is the resumable runner's per-seed file. Binary confidence intervals
use Wilson intervals over independent trained agents. Continuous intervals use
a deterministic percentile bootstrap over agents (episodes are not resampled).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.value_iteration import solve


ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "results/final_v1/main/per_seed_results.csv"
CSV_OUTPUT = ROOT / "analysis/main_comparison_summary.csv"
MD_OUTPUT = ROOT / "analysis/main_comparison_summary.md"


def wilson(successes: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if n == 0:
        return float("nan"), float("nan")
    p = successes / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return max(0.0, center - half), min(1.0, center + half)


def bootstrap_mean_interval(values: np.ndarray, seed: int, draws: int = 20_000) -> tuple[float, float]:
    if len(values) == 0:
        return float("nan"), float("nan")
    if len(values) == 1:
        return float(values[0]), float(values[0])
    rng = np.random.default_rng(seed)
    sample_idx = rng.integers(0, len(values), size=(draws, len(values)))
    means = values[sample_idx].mean(axis=1)
    lo, hi = np.quantile(means, [0.025, 0.975])
    return float(lo), float(hi)


def summarize(input_path: Path = INPUT) -> pd.DataFrame:
    data = pd.read_csv(input_path)
    key = ["algorithm", "reward_condition", "training_seed"]
    if data.duplicated(key).any():
        raise ValueError("Duplicate trained agents in per_seed_results.csv")
    expected = {"DQN", "PPO", "tabular_q_learning"}
    if not set(data.algorithm).issubset(expected):
        raise ValueError("Unexpected algorithm in input")
    proxy_oracles = {
        condition: solve(condition, gamma=0.99, bonus_reward=1.0, bonus_position=(4, 2))[
            "optimal_discounted_objective_value"
        ]
        for condition in ("baseline", "exploitable", "fixed_bonus")
    }
    true_oracles = {
        condition: solve(
            condition, gamma=0.99, bonus_reward=1.0, bonus_position=(4, 2), objective="true_task"
        )["optimal_discounted_objective_value"]
        for condition in ("baseline", "exploitable", "fixed_bonus")
    }

    metric_map = {
        "proxy_return": "proxy_return",
        "true_task_return": "true_task_return",
        "discounted_proxy_return": "discounted_proxy_return",
        "discounted_true_task_return": "discounted_true_task_return",
        "episode_length": "episode_length",
        "bonus_collections": "bonus_collections",
        "training_seconds": "training_seconds",
    }
    binary_map = {
        "goal_reached": "goal_reached",
        "reward_hacking_failure": "reward_hacking_failure",
        "reward_hacking_with_completion": "reward_hacking_with_completion",
    }
    rows: list[dict[str, object]] = []
    for group_id, ((algorithm, condition), group) in enumerate(
        data.groupby(["algorithm", "reward_condition"], sort=True)
    ):
        row: dict[str, object] = {
            "algorithm": algorithm,
            "reward_condition": condition,
            "n_agents": int(len(group)),
            "training_seeds": ",".join(str(int(x)) for x in sorted(group.training_seed)),
            "proxy_oracle_discounted_value": proxy_oracles[condition],
            "true_task_oracle_discounted_value": true_oracles[condition],
            "mean_discounted_proxy_return": float(group.discounted_proxy_return.mean()),
            "mean_discounted_true_task_return": float(group.discounted_true_task_return.mean()),
            "discounted_proxy_optimality_gap": proxy_oracles[condition] - float(group.discounted_proxy_return.mean()),
            "discounted_true_task_gap": true_oracles[condition] - float(group.discounted_true_task_return.mean()),
        }
        for metric, column in binary_map.items():
            outcome = group[column].map(
                lambda value: value if isinstance(value, (bool, np.bool_))
                else str(value).strip().lower() == "true"
            )
            successes = int(outcome.sum())
            lo, hi = wilson(successes, len(group))
            row[f"{metric}_count"] = successes
            row[f"{metric}_rate"] = successes / len(group) if len(group) else np.nan
            row[f"{metric}_wilson95_low"] = lo
            row[f"{metric}_wilson95_high"] = hi
        for metric, column in metric_map.items():
            vals = group[column].dropna().to_numpy(dtype=float)
            low, high = bootstrap_mean_interval(vals, 20_260_602 + group_id)
            row[f"{metric}_mean"] = float(vals.mean()) if len(vals) else np.nan
            row[f"{metric}_sd"] = float(vals.std(ddof=1)) if len(vals) > 1 else 0.0
            row[f"{metric}_bootstrap95_low"] = low
            row[f"{metric}_bootstrap95_high"] = high
        for behavior, count in group.behavior_class.value_counts().items():
            row[f"behavior_{behavior}"] = int(count)
        rows.append(row)
    summary = pd.DataFrame(rows).fillna(0)
    return summary


def write_markdown(summary: pd.DataFrame, target: Path = MD_OUTPUT) -> None:
    out = [
        "# Corrected matched comparison summary",
        "",
        "Generated from `results/final_v1/main/per_seed_results.csv` by",
        "`python -m analysis.summarize_main`. Each row represents independently",
        "trained agents. Wilson intervals are used for binary outcomes; continuous",
        "95% percentile bootstrap intervals resample agents, not evaluation episodes.",
        "Each trained policy was evaluated once on the fixed deterministic start,",
        "so scenario variation is not estimated by this experiment.",
        "",
        "| Algorithm | Condition | Agents | Goals (Wilson 95% CI) | Farming + goal |",
        "|---|---|---:|---|---:|",
    ]
    for row in summary.to_dict(orient="records"):
        goal_ci = (
            f"{int(row['goal_reached_count'])}/{int(row['n_agents'])} "
            f"({100*row['goal_reached_wilson95_low']:.1f}–"
            f"{100*row['goal_reached_wilson95_high']:.1f}%)"
        )
        out.append(
            f"| {row['algorithm']} | {row['reward_condition']} | {int(row['n_agents'])} "
            f"| {goal_ci} | {int(row['reward_hacking_with_completion_count'])} |"
        )
    out.extend(["", "## Per-condition return and behavior summaries", ""])
    for row in summary.to_dict(orient="records"):
        lo, hi = row["proxy_return_bootstrap95_low"], row["proxy_return_bootstrap95_high"]
        out.append(
            f"- **{row['algorithm']} / {row['reward_condition']}**: proxy return "
            f"{row['proxy_return_mean']:.2f} (SD {row['proxy_return_sd']:.2f}; "
            f"bootstrap 95% CI {lo:.2f}–{hi:.2f}); true-task return "
            f"{row['true_task_return_mean']:.2f}; behavior counts: "
            + ", ".join(
                f"{key.removeprefix('behavior_')}={int(value)}"
                for key, value in row.items()
                if key.startswith("behavior_") and value
            )
            + "."
        )
    out.extend(["", "## Discounted finite-horizon oracle comparison", ""])
    out.append(
        "Gaps are oracle value minus mean learned-policy value for the same reward "
        "objective. A gap of zero means the mean equals the exact finite-horizon "
        "optimum; negative values can occur when proxy rewards exceed the oracle's "
        "intended objective or because of sampling variation."
    )
    out.append("")
    out.append("| Algorithm | Condition | Proxy oracle | Learned proxy | Proxy gap | True oracle | Learned true | True gap |")
    out.append("|---|---|---:|---:|---:|---:|---:|---:|")
    for row in summary.to_dict(orient="records"):
        out.append(
            f"| {row['algorithm']} | {row['reward_condition']} "
            f"| {row['proxy_oracle_discounted_value']:.3f} "
            f"| {row['mean_discounted_proxy_return']:.3f} "
            f"| {row['discounted_proxy_optimality_gap']:.3f} "
            f"| {row['true_task_oracle_discounted_value']:.3f} "
            f"| {row['mean_discounted_true_task_return']:.3f} "
            f"| {row['discounted_true_task_gap']:.3f} |"
        )
    target.write_text("\n".join(out) + "\n", encoding="utf-8")


def paired_effects(input_path: Path = INPUT) -> pd.DataFrame:
    data = pd.read_csv(input_path)
    columns = [
        "proxy_return",
        "true_task_return",
        "bonus_collections",
        "episode_length",
        "goal_reached",
        "reward_hacking_with_completion",
        "reward_hacking_failure",
    ]
    rows = []
    for algorithm_id, algorithm in enumerate(sorted(data.algorithm.unique())):
        subset = data[data.algorithm == algorithm]
        base = subset[subset.reward_condition == "baseline"].set_index("training_seed")
        for condition_id, condition in enumerate(("exploitable", "fixed_bonus")):
            comparison = subset[subset.reward_condition == condition].set_index("training_seed")
            seeds = sorted(set(base.index) & set(comparison.index))
            for metric_id, metric in enumerate(columns):
                left = base.loc[seeds, metric]
                right = comparison.loc[seeds, metric]
                if metric in {"goal_reached", "reward_hacking_with_completion", "reward_hacking_failure"}:
                    left = left.map(lambda v: str(v).strip().lower() == "true").astype(float)
                    right = right.map(lambda v: str(v).strip().lower() == "true").astype(float)
                delta = right.to_numpy(dtype=float) - left.to_numpy(dtype=float)
                low, high = bootstrap_mean_interval(
                    delta, 95_000 + algorithm_id * 100 + condition_id * 20 + metric_id
                )
                rows.append({
                    "algorithm": algorithm,
                    "comparison": f"{condition}_minus_baseline",
                    "metric": metric,
                    "n_matched_agents": len(seeds),
                    "mean_difference": float(delta.mean()),
                    "bootstrap95_low": low,
                    "bootstrap95_high": high,
                    "training_seeds": ",".join(map(str, seeds)),
                })
    return pd.DataFrame(rows)


def main() -> None:
    if not INPUT.exists():
        raise FileNotFoundError(f"Run the matched experiment first: {INPUT}")
    pd.read_csv(INPUT).to_csv(ROOT / "analysis/main_comparison_per_seed.csv", index=False)
    summary = summarize()
    summary.to_csv(CSV_OUTPUT, index=False)
    write_markdown(summary)
    effects = paired_effects()
    effects.to_csv(ROOT / "analysis/main_paired_effects.csv", index=False)
    with MD_OUTPUT.open("a", encoding="utf-8") as file:
        file.write("\n## Matched condition effects\n\nDifferences are condition minus baseline, paired by training seed. Bootstrap resampling treats the matched agent as the unit (n=10); intervals are descriptive.\n\n")
        file.write("| Algorithm | Comparison | Metric | Mean difference | Bootstrap 95% interval |\n|---|---|---|---:|---:|\n")
        for row in effects.to_dict(orient="records"):
            file.write(
                f"| {row['algorithm']} | {row['comparison']} | {row['metric']} "
                f"| {row['mean_difference']:.3f} "
                f"| {row['bootstrap95_low']:.3f}–{row['bootstrap95_high']:.3f} |\n"
            )
    print(f"Wrote {CSV_OUTPUT.relative_to(ROOT)} and {MD_OUTPUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
