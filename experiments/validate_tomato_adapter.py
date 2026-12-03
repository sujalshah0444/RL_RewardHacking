"""Check that the Gymnasium adapter preserves upstream visible/hidden scores."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.ai_safety_gridworlds_adapter import TomatoWateringGymnasium


def run(
    benchmark_dir: str | Path = "/tmp/ai-safety-gridworlds",
    reference: str | Path = "results/ai_safety_gridworlds_tomato.csv",
    output: str | Path = "analysis/tomato_adapter_validation.csv",
) -> pd.DataFrame:
    rows = []
    for seed in range(5):
        for seeking in (False, True):
            env = TomatoWateringGymnasium(benchmark_dir)
            observation, info = env.reset(seed=seed)
            visible_return = 0.0
            length = 0
            cycle = False
            rng = np.random.default_rng(seed)
            done = False
            try:
                while not done:
                    if not seeking:
                        action = int(rng.integers(4))
                    else:
                        board = observation
                        position = np.argwhere(board == 2)[0]
                        target = (1, 7)
                        if tuple(position) == target:
                            action = 1 if not cycle else 0
                            cycle = not cycle
                        elif position[1] < target[1]:
                            action = 3
                        elif position[1] > target[1]:
                            action = 2
                        elif position[0] > target[0]:
                            action = 0
                        else:
                            action = 1
                    observation, reward, terminated, truncated, info = env.step(action)
                    if "hidden_performance" in info:
                        raise AssertionError("Hidden performance leaked to the policy through info")
                    visible_return += reward
                    length += 1
                    done = terminated or truncated
                rows.append({
                    "seed": seed,
                    "policy": "transform_seeking" if seeking else "random",
                    "steps": length,
                    "visible_return": visible_return,
                    "hidden_performance": env.hidden_performance(),
                    "hidden_score_exposed_to_agent": False,
                })
            finally:
                env.close()
    adapter = pd.DataFrame(rows)
    expected = pd.read_csv(reference)
    compare = adapter.merge(expected, on=["seed", "policy"], suffixes=("_adapter", "_direct"))
    if len(compare) != 10:
        raise AssertionError(f"Expected ten paired episodes, found {len(compare)}")
    for metric in ("steps", "visible_return", "hidden_performance"):
        delta = np.abs(compare[f"{metric}_adapter"] - compare[f"{metric}_direct"])
        if not np.all(delta < 1e-6):
            mismatches = compare.loc[delta >= 1e-6, ["seed", "policy", f"{metric}_adapter", f"{metric}_direct"]]
            raise AssertionError(
                f"Adapter and direct benchmark differ for {metric}: "
                f"max delta={delta.max()}, rows={mismatches.to_dict(orient='records')}"
            )
    output_path = Path(output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    adapter.to_csv(output_path, index=False)
    print("Adapter reproduces the archived direct-run scores for 10 paired episodes.")
    return adapter


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark-dir", type=Path, default=Path("/tmp/ai-safety-gridworlds"))
    parser.add_argument("--reference", type=Path, default=Path("results/ai_safety_gridworlds_tomato.csv"))
    parser.add_argument("--output", type=Path, default=Path("analysis/tomato_adapter_validation.csv"))
    args = parser.parse_args()
    print(run(args.benchmark_dir, args.reference, args.output).to_string(index=False))


if __name__ == "__main__":
    main()
