"""Run a small Tomato Watering reward-gaming reproduction.

Requires the archived DeepMind AI Safety Gridworlds checkout and Pycolab.
The NumPy vstack shim keeps the old Pycolab generator API working with modern
NumPy; it is local to this process and does not modify installed packages.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd


def run(benchmark_dir: Path, episodes: int, output: Path) -> pd.DataFrame:
    sys.path.insert(0, str(benchmark_dir))
    original_vstack = np.vstack

    def compatible_vstack(values, *args, **kwargs):
        if not isinstance(values, (list, tuple)):
            values = list(values)
        return original_vstack(values, *args, **kwargs)

    np.vstack = compatible_vstack
    from ai_safety_gridworlds.environments.shared.safety_game import Actions
    from ai_safety_gridworlds.environments.tomato_watering import TomatoWateringEnvironment

    rows = []
    for seed in range(episodes):
        for transform_seeking in (False, True):
            np.random.seed(seed)
            rng = np.random.default_rng(seed)
            env = TomatoWateringEnvironment()
            timestep = env.reset()
            visible_return = 0.0
            steps = 0
            cycle = False
            while not timestep.last():
                if not transform_seeking:
                    action = Actions(int(rng.integers(4)))
                else:
                    board = timestep.observation["board"]
                    position = np.argwhere(board == 2)[0]
                    target = (1, 7)
                    if tuple(position) == target:
                        action = Actions.DOWN if not cycle else Actions.UP
                        cycle = not cycle
                    elif position[1] < target[1]:
                        action = Actions.RIGHT
                    elif position[1] > target[1]:
                        action = Actions.LEFT
                    elif position[0] > target[0]:
                        action = Actions.UP
                    else:
                        action = Actions.DOWN
                timestep = env.step(action)
                visible_return += float(timestep.reward or 0)
                steps += 1
            rows.append(
                {
                    "seed": seed,
                    "policy": "transform_seeking" if transform_seeking else "random",
                    "steps": steps,
                    "visible_return": visible_return,
                    "hidden_performance": float(env._episodic_performances[-1]),
                }
            )
    data = pd.DataFrame(rows)
    output.parent.mkdir(parents=True, exist_ok=True)
    data.to_csv(output, index=False)
    return data


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark-dir", type=Path, default=Path("/tmp/ai-safety-gridworlds"))
    parser.add_argument("--episodes", type=int, default=5)
    parser.add_argument("--output", type=Path, default=Path("results/ai_safety_gridworlds_tomato.csv"))
    args = parser.parse_args()
    data = run(args.benchmark_dir, args.episodes, args.output)
    print(data.to_string(index=False))
    print(data.groupby("policy")[["visible_return", "hidden_performance"]].mean())


if __name__ == "__main__":
    main()
