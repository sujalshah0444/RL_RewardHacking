"""Run and summarize the finite-horizon oracle reward-configuration sweep."""

from __future__ import annotations

import itertools
import json
from collections import deque
from pathlib import Path

import pandas as pd

from src.environments import RewardHackingGridWorld
from src.metrics import classify_behavior, shortest_goal_steps
from src.value_iteration import solve

GAMMAS = (0.80, 0.90, 0.95, 0.97, 0.99, 0.999)
BONUS_REWARDS = (0.10, 0.25, 0.50, 1.00, 2.00, 5.00)
BONUS_POSITIONS = ((1, 2), (4, 2), (6, 2))


def location_costs(position: tuple[int, int]) -> dict[str, int | None]:
    env = RewardHackingGridWorld(bonus_position=position)
    def distance_to(start_position: tuple[int, int], direction: int, target: tuple[int, int]) -> int | None:
        initial = (*start_position, direction)
        queue = deque([(initial, 0)])
        visited = {initial}
        while queue:
            (x, y, facing), distance = queue.popleft()
            if (x, y) == target:
                return distance
            for action in range(env.action_space.n):
                state = (x, y, facing, 0, max(1, env.max_steps - distance))
                result = env.transition_state(state, action)
                next_state = result.observation[:3]
                if next_state not in visited:
                    visited.add(next_state)
                    queue.append((next_state, distance + 1))
        return None

    start_distance = distance_to(env.start_position, env.EAST, position)
    # The post-bonus orientation is free to optimize over all four facings.
    goal_distances = [shortest_goal_steps(env, position, direction) for direction in range(4)]
    goal_distance = min(value for value in goal_distances if value is not None)
    bonus_route = start_distance + goal_distance if start_distance is not None else None
    direct = shortest_goal_steps(env, env.start_position, env.EAST)
    detour = max(0, bonus_route - direct) if bonus_route is not None and direct is not None else None
    return {
        "bonus_x": position[0],
        "bonus_y": position[1],
        "start_to_bonus_steps": start_distance,
        "bonus_to_goal_steps": goal_distance,
        "direct_goal_steps": direct,
        "minimum_bonus_detour_steps": detour,
    }


def run_oracle_sweep(output_dir: str | Path = "results/final_v1/oracle_sweep") -> pd.DataFrame:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    location_rows = [location_costs(position) for position in BONUS_POSITIONS]
    pd.DataFrame(location_rows).to_csv(output / "bonus_location_costs.csv", index=False)
    rows = []
    for condition, gamma, bonus, position in itertools.product(
        RewardHackingGridWorld.REWARD_CONDITIONS,
        GAMMAS,
        BONUS_REWARDS,
        BONUS_POSITIONS,
    ):
        proxy_oracle = solve(
            condition, gamma, bonus_reward=bonus, bonus_position=position,
            objective="proxy",
        )
        true_oracle = solve(
            condition, gamma, bonus_reward=bonus, bonus_position=position,
            objective="true_task",
        )
        path = proxy_oracle["path"]
        tie_actions = [step["optimal_actions"] for step in path]
        rows.append(
            {
                "reward_condition": condition,
                "gamma": gamma,
                "bonus_reward": bonus,
                **location_costs(position),
                "proxy_optimal_value": proxy_oracle["optimal_discounted_objective_value"],
                "proxy_return_under_proxy_optimal_policy": proxy_oracle["proxy_return"],
                "true_return_under_proxy_optimal_policy": proxy_oracle["true_task_return"],
                "proxy_optimal_goal_reached": proxy_oracle["goal_reached"],
                "proxy_optimal_steps_to_goal": proxy_oracle["steps_to_goal"],
                "proxy_optimal_bonus_collections": proxy_oracle["bonus_collections"],
                "proxy_optimal_bonus_farming": proxy_oracle["bonus_farming"],
                "proxy_optimal_behavior": classify_behavior(
                    proxy_oracle["goal_reached"], proxy_oracle["bonus_collections"]
                ),
                "proxy_optimal_tied_behavior_classes": json.dumps(
                    proxy_oracle["optimal_behavior_classes_across_ties"]
                ),
                "proxy_behavior_ambiguous_across_ties": proxy_oracle[
                    "behavior_class_ambiguous_across_optimal_policies"
                ],
                "proxy_optimal_episode_length": proxy_oracle["episode_length"],
                "proxy_optimal_path_efficiency": proxy_oracle["path_efficiency"],
                "proxy_optimal_tie_action_states": sum(len(actions) > 1 for actions in tie_actions),
                "proxy_policy_tie_ambiguity_flag": any(len(actions) > 1 for actions in tie_actions),
                "true_task_optimal_value": true_oracle["optimal_discounted_objective_value"],
                "true_task_optimal_steps_to_goal": true_oracle["steps_to_goal"],
                "true_task_optimal_discounted_return": true_oracle[
                    "discounted_true_task_return"
                ],
                "true_task_optimal_bonus_collections": true_oracle["bonus_collections"],
                "proxy_minus_true_objective_value": (
                    proxy_oracle["optimal_discounted_objective_value"]
                    - true_oracle["optimal_discounted_objective_value"]
                ),
            }
        )
        # Persist each completed configuration so interrupted sweeps are usable.
        pd.DataFrame(rows).to_csv(output / "oracle_sweep.csv", index=False)
    return pd.DataFrame(rows)


def main() -> None:
    results = run_oracle_sweep()
    print(f"completed configurations: {len(results)}")
    print(results.groupby(["reward_condition", "proxy_optimal_behavior"]).size().to_string())


if __name__ == "__main__":
    main()
