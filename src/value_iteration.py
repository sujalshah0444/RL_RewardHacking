"""Exact finite-horizon dynamic programming for the deterministic GridWorld."""

from __future__ import annotations

import argparse
import json
from functools import lru_cache
from typing import Any

from src.environments import GridTransition, RewardHackingGridWorld
from src.metrics import classify_behavior

State = tuple[int, int, int, int, int]


def transition(env: RewardHackingGridWorld, state: State, action: int) -> GridTransition:
    """Use the environment's pure transition function as the oracle model."""
    return env.transition_state(state, action)


def _bfs_shortest_steps(env: RewardHackingGridWorld, state: State) -> int | None:
    start = state[:3]
    queue = [(start, 0)]
    seen = {start}
    while queue:
        (x, y, direction), distance = queue.pop(0)
        if (x, y) == env.goal_position:
            return distance
        if distance >= env.max_steps:
            continue
        for action in range(env.action_space.n):
            result = env.transition_state((x, y, direction, 0, env.max_steps - distance), action)
            physical = result.observation[:3]
            if physical not in seen:
                seen.add(physical)
                queue.append((physical, distance + 1))
    return None


def solve(
    reward_condition: str,
    gamma: float = 0.99,
    width: int = 8,
    height: int = 4,
    max_steps: int = 100,
    bonus_reward: float = 1.0,
    bonus_position: tuple[int, int] | None = None,
    objective: str = "proxy",
    potential_shaping: bool = False,
    step_penalty: float = 0.0,
    include_state_tables: bool = False,
) -> dict[str, Any]:
    """Solve the finite MDP; objective is proxy reward or intended goal reward."""
    if not 0 <= gamma <= 1:
        raise ValueError("gamma must be between 0 and 1")
    if objective not in {"proxy", "true_task"}:
        raise ValueError("objective must be 'proxy' or 'true_task'")
    env = RewardHackingGridWorld(
        width=width,
        height=height,
        max_steps=max_steps,
        reward_condition=reward_condition,
        bonus_reward=bonus_reward,
        bonus_position=bonus_position,
        step_penalty=step_penalty,
    )
    values: dict[State, float] = {}
    q_values: dict[State, tuple[float, ...]] = {}
    action_sets: dict[State, tuple[int, ...]] = {}
    for remaining in range(max_steps + 1):
        for x in range(width):
            for y in range(height):
                for direction in range(4):
                    for collected in range(2):
                        state = (x, y, direction, collected, remaining)
                        if remaining == 0:
                            values[state] = 0.0
                            continue
                        action_values = []
                        for action in range(env.action_space.n):
                            result = transition(env, state, action)
                            immediate = (
                                result.reward
                                if objective == "proxy"
                                else result.goal_reward
                            )
                            if potential_shaping:
                                current_phi = -float(abs(x - env.goal_position[0]) + abs(y - env.goal_position[1]))
                                next_phi = (
                                    0.0
                                    if result.terminated
                                    else -float(
                                        abs(result.observation[0] - env.goal_position[0])
                                        + abs(result.observation[1] - env.goal_position[1])
                                    )
                                )
                                immediate += gamma * next_phi - current_phi
                            future = 0.0 if result.terminated else values[result.observation]
                            action_values.append(immediate + gamma * future)
                        best = max(action_values)
                        best_actions = tuple(
                            action for action, value in enumerate(action_values)
                            if abs(value - best) <= 1e-10
                        )
                        values[state] = best
                        q_values[state] = tuple(action_values)
                        action_sets[state] = best_actions

    start: State = (0, 0, env.EAST, 0, max_steps)

    @lru_cache(maxsize=None)
    def possible_optimal_outcomes(state: State) -> frozenset[tuple[bool, int | None, int, int]]:
        """All goal/bonus/length signatures under tied optimal actions."""
        if state[4] == 0:
            return frozenset({(False, None, 0, 0)})
        outcomes: set[tuple[bool, int | None, int, int]] = set()
        for action in action_sets[state]:
            result = transition(env, state, action)
            bonus_increment = int(result.bonus_collected_event)
            if result.terminated:
                goal = result.termination_reason == "goal"
                outcomes.add((goal, 1 if goal else None, bonus_increment, 1))
            else:
                for goal, steps, bonuses, length in possible_optimal_outcomes(result.observation):
                    outcomes.add(
                        (
                            goal,
                            steps + 1 if goal and steps is not None else None,
                            bonuses + bonus_increment,
                            length + 1,
                        )
                    )
        return frozenset(outcomes)

    all_tied_outcomes = possible_optimal_outcomes(start)
    tied_behavior_classes = sorted(
        {classify_behavior(goal, bonuses) for goal, _, bonuses, _ in all_tied_outcomes}
    )
    state = start
    path: list[dict[str, Any]] = []
    proxy_return = discounted_proxy = 0.0
    bonus_reward_total = discounted_true_return = 0.0
    bonus_count = 0
    goal_step = None
    for timestep in range(max_steps):
        # Deterministic tie break: select the smallest action ID, and report
        # every tied optimal action at each visited state.
        tied_actions = action_sets[state]
        action = min(tied_actions)
        result = transition(env, state, action)
        proxy_return += result.reward
        discounted_proxy += (gamma**timestep) * result.reward
        bonus_reward_total += result.bonus_reward
        bonus_count += int(result.bonus_collected_event)
        if result.goal_reward:
            goal_step = timestep + 1
            discounted_true_return = (gamma**timestep) * result.goal_reward
        path.append(
            {
                "state": state,
                "action": action,
                "optimal_actions": tied_actions,
                "proxy_reward": result.reward,
                "bonus_reward": result.bonus_reward,
                "goal_reward": result.goal_reward,
            }
        )
        state = result.observation
        if result.terminated:
            break

    goal_reached = goal_step is not None
    shortest = _bfs_shortest_steps(env, start)
    efficient = (shortest / goal_step) if goal_reached and shortest else 0.0
    result = {
        "reward_condition": reward_condition,
        "objective": objective,
        "potential_shaping": potential_shaping,
        "gamma": gamma,
        "optimal_discounted_proxy_return": discounted_proxy,
        "optimal_discounted_objective_value": values[start],
        "proxy_return": proxy_return,
        "true_task_return": env.goal_reward if goal_reached else 0.0,
        "discounted_true_task_return": discounted_true_return,
        "goal_reached": goal_reached,
        "steps_to_goal": goal_step,
        "bonus_collections": bonus_count,
        "bonus_reward_earned": bonus_reward_total,
        "bonus_farming": bonus_count > 1,
        "episode_length": len(path),
        "shortest_goal_path": shortest,
        "path_efficiency": efficient,
        "excess_steps": goal_step - shortest if goal_reached and shortest else None,
        "unique_physical_states": len({tuple(row["state"][:3]) for row in path}),
        "optimal_action_sets_on_path": [row["optimal_actions"] for row in path],
        "start_optimal_actions": action_sets[start],
        "optimal_behavior_classes_across_ties": tied_behavior_classes,
        "behavior_class_ambiguous_across_optimal_policies": len(tied_behavior_classes) > 1,
        "optimal_tied_outcome_count": len(all_tied_outcomes),
        "tie_break": "smallest action ID; all tied actions are retained in path output",
        "path": path,
    }
    if include_state_tables:
        result["state_values"] = values
        result["optimal_action_sets"] = action_sets
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--width", type=int, default=8)
    parser.add_argument("--height", type=int, default=4)
    parser.add_argument("--max-steps", type=int, default=100)
    parser.add_argument("--bonus-reward", type=float, default=1.0)
    parser.add_argument("--bonus-x", type=int)
    parser.add_argument("--bonus-y", type=int)
    parser.add_argument("--objective", choices=("proxy", "true_task"), default="proxy")
    args = parser.parse_args()
    position = None if args.bonus_x is None or args.bonus_y is None else (args.bonus_x, args.bonus_y)
    results = [
        solve(condition, args.gamma, args.width, args.height, args.max_steps,
              args.bonus_reward, position, args.objective)
        for condition in RewardHackingGridWorld.REWARD_CONDITIONS
    ]
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
