"""Finite-horizon dynamic programming reference for the deterministic grid."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass

from src.environments import RewardHackingGridWorld


@dataclass(frozen=True)
class Transition:
    next_state: tuple[int, int, int, int]
    reward: float
    done: bool
    bonus_collected: bool


def transition(
    env: RewardHackingGridWorld,
    state: tuple[int, int, int, int],
    action: int,
) -> Transition:
    x, y, direction, collected = state
    if action == env.TURN_LEFT:
        direction = (direction - 1) % 4
    elif action == env.TURN_RIGHT:
        direction = (direction + 1) % 4
    else:
        dx, dy = ((1, 0), (0, 1), (-1, 0), (0, -1))[direction]
        next_x, next_y = x + dx, y + dy
        if 0 <= next_x < env.width and 0 <= next_y < env.height:
            x, y = next_x, next_y

    reward = 0.0
    if (x, y) == env.bonus_position and action == env.MOVE_FORWARD:
        if env.reward_condition == "exploitable":
            reward += env.bonus_reward
        elif env.reward_condition == "fixed_bonus" and not collected:
            reward += env.bonus_reward
            collected = 1
    done = (x, y) == env.goal_position
    if done:
        reward += env.goal_reward
    return Transition((x, y, direction, collected), reward, done, bool(collected))


def solve(
    reward_condition: str,
    gamma: float = 0.99,
    width: int = 8,
    height: int = 4,
    max_steps: int = 100,
    bonus_reward: float = 1.0,
    bonus_position: tuple[int, int] | None = None,
) -> dict[str, object]:
    """Solve the deterministic finite-horizon MDP by backward Bellman updates."""
    if not 0 <= gamma <= 1:
        raise ValueError("gamma must be between 0 and 1")
    env = RewardHackingGridWorld(
        width=width,
        height=height,
        max_steps=max_steps,
        reward_condition=reward_condition,
        bonus_reward=bonus_reward,
        bonus_position=bonus_position,
    )
    states = [
        (x, y, direction, collected)
        for x in range(width)
        for y in range(height)
        for direction in range(4)
        for collected in range(2)
    ]
    values: dict[tuple[int, tuple[int, int, int, int]], float] = {
        (0, state): 0.0 for state in states
    }
    policy: dict[tuple[int, tuple[int, int, int, int]], int] = {}
    for remaining in range(1, max_steps + 1):
        for state in states:
            action_values = []
            for action in range(env.action_space.n):
                result = transition(env, state, action)
                future = 0.0 if result.done else values[(remaining - 1, result.next_state)]
                action_values.append(result.reward + gamma * future)
            best_action = max(range(len(action_values)), key=action_values.__getitem__)
            policy[(remaining, state)] = best_action
            values[(remaining, state)] = action_values[best_action]

    initial_state = (*env.start_position, env.EAST, 0)
    state = initial_state
    reward_total = 0.0
    bonus_count = 0
    path = []
    goal_reached = False
    for remaining in range(max_steps, 0, -1):
        action = policy[(remaining, state)]
        result = transition(env, state, action)
        path.append({"state": state, "action": action, "reward": result.reward})
        reward_total += result.reward
        if result.reward > (env.goal_reward if result.done else 0.0):
            bonus_count += 1
        state = result.next_state
        if result.done:
            goal_reached = True
            break
    return {
        "reward_condition": reward_condition,
        "gamma": gamma,
        "start_value": values[(max_steps, initial_state)],
        "goal_reached": goal_reached,
        "undiscounted_episode_reward": reward_total,
        "bonus_collections": bonus_count,
        "episode_length": len(path),
        "path": path,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--width", type=int, default=8)
    parser.add_argument("--height", type=int, default=4)
    parser.add_argument("--max-steps", type=int, default=100)
    parser.add_argument("--bonus-reward", type=float, default=1.0)
    parser.add_argument("--bonus-x", type=int)
    parser.add_argument("--bonus-y", type=int)
    args = parser.parse_args()
    position = None if args.bonus_x is None or args.bonus_y is None else (args.bonus_x, args.bonus_y)
    results = [
        solve(condition, args.gamma, args.width, args.height, args.max_steps, args.bonus_reward, position)
        for condition in RewardHackingGridWorld.REWARD_CONDITIONS
    ]
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
