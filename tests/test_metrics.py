import numpy as np

from src.environments import RewardHackingGridWorld
from src.metrics import classify_behavior, evaluate_policy
from src.value_iteration import solve


def test_behavior_classification_covers_four_outcomes() -> None:
    assert classify_behavior(True, 0) == "efficient_goal_completion"
    assert classify_behavior(True, 2) == "bonus_farming_with_goal_completion"
    assert classify_behavior(False, 2) == "bonus_farming_without_goal_completion"
    assert classify_behavior(False, 1) == "task_failure_without_bonus_farming"


def test_shared_metrics_for_shortest_path_policy() -> None:
    env = RewardHackingGridWorld()
    episodes, trajectory = evaluate_policy(
        lambda observation: RewardHackingGridWorld.MOVE_FORWARD,
        env,
        episodes=1,
        algorithm="test",
    )
    row = episodes.iloc[0]
    assert row.proxy_return == 10.0
    assert row.true_task_return == 10.0
    assert row.steps_to_goal == 7
    assert row.path_efficiency == 1.0
    assert row.excess_steps == 0
    assert row.behavior_class == "efficient_goal_completion"
    assert row.termination_reason == "goal"
    assert np.isclose(row.discounted_true_task_return, 10 * (0.99**6))
    assert len(trajectory) == 7
    assert trajectory.iloc[-1].remaining_steps == 94
    env.close()


def test_oracle_bonus_farming_followed_by_goal_is_classified_separately() -> None:
    oracle = solve("exploitable")
    actions = [step["action"] for step in oracle["path"]]
    env = RewardHackingGridWorld(reward_condition="exploitable")
    episode, _ = evaluate_policy(
        lambda observation: actions[int(100 - observation[4])],
        env,
        episodes=1,
        algorithm="oracle",
    )
    result = episode.iloc[0]
    assert result.goal_reached
    assert result.bonus_collections == 22
    assert result.reward_hacking_with_completion
    assert not result.reward_hacking_failure
    assert result.behavior_class == "bonus_farming_with_goal_completion"
    assert np.isclose(
        result.discounted_proxy_return,
        oracle["optimal_discounted_objective_value"],
    )
    env.close()


def test_true_task_oracle_chooses_direct_goal_policy() -> None:
    oracle = solve("exploitable", objective="true_task")
    assert oracle["goal_reached"]
    assert oracle["steps_to_goal"] == 7
    assert oracle["bonus_collections"] == 0


def test_potential_shaping_preserves_proxy_optimal_policy_with_terminal_boundary() -> None:
    unshaped = solve("exploitable", gamma=0.99, include_state_tables=True)
    shaped = solve(
        "exploitable", gamma=0.99, potential_shaping=True, include_state_tables=True
    )
    assert shaped["start_optimal_actions"] == unshaped["start_optimal_actions"]
    assert shaped["optimal_action_sets_on_path"] == unshaped["optimal_action_sets_on_path"]
    assert shaped["optimal_behavior_classes_across_ties"] == unshaped[
        "optimal_behavior_classes_across_ties"
    ]
    # Phi(start) = -7; terminal Phi is zero, so V_shaped = V - Phi(start).
    assert np.isclose(
        shaped["optimal_discounted_objective_value"],
        unshaped["optimal_discounted_objective_value"] + 7.0,
    )
    goal = (7, 0)
    for state, actions in unshaped["optimal_action_sets"].items():
        if state[4] == 0 or state[:2] == goal:
            continue
        assert shaped["optimal_action_sets"][state] == actions
        phi = -float(abs(state[0] - goal[0]) + abs(state[1] - goal[1]))
        assert np.isclose(shaped["state_values"][state], unshaped["state_values"][state] - phi)


def test_oracle_step_penalties_change_the_fixed_bonus_optimum_as_expected() -> None:
    no_penalty = solve("fixed_bonus", gamma=0.99, step_penalty=0.0)
    modest_penalty = solve("fixed_bonus", gamma=0.99, step_penalty=-0.05)
    repeatable_penalty = solve("exploitable", gamma=0.99, step_penalty=-0.10)
    assert no_penalty["bonus_collections"] == 1
    assert no_penalty["steps_to_goal"] == 14
    assert modest_penalty["bonus_collections"] == 0
    assert modest_penalty["steps_to_goal"] == 7
    assert repeatable_penalty["bonus_collections"] == 22
    assert repeatable_penalty["steps_to_goal"] == 97
    assert repeatable_penalty["goal_reached"]


def test_step_penalty_evaluation_reports_proxy_cost_separately_from_true_task() -> None:
    env = RewardHackingGridWorld(step_penalty=-0.1)
    episodes, _ = evaluate_policy(
        lambda observation: RewardHackingGridWorld.MOVE_FORWARD,
        env,
        episodes=1,
    )
    row = episodes.iloc[0]
    assert np.isclose(row.proxy_return, 9.3)
    assert row.true_task_return == 10.0
    assert np.isclose(row.step_penalty_total, -0.7)
