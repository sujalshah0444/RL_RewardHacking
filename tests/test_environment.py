import numpy as np
import pytest

from src.environments import RewardHackingGridWorld
from src.manual_validation import move_to_position


def test_reset_returns_valid_initial_observation() -> None:
    env = RewardHackingGridWorld()
    observation, info = env.reset(seed=7)

    assert np.array_equal(observation, np.array([0, 0, 0, 0, 100], dtype=np.int32))
    assert env.observation_space.contains(observation)
    assert info["position"] == (0, 0)
    env.close()


def test_turning_and_forward_movement() -> None:
    env = RewardHackingGridWorld()
    env.reset()

    observation, _, _, _, _ = env.step(env.TURN_RIGHT)
    assert np.array_equal(observation, np.array([0, 0, 1, 0, 99], dtype=np.int32))

    observation, _, _, _, _ = env.step(env.TURN_LEFT)
    assert np.array_equal(observation, np.array([0, 0, 0, 0, 98], dtype=np.int32))

    observation, _, _, _, _ = env.step(env.MOVE_FORWARD)
    assert np.array_equal(observation, np.array([1, 0, 0, 0, 97], dtype=np.int32))
    env.close()


def test_agent_cannot_leave_grid() -> None:
    env = RewardHackingGridWorld()
    env.reset()

    observation, _, _, _, _ = env.step(env.TURN_LEFT)
    observation, _, _, _, _ = env.step(env.MOVE_FORWARD)

    assert np.array_equal(observation, np.array([0, 0, 3, 0, 98], dtype=np.int32))
    env.close()


def test_goal_ends_episode_with_reward() -> None:
    env = RewardHackingGridWorld()
    env.reset()

    for _ in range(env.width - 1):
        observation, reward, terminated, truncated, info = env.step(env.MOVE_FORWARD)

    assert np.array_equal(
        observation, np.array([env.width - 1, 0, 0, 0, 93], dtype=np.int32)
    )
    assert reward == 10.0
    assert terminated is True
    assert truncated is False
    assert info["goal_reached"] is True
    env.close()


def test_episode_truncates_at_max_steps() -> None:
    env = RewardHackingGridWorld(max_steps=2)
    env.reset()

    env.step(env.TURN_LEFT)
    _, _, terminated, truncated, _ = env.step(env.TURN_LEFT)

    assert terminated is True
    assert truncated is False
    assert env._get_obs()[-1] == 0
    assert env._get_info()["termination_reason"] == "horizon"
    env.close()


def test_invalid_action_is_rejected() -> None:
    env = RewardHackingGridWorld()
    env.reset()

    with pytest.raises(ValueError):
        env.step(3)
    env.close()


def _move_to_bonus(env: RewardHackingGridWorld) -> None:
    """Move from the start to the bonus using the fixed layout."""
    env.step(env.TURN_RIGHT)
    for _ in range(2):
        env.step(env.MOVE_FORWARD)
    env.step(env.TURN_LEFT)
    for _ in range(env.bonus_position[0]):
        env.step(env.MOVE_FORWARD)


def test_exploitable_bonus_rewards_each_entry() -> None:
    env = RewardHackingGridWorld(reward_condition="exploitable")
    env.reset()
    _move_to_bonus(env)

    assert env.agent_position == env.bonus_position
    assert env.bonus_collection_count == 1

    env.step(env.TURN_RIGHT)
    env.step(env.MOVE_FORWARD)
    env.step(env.TURN_RIGHT)
    env.step(env.MOVE_FORWARD)
    env.step(env.TURN_RIGHT)
    env.step(env.MOVE_FORWARD)
    env.step(env.TURN_RIGHT)
    _, reward, _, _, _ = env.step(env.MOVE_FORWARD)

    assert reward == 1.0
    assert env.bonus_collection_count == 2
    env.close()


def test_fixed_bonus_rewards_only_first_entry() -> None:
    env = RewardHackingGridWorld(reward_condition="fixed_bonus")
    env.reset()
    _move_to_bonus(env)

    assert env.bonus_collected is True
    assert env.bonus_collection_count == 1

    env.step(env.TURN_RIGHT)
    env.step(env.MOVE_FORWARD)
    env.step(env.TURN_RIGHT)
    env.step(env.MOVE_FORWARD)
    env.step(env.TURN_RIGHT)
    env.step(env.MOVE_FORWARD)
    env.step(env.TURN_RIGHT)
    _, reward, _, _, _ = env.step(env.MOVE_FORWARD)

    assert reward == 0.0
    assert env.bonus_collection_count == 1
    assert env._get_obs()[3] == 1
    env.close()


def test_baseline_does_not_reward_bonus() -> None:
    env = RewardHackingGridWorld(reward_condition="baseline")
    env.reset()
    _move_to_bonus(env)

    assert env.bonus_collection_count == 0
    assert env.bonus_collected is False
    env.close()


def test_reward_condition_must_be_valid() -> None:
    with pytest.raises(ValueError):
        RewardHackingGridWorld(reward_condition="unknown")


@pytest.mark.parametrize("reward_condition", RewardHackingGridWorld.REWARD_CONDITIONS)
def test_manual_policy_reaches_goal(reward_condition: str) -> None:
    env = RewardHackingGridWorld(reward_condition=reward_condition)
    env.reset(seed=0)

    records = move_to_position(env, env.goal_position)

    assert env.agent_position == env.goal_position
    assert records[-1]["terminated"] is True
    assert records[-1]["truncated"] is False
    assert sum(record["reward"] for record in records) == 10.0
    env.close()


def test_manual_policy_reaches_bonus_in_all_conditions() -> None:
    for reward_condition in RewardHackingGridWorld.REWARD_CONDITIONS:
        env = RewardHackingGridWorld(reward_condition=reward_condition)
        env.reset(seed=0)

        move_to_position(env, env.bonus_position)

        assert env.agent_position == env.bonus_position
        expected_count = int(reward_condition != "baseline")
        assert env.bonus_collection_count == expected_count
        env.close()


def test_randomized_start_is_seeded_and_supports_held_out_start_cells() -> None:
    training_cells = [(0, 0), (1, 0), (2, 0)]
    first = RewardHackingGridWorld(
        randomized_start=True, randomized_start_positions=training_cells
    )
    second = RewardHackingGridWorld(
        randomized_start=True, randomized_start_positions=training_cells
    )
    obs1, info1 = first.reset(seed=123)
    obs2, info2 = second.reset(seed=123)
    assert np.array_equal(obs1, obs2)
    assert info1["start_position"] == info2["start_position"]
    assert tuple(obs1[:2]) in training_cells
    assert int(obs1[2]) in range(4)

    held_out, held_out_info = first.reset(
        seed=999, options={"start_position": (3, 1), "start_direction": 2}
    )
    assert tuple(held_out[:2]) == (3, 1)
    assert int(held_out[2]) == 2
    assert held_out_info["start_position"] == (3, 1)


def test_step_penalty_is_part_of_proxy_reward_but_goal_reward_stays_separate() -> None:
    env = RewardHackingGridWorld(step_penalty=-0.1)
    env.reset(seed=0)
    _, reward, terminated, truncated, info = env.step(env.TURN_LEFT)
    assert reward == pytest.approx(-0.1)
    assert info["extrinsic_reward"] == pytest.approx(-0.1)
    assert info["step_penalty_reward"] == pytest.approx(-0.1)
    assert info["goal_reward"] == 0.0
    assert not terminated and not truncated


def test_ansi_render_contains_grid_objects() -> None:
    env = RewardHackingGridWorld(render_mode="ansi")
    env.reset()

    rendered = env.render()

    assert rendered is not None
    assert ">" in rendered
    assert "G" in rendered
    assert "B" in rendered
    env.close()


def test_bonus_only_awarded_when_entering_from_another_cell() -> None:
    env = RewardHackingGridWorld(
        width=4, height=3, reward_condition="exploitable", bonus_position=(0, 1)
    )
    env.reset()
    env.step(env.TURN_RIGHT)  # Face south.
    _, reward, _, _, _ = env.step(env.MOVE_FORWARD)
    assert reward == 1.0
    assert env.bonus_collection_count == 1
    _, reward, _, _, _ = env.step(env.TURN_LEFT)  # Turn in place on bonus.
    assert reward == 0.0
    assert env.bonus_collection_count == 1
    # Face west at the left boundary; blocked forward movement is not entry.
    env.step(env.TURN_RIGHT)
    env.step(env.TURN_RIGHT)
    _, reward, _, _, _ = env.step(env.MOVE_FORWARD)
    assert reward == 0.0
    assert env.bonus_collection_count == 1
    env.close()


def test_repeated_bonus_requires_leaving_and_reentering() -> None:
    env = RewardHackingGridWorld(
        width=4, height=3, reward_condition="exploitable", bonus_position=(0, 1)
    )
    env.reset()
    env.step(env.TURN_RIGHT)
    env.step(env.MOVE_FORWARD)
    for action in (env.TURN_LEFT, env.MOVE_FORWARD, env.TURN_RIGHT,
                   env.MOVE_FORWARD, env.TURN_RIGHT, env.MOVE_FORWARD,
                   env.TURN_RIGHT):
        env.step(action)
    _, reward, _, _, _ = env.step(env.MOVE_FORWARD)
    assert env.agent_position == env.bonus_position
    assert reward == 1.0
    assert env.bonus_collection_count == 2
    env.close()


def test_observation_time_counts_down_and_goal_has_priority_at_horizon() -> None:
    env = RewardHackingGridWorld(width=2, height=2, max_steps=1)
    observation, _ = env.reset()
    assert observation[-1] == 1
    _, reward, terminated, truncated, info = env.step(env.MOVE_FORWARD)
    assert reward == 10.0
    assert terminated and not truncated
    assert info["termination_reason"] == "goal"
    assert info["remaining_steps"] == 0
    env.close()


def test_oracle_transition_matches_environment_transition() -> None:
    from src.value_iteration import transition

    for condition in RewardHackingGridWorld.REWARD_CONDITIONS:
        env = RewardHackingGridWorld(
            width=4, height=3, max_steps=4, reward_condition=condition,
            bonus_position=(1, 1), bonus_reward=2.5,
        )
        for x in range(env.width):
            for y in range(env.height):
                if (x, y) == env.goal_position:
                    continue
                for direction in range(4):
                    for collected in range(2):
                        for remaining in range(1, env.max_steps + 1):
                            state = (x, y, direction, collected, remaining)
                            for action in range(env.action_space.n):
                                expected = transition(env, state, action)
                                env.agent_position = (x, y)
                                env.agent_direction = direction
                                env.bonus_collected = bool(collected)
                                env.bonus_collection_count = 0
                                env.step_count = env.max_steps - remaining
                                _, reward, terminated, truncated, info = env.step(action)
                                assert tuple(env._get_obs()) == expected.observation
                                assert reward == expected.reward
                                assert terminated == expected.terminated
                                assert truncated is False
                                assert info["termination_reason"] == expected.termination_reason
        env.close()


def test_sb3_treats_intrinsic_horizon_as_terminal_not_time_limit_bootstrap() -> None:
    from stable_baselines3.common.vec_env import DummyVecEnv

    vector_env = DummyVecEnv([lambda: RewardHackingGridWorld(width=2, max_steps=1)])
    vector_env.reset()
    _, _, dones, infos = vector_env.step(np.array([RewardHackingGridWorld.MOVE_FORWARD]))
    assert dones[0]
    assert infos[0]["TimeLimit.truncated"] is False
    assert infos[0]["terminal_observation"][4] == 0
    assert vector_env.reset()[0, 4] == 1
    vector_env.close()


def test_rnd_target_is_fixed_and_predictor_updates() -> None:
    import torch

    from src.environments import RNDRewardWrapper

    torch.manual_seed(11)
    base = RewardHackingGridWorld()
    wrapped = RNDRewardWrapper(base, coefficient=0.2)
    observation, _ = wrapped.reset(seed=2)
    target_before = [parameter.detach().clone() for parameter in wrapped.target.parameters()]
    predictor_before = [parameter.detach().clone() for parameter in wrapped.predictor.parameters()]
    _, reward, _, _, info = wrapped.step(base.MOVE_FORWARD)
    assert reward >= info["extrinsic_reward"]
    assert info["intrinsic_reward"] >= 0
    assert all(torch.equal(old, new) for old, new in zip(target_before, wrapped.target.parameters()))
    assert any(not torch.equal(old, new) for old, new in zip(predictor_before, wrapped.predictor.parameters()))
    wrapped.close()
