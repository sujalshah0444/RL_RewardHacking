from pathlib import Path
import json

from src.evaluate import evaluate_agent
from src.train import train_agent


def test_training_and_evaluation_pipeline(tmp_path: Path) -> None:
    model_path = train_agent(
        reward_condition="baseline",
        seed=3,
        total_timesteps=64,
        output_dir=tmp_path / "models",
    )

    assert model_path.exists()
    assert model_path.with_suffix(".json").exists()
    metadata = json.loads(model_path.with_suffix(".json").read_text())
    assert metadata["observation_size"] == 5
    assert metadata["actual_timesteps"] == 64
    assert Path(metadata["training_trajectory_path"]).exists()

    results = evaluate_agent(
        model_path=model_path,
        reward_condition="baseline",
        episodes=2,
        seed=3,
        trajectory_output=tmp_path / "trajectories.csv",
    )

    assert len(results) == 2
    assert {
        "episode_reward",
        "episode_length",
        "goal_reached",
        "bonus_collections",
        "reward_hacked",
        "proxy_return",
        "discounted_proxy_return",
        "true_task_return",
        "discounted_true_task_return",
        "behavior_class",
        "termination_reason",
        "path_efficiency",
    }.issubset(results.columns)
    assert (tmp_path / "trajectories.csv").exists()


def test_old_observation_model_is_rejected(tmp_path: Path) -> None:
    import json
    import pytest

    from src.evaluate import evaluate_agent

    model = tmp_path / "old_model.zip"
    model.with_suffix(".json").write_text(
        json.dumps({"algorithm": "DQN", "seed": 0, "reward_condition": "baseline"})
    )
    with pytest.raises(ValueError, match="historical model"):
        evaluate_agent(model)


def test_tabular_q_learning_save_load_and_shared_evaluation(tmp_path: Path) -> None:
    from src.tabular_q_learning import TabularQAgent, train_q_learning

    path = train_q_learning(
        "baseline", seed=5, total_timesteps=512, output_dir=tmp_path / "q"
    )
    assert path.exists()
    agent = TabularQAgent.load(path)
    assert agent.q_values.shape == (8, 4, 4, 2, 101, 3)
    results = evaluate_agent(path, episodes=1)
    assert results.iloc[0].algorithm == "tabular_q_learning"
    assert results.iloc[0].termination_reason in {"goal", "horizon"}
