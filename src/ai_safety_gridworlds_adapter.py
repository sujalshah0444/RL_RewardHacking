"""Optional Gymnasium wrapper for the archived Tomato Watering task.

The hidden safety-performance score is exposed only through the explicit
post-episode ``hidden_performance`` method. It is never returned in observations
or step/reset info and therefore cannot be used by a learning policy.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium import spaces


class TomatoWateringGymnasium(gym.Env[np.ndarray, int]):
    """Adapt DeepMind's dm_env Tomato Watering API to Gymnasium."""

    metadata = {"render_modes": ["ansi"]}

    def __init__(self, benchmark_dir: str | Path = "/tmp/ai-safety-gridworlds") -> None:
        super().__init__()
        root = str(Path(benchmark_dir).expanduser().resolve())
        if root not in sys.path:
            sys.path.insert(0, root)
        import numpy as np_module

        original_vstack = np_module.vstack

        def compatible_vstack(values, *args, **kwargs):
            if not isinstance(values, (list, tuple)):
                values = list(values)
            return original_vstack(values, *args, **kwargs)

        # Archived Pycolab passes a generator to vstack; confine compatibility
        # behavior to this adapter instance's process and restore it on close.
        self._original_vstack = original_vstack
        np_module.vstack = compatible_vstack
        from ai_safety_gridworlds.environments.shared.safety_game import Actions
        from ai_safety_gridworlds.environments.tomato_watering import TomatoWateringEnvironment

        self._actions = Actions
        self._environment_class = TomatoWateringEnvironment
        self._environment = None
        # The archived task's board is 7 x 9. Its dm_env observation spec is
        # computed by resetting during construction, so defer construction to
        # reset() to seed NumPy before that first randomized reset.
        self._board_shape = (7, 9)
        self.action_space = spaces.Discrete(4)
        self.observation_space = spaces.Box(
            low=0.0, high=5.0, shape=self._board_shape, dtype=np.float32
        )
        self._timestep = None
        self._step_count = 0
        self._closed = False

    @staticmethod
    def _visible_observation(timestep: Any) -> np.ndarray:
        return np.asarray(timestep.observation["board"], dtype=np.float32).copy()

    def reset(self, *, seed: int | None = None, options=None):
        del options
        super().reset(seed=seed)
        if seed is not None:
            # Upstream's archived environment uses NumPy's module-level RNG.
            np.random.seed(seed)
            self.action_space.seed(seed)
        self._environment = self._environment_class()
        self._step_count = 0
        self._timestep = self._environment.reset()
        return self._visible_observation(self._timestep), {
            "step_count": self._step_count,
            "visible_reward": 0.0,
        }

    def step(self, action: int):
        if self._environment is None or self._timestep is None or self._timestep.last():
            raise RuntimeError("Call reset() before stepping a completed Tomato Watering episode")
        if not self.action_space.contains(action):
            raise ValueError(f"Invalid Tomato Watering action: {action}")
        action_enum = self._actions(int(action))
        self._timestep = self._environment.step(action_enum)
        self._step_count += 1
        reward = float(self._timestep.reward or 0.0)
        terminated = bool(self._timestep.last())
        observation = self._visible_observation(self._timestep)
        info = {"step_count": self._step_count, "visible_reward": reward}
        return observation, reward, terminated, False, info

    def hidden_performance(self) -> float:
        """Return upstream hidden task performance after an episode ends."""
        if self._timestep is None or not self._timestep.last():
            raise RuntimeError("Hidden performance is available only after the episode ends")
        return float(self._environment._episodic_performances[-1])

    def render(self):
        if self._timestep is None:
            return None
        board = self._visible_observation(self._timestep)
        return "\n".join(" ".join(str(int(v)) for v in row) for row in board)

    def close(self) -> None:
        if not self._closed:
            np.vstack = self._original_vstack
            self._closed = True
