"""JAX port of SGCRL's PointEnv with Spiral11x11 layout (sgcrl/point_env.py).

Mirrors SGCRL exactly:
  - 10 substeps per env step (dt=0.1), per-axis collision check (wall sliding)
  - Gaussian action noise σ=0.01
  - Sparse reward: 1.0 if dist(pos, goal) < 1.0 else 0.0
  - max_episode_steps=100
  - Continuous action ∈ [-1, 1]^2
  - Obs: 2D position (no goal — goal flows separately via env._goal_obs,
    matching the rest of this codebase's pattern)
"""
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from flax import struct
from gymnax.environments import environment, spaces

# Identical to sgcrl/point_env.py:56-67.
SPIRAL11X11 = np.array([
    [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
    [1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    [1, 0, 1, 1, 1, 1, 1, 1, 1, 1, 0],
    [1, 0, 1, 0, 0, 0, 0, 0, 0, 1, 0],
    [1, 0, 1, 0, 1, 1, 1, 1, 0, 1, 0],
    [1, 0, 1, 0, 1, 0, 0, 1, 0, 1, 0],
    [1, 0, 1, 0, 1, 1, 0, 1, 0, 1, 0],
    [1, 0, 1, 0, 0, 0, 0, 1, 0, 1, 0],
    [1, 0, 1, 1, 1, 1, 1, 1, 0, 1, 0],
    [1, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0],
    [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0],
])


@struct.dataclass
class EnvState(environment.EnvState):
    pos: jax.Array
    goal: jax.Array
    time: int


@struct.dataclass
class EnvParams(environment.EnvParams):
    # Defaults populated at make_env time via env.default_params (the
    # parent EnvParams has defaulted fields, so all of ours need defaults too).
    # SGCRL uses literal (5, 5)/(10, 10), which are the TOP-LEFT CORNERS of
    # cells (5, 5)/(10, 10) under floor() discretization. We use cell centers
    # so the renderer shows the agent inside the open cell instead of at the
    # corner-junction of three walls. 0.5-cell shift; algorithm-equivalent.
    fixed_start: jax.Array = struct.field(
        default_factory=lambda: jnp.array([5.5, 5.5], jnp.float32)
    )
    fixed_goal: jax.Array = struct.field(
        default_factory=lambda: jnp.array([10.5, 10.5], jnp.float32)
    )
    resample_start: bool = False
    resample_goal: bool = False
    action_noise: float = 0.01
    goal_threshold: float = 1.0
    # num_substeps is a class attribute on PointSpiralEnv (must be a Python int
    # since it's unrolled at trace time); not a runtime param.
    max_steps_in_episode: int = 100


class PointSpiralEnv(environment.Environment[EnvState, EnvParams]):
    """JAX port of SGCRL's PointEnv with the Spiral11x11 layout."""

    NUM_SUBSTEPS: int = 10  # matches sgcrl/point_env.py:188; unrolled at trace time

    def __init__(
        self,
        fixed_start: tuple[float, float] = (5.5, 5.5),
        fixed_goal: tuple[float, float] = (10.5, 10.5),
    ):
        super().__init__()
        self.env_map = jnp.asarray(SPIRAL11X11)
        self.occupied_map = SPIRAL11X11  # numpy alias for renderers
        self.height, self.width = SPIRAL11X11.shape
        oi, oj = np.where(SPIRAL11X11 == 0)
        self.open_cells = jnp.asarray(np.stack([oi, oj], axis=-1), jnp.float32)
        self.fixed_start = jnp.asarray(fixed_start, jnp.float32)
        self.fixed_goal = jnp.asarray(fixed_goal, jnp.float32)
        # Mirror gridworld's interface so the existing heatmap renderer works.
        self.pos_fixed = self.fixed_start
        self.goal_fixed = self.fixed_goal

    @property
    def default_params(self) -> EnvParams:
        return EnvParams(
            fixed_start=self.fixed_start,
            fixed_goal=self.fixed_goal,
        )

    def _is_blocked(self, pos: jax.Array) -> jax.Array:
        oob = (pos[0] < 0) | (pos[0] >= self.height) | (pos[1] < 0) | (pos[1] >= self.width)
        i = jnp.clip(jnp.floor(pos[0]).astype(jnp.int32), 0, self.height - 1)
        j = jnp.clip(jnp.floor(pos[1]).astype(jnp.int32), 0, self.width - 1)
        return oob | (self.env_map[i, j] == 1)

    def step_env(self, key, state, action, params):
        noise_key = key
        action = action + params.action_noise * jax.random.normal(noise_key, action.shape)
        action = jnp.clip(action, -1.0, 1.0)
        dt = 1.0 / self.NUM_SUBSTEPS

        # Substeps unroll at trace time (10 iters × 2 axes = 20 ops).
        pos = state.pos
        for _ in range(self.NUM_SUBSTEPS):
            for axis in range(2):
                cand = pos.at[axis].add(dt * action[axis])
                blocked = self._is_blocked(cand)
                pos = jnp.where(blocked, pos, cand)

        new_state = state.replace(pos=pos, time=state.time + 1)
        dist = jnp.linalg.norm(pos - state.goal)
        reward = (dist < params.goal_threshold).astype(jnp.float32)
        done = self.is_terminal(new_state, params)
        return (
            jax.lax.stop_gradient(self.get_obs(new_state)),
            jax.lax.stop_gradient(new_state),
            reward,
            done,
            {"discount": self.discount(new_state, params)},
        )

    def reset_env(self, key, params):
        ks, kg, ko_s, ko_g = jax.random.split(key, 4)
        n_open = self.open_cells.shape[0]
        s_cell = self.open_cells[jax.random.randint(ks, (), 0, n_open)]
        g_cell = self.open_cells[jax.random.randint(kg, (), 0, n_open)]
        s_rand = s_cell + jax.random.uniform(ko_s, (2,))
        g_rand = g_cell + jax.random.uniform(ko_g, (2,))
        pos = jax.lax.select(params.resample_start, s_rand, params.fixed_start)
        goal = jax.lax.select(params.resample_goal, g_rand, params.fixed_goal)
        state = EnvState(pos=pos, goal=goal, time=0)
        return self.get_obs(state), state

    def get_obs(self, state, params=None, key=None):
        return state.pos.astype(jnp.float32)

    def is_terminal(self, state, params):
        return state.time >= params.max_steps_in_episode

    @property
    def name(self) -> str:
        return "PointSpiral11x11"

    @property
    def num_actions(self) -> int:
        return 2

    def action_space(self, params=None) -> spaces.Box:
        return spaces.Box(low=-1.0, high=1.0, shape=(2,), dtype=jnp.float32)

    def observation_space(self, params) -> spaces.Box:
        return spaces.Box(
            low=jnp.array([0.0, 0.0], jnp.float32),
            high=jnp.array([float(self.height), float(self.width)], jnp.float32),
            shape=(2,),
            dtype=jnp.float32,
        )

    def state_space(self, params) -> spaces.Dict:
        return spaces.Dict({
            "pos": self.observation_space(params),
            "goal": self.observation_space(params),
            "time": spaces.Discrete(params.max_steps_in_episode),
        })
