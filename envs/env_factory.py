from typing import Literal, Tuple

import jax
import jax.numpy as jnp
import pointax
from gymnax.environments import environment
from gymnax.environments import spaces

from envs.chain import ChainEnv
from envs.gridworld import GridWorld, MapLayout
from envs.point_spiral import PointSpiralEnv
from utils.types import Goal

_PointMazeEnv = pointax.PointMazeEnv


class _PointMazeNoGoalEnv(_PointMazeEnv):
    """Pointax wrapper that drops the trailing desired_goal dims from obs.

    Default pointax obs is [position, velocity, desired_goal] (6-d). For
    goal-conditioned RL where the goal flows in separately via get_env_goal,
    duplicating it in the obs is redundant — strip it for a clean 4-d state.
    Mirrors the include_goal_in_obs=False option on gridworld.
    """

    def reset_env(self, key, params):
        obs, state = super().reset_env(key, params)
        return obs[:4], state

    def step_env(self, key, state, action, params):
        obs, state, reward, done, info = super().step_env(key, state, action, params)
        return obs[:4], state, reward, done, info

    def get_obs(self, state, params, key=None):
        return jnp.concatenate([state.position, state.velocity])

    def observation_space(self, params):
        orig = super().observation_space(params)
        return spaces.Box(low=orig.low, high=orig.high, shape=(4,), dtype=orig.dtype)

EnvSpec = Literal[
    "gridworld-open",
    "gridworld-maze",
    "gridworld-umaze",
    "gridworld-smaze",
    "gridworld-spiral",
    "gridworld-twisty",
    "gridworld-labyrinth",
    "gridworld-loops",
    "gridworld-zigzag",
    "gridworld-impossible",
    "gridworld-fourrooms",
    "pointmass-open",
    "pointmass-maze",
    "point-spiral11",
    "chain-100",
]


def _make_pointmaze(layout, maze_id: str, include_goal_in_obs: bool):
    cls = _PointMazeEnv if include_goal_in_obs else _PointMazeNoGoalEnv
    return cls(maze_id=maze_id, reward_type="sparse", custom_maze_layout=layout)


def _pointmaze_goal_obs(env, params, include_goal_in_obs: bool) -> Goal:
    """Compute the env's fixed goal in obs-shape, eagerly. Called once at
    make_env time so get_env_goal can return a cached constant — accessing
    env.default_params lazily inside a jit trace blows up (compute_all_locations
    has a Python int() that fails on tracers).
    """
    _, start_state = env.reset_env(jax.random.PRNGKey(0), params)
    goal_pos = jnp.asarray(start_state.desired_goal)
    zeros = jnp.zeros_like(goal_pos)
    if include_goal_in_obs:
        return jnp.concatenate([goal_pos, zeros, goal_pos])  # (6,)
    return jnp.concatenate([goal_pos, zeros])                # (4,)


def _gridworld_goal_obs(env: GridWorld, include_goal_in_obs: bool) -> Goal:
    g = jnp.asarray(env.goal_fixed)
    if include_goal_in_obs:
        return jnp.concatenate([g, g])  # (4,) — pos + goal_field of obs
    return g                            # (2,)


def make_env(
    env_spec: EnvSpec, *, include_goal_in_obs: bool = False,
) -> Tuple[environment.Environment, environment.TEnvParams]:
    match env_spec:
        case "gridworld-open":
            # 78x27 fully-open room. Optimal path (1,1)->(25,76) is 99 cells.
            # The open-room member of the ~100-BFS standard suite.
            env = GridWorld(layout=MapLayout.LARGE_OPEN, include_goal_in_obs=include_goal_in_obs)
            env._goal_obs = _gridworld_goal_obs(env, include_goal_in_obs)
            return env, env.default_params
        case "gridworld-maze":
            # Goal at (23, 1) — bottom-left — sits at the far end of the
            # zigzag. After row 20's right-side door the agent enters the
            # bottom region at col 23, so (23, 1) forces a full left-to-right
            # traversal of the final corridor. (Default (23, 23) lands the
            # agent right next to the goal after the last door.)
            env = GridWorld(
                layout=MapLayout.BIG_MAZE,
                include_goal_in_obs=include_goal_in_obs,
                goal_fixed=[23, 1],
            )
            env._goal_obs = _gridworld_goal_obs(env, include_goal_in_obs)
            return env, env.default_params
        case "gridworld-umaze":
            # 35x37 single hairpin. Optimal path (1,1)->(1,33) is 100 cells.
            env = GridWorld(layout=MapLayout.U_MAZE, include_goal_in_obs=include_goal_in_obs)
            env._goal_obs = _gridworld_goal_obs(env, include_goal_in_obs)
            return env, env.default_params
        case "gridworld-smaze":
            # 35x7 triple hairpin. Optimal path (1,1)->(5,33) is 100 cells.
            env = GridWorld(layout=MapLayout.S_MAZE, include_goal_in_obs=include_goal_in_obs)
            env._goal_obs = _gridworld_goal_obs(env, include_goal_in_obs)
            return env, env.default_params
        case "gridworld-spiral":
            # 15x15 inward-coiling corridor. Optimal path (1,1)->(7,7) is
            # 96 cells with no shortcuts.
            env = GridWorld(layout=MapLayout.SPIRAL_MAZE, include_goal_in_obs=include_goal_in_obs)
            env._goal_obs = _gridworld_goal_obs(env, include_goal_in_obs)
            return env, env.default_params
        case "gridworld-twisty":
            # 17x17 perfect maze, single solution path + dead-end branches.
            # Optimal path (1,1)->(11,3) is 100 cells.
            env = GridWorld(layout=MapLayout.TWISTY_MAZE, include_goal_in_obs=include_goal_in_obs)
            env._goal_obs = _gridworld_goal_obs(env, include_goal_in_obs)
            return env, env.default_params
        case "gridworld-labyrinth":
            # 19x19 perfect maze, more dead ends than twisty. Optimal path
            # (1,1)->(11,15) is 100 cells.
            env = GridWorld(layout=MapLayout.LABYRINTH, include_goal_in_obs=include_goal_in_obs)
            env._goal_obs = _gridworld_goal_obs(env, include_goal_in_obs)
            return env, env.default_params
        case "gridworld-loops":
            # 19x19 maze WITH loops — multiple distinct routes between states.
            # Optimal path (1,1)->(17,1) is 82 cells. The multimodal
            # future-state distribution is the interesting stress test.
            env = GridWorld(layout=MapLayout.LOOPS_MAZE, include_goal_in_obs=include_goal_in_obs)
            env._goal_obs = _gridworld_goal_obs(env, include_goal_in_obs)
            return env, env.default_params
        case "gridworld-zigzag":
            # 14x17 eight-corridor zigzag. Optimal path (1,1)->(15,1) is
            # 102 cells.
            env = GridWorld(layout=MapLayout.ZIGZAG_MAZE, include_goal_in_obs=include_goal_in_obs)
            env._goal_obs = _gridworld_goal_obs(env, include_goal_in_obs)
            return env, env.default_params
        case "gridworld-impossible":
            # 25x15 zigzag with the goal cell (3,12) sealed inside the first
            # wall block — BFS start->goal is INFINITE, but the goal sits only
            # ~11 cells from the start corridor. Reachable region spans ~100
            # cells. Tests whether the agent lingers near the unreachable goal.
            env = GridWorld(layout=MapLayout.IMPOSSIBLE_MAZE, include_goal_in_obs=include_goal_in_obs)
            env._goal_obs = _gridworld_goal_obs(env, include_goal_in_obs)
            return env, env.default_params
        case "gridworld-fourrooms":
            # 53x53 four-rooms, classic topology. Optimal path (1,1)->(51,51)
            # is 100 cells with two symmetric routes — bimodal future-state
            # distribution before the first doorway.
            env = GridWorld(layout=MapLayout.FOUR_ROOMS_LARGE, include_goal_in_obs=include_goal_in_obs)
            env._goal_obs = _gridworld_goal_obs(env, include_goal_in_obs)
            return env, env.default_params
        case "pointmass-open":
            # 24 cols x 16 rows, walls on the border, fully open interior.
            # 'R' spawn cell and 'G' goal cell sit at opposite corners.
            _W, _H = 24, 16
            LARGE_OPEN_LAYOUT = (
                    [[1] * _W]
                    + [[1, "R"] + [0] * (_W - 3) + [1]]
                    + [[1] + [0] * (_W - 2) + [1] for _ in range(_H - 4)]
                    + [[1] + [0] * (_W - 3) + ["G", 1]]
                    + [[1] * _W]
            )
            env = _make_pointmaze(LARGE_OPEN_LAYOUT, "LargeOpen", include_goal_in_obs)
            # Zero position noise so spawn/goal sit exactly at the R/G cell centers.
            params = env.default_params.replace(position_noise_range=0.0)
            env._goal_obs = _pointmaze_goal_obs(env, params, include_goal_in_obs)
            return env, params
        case "pointmass-maze":
            # 25 x 25 zigzag corridor mirroring gridworld's BIG_MAZE. Horizontal
            # walls at rows 4, 8, 12, 16, 20 with doors alternating right/left.
            # Spawn (1, 1), goal (23, 23). Step is ~max_velocity*dt=0.05 cells,
            # so even one corridor traversal exceeds 100 actions.
            _R = "R"
            _G = "G"
            _open_row = [1] + [0] * 23 + [1]
            _door_right = [1] * 23 + [0, 1]
            _door_left = [1, 0] + [1] * 23
            BIG_MAZE_LAYOUT = (
                [[1] * 25]
                + [[1, _R] + [0] * 22 + [1]]
                + [_open_row, _open_row]
                + [_door_right]
                + [_open_row, _open_row, _open_row]
                + [_door_left]
                + [_open_row, _open_row, _open_row]
                + [_door_right]
                + [_open_row, _open_row, _open_row]
                + [_door_left]
                + [_open_row, _open_row, _open_row]
                + [_door_right]
                + [_open_row, _open_row]
                + [[1] + [0] * 22 + [_G, 1]]
                + [[1] * 25]
            )
            env = _make_pointmaze(BIG_MAZE_LAYOUT, "BigMaze", include_goal_in_obs)
            params = env.default_params.replace(position_noise_range=0.0)
            env._goal_obs = _pointmaze_goal_obs(env, params, include_goal_in_obs)
            return env, params
        case "point-spiral11":
            # JAX port of SGCRL's PointEnv with the Spiral11x11 layout.
            # Fixed start (5, 5) and goal (10, 10) match SGCRL's
            # fixed_goal_dict in lp_contrastive.py.
            env = PointSpiralEnv()
            env._goal_obs = env.fixed_goal.astype(jnp.float32)
            return env, env.default_params
        case "chain-100":
            # Length-100 discrete chain. Start at 0, goal at 99, action 1=right.
            # Optimal solve = 99 right-actions. Random walk = ~length² steps.
            env = ChainEnv(length=100)
            env._goal_obs = jnp.asarray([float(env.length - 1)], jnp.float32)
            return env, env.default_params
        case _:
            raise ValueError(f"Unknown env_spec: {env_spec!r}")


def get_env_goal(env: environment.Environment) -> Goal:
    """Return the fixed env goal in obs-shape, precomputed by make_env and
    cached on env._goal_obs. Safe to call inside a jit trace — it's a constant
    array lookup, no env property access or Python coercions.
    """
    return env._goal_obs
