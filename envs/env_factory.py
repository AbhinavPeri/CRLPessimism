from typing import Tuple

import pointax
from gymnax.environments import environment

from config import EnvSpec
from envs.gridworld import GridWorld, MapLayout


def make_env(env_spec: EnvSpec) -> Tuple[environment.Environment, environment.TEnvParams]:
    match env_spec:
        case "gridworld-open":
            env = GridWorld(layout=MapLayout.LARGE_OPEN, include_goal_in_obs=False)
            return env, env.default_params
        case "gridworld-maze":
            env = GridWorld(layout=MapLayout.BIG_MAZE, include_goal_in_obs=False)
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
            env = pointax.make_custom(LARGE_OPEN_LAYOUT, maze_id="LargeOpen")
            # Zero position noise so spawn/goal sit exactly at the R/G cell centers.
            params = env.default_params.replace(position_noise_range=0.0)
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
            env = pointax.make_custom(BIG_MAZE_LAYOUT, maze_id="BigMaze")
            params = env.default_params.replace(position_noise_range=0.0)
            return env, params
        case _:
            raise ValueError(f"Unknown env_spec: {env_spec!r}")
