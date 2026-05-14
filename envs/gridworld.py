"""JAX implementation of grid-world navigation environments.

Includes the classic Four Rooms layout (Sutton et al., 1999) plus a few other
preset layouts. Choose a layout by passing a `MapLayout` enum value or its
string equivalent to `GridWorld(layout=...)`.

Source: Comparable to https://github.com/howardh/gym-fourrooms Since gymnax
automatically resets env at done, we abstract different resets
"""

import dataclasses
from enum import Enum
from typing import Any

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
from flax import struct

from gymnax.environments import environment, spaces


@struct.dataclass
class EnvState(environment.EnvState):
    pos: jax.Array
    goal: jax.Array
    time: int


@struct.dataclass
class EnvParams(environment.EnvParams):
    fail_prob: float = 1.0 / 3
    resample_init_pos: bool = False
    resample_goal_pos: bool = False
    max_steps_in_episode: int = 500


class MapLayout(str, Enum):
    """Named map layouts available to `GridWorld`."""

    FOUR_ROOMS = "four_rooms"
    EMPTY = "empty"
    TWO_ROOMS = "two_rooms"
    HALLWAY = "hallway"
    LARGE_OPEN = "large_open"
    BIG_MAZE = "big_maze"
    U_MAZE = "u_maze"
    S_MAZE = "s_maze"
    SPIRAL_MAZE = "spiral_maze"
    TWISTY_MAZE = "twisty_maze"
    LABYRINTH = "labyrinth"
    LOOPS_MAZE = "loops_maze"
    ZIGZAG_MAZE = "zigzag_maze"
    IMPOSSIBLE_MAZE = "impossible_maze"
    FOUR_ROOMS_LARGE = "four_rooms_large"


@dataclasses.dataclass(frozen=True)
class LayoutSpec:
    """Static description of a single map layout."""

    str_map: str
    default_pos: tuple[int, int]
    default_goal: tuple[int, int]


_FOUR_ROOMS_MAP = """
xxxxxxxxxxxxx
x     x     x
x     x     x
x           x
x     x     x
x     x     x
xx xxxx     x
x     xxx xxx
x     x     x
x     x     x
x           x
x     x     x
xxxxxxxxxxxxx"""

_EMPTY_MAP = """
xxxxxxxxxxxxx
x           x
x           x
x           x
x           x
x           x
x           x
x           x
x           x
x           x
x           x
x           x
xxxxxxxxxxxxx"""

_TWO_ROOMS_MAP = """
xxxxxxxxxxxxx
x     x     x
x     x     x
x     x     x
x     x     x
x     x     x
x           x
x     x     x
x     x     x
x     x     x
x     x     x
x     x     x
xxxxxxxxxxxxx"""

_HALLWAY_MAP = """
xxxxxxxxxxxxx
x           x
x           x
x           x
xxxxxxxxxxxxx"""

# 78 cols x 27 rows, fully open interior. Spawn (1, 1) and goal (25, 76) at
# opposite corners — Manhattan distance 99, the open-room member of the
# ~100-BFS standard suite.
_LARGE_OPEN_MAP = """
xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx
x                                                                            x
x                                                                            x
x                                                                            x
x                                                                            x
x                                                                            x
x                                                                            x
x                                                                            x
x                                                                            x
x                                                                            x
x                                                                            x
x                                                                            x
x                                                                            x
x                                                                            x
x                                                                            x
x                                                                            x
x                                                                            x
x                                                                            x
x                                                                            x
x                                                                            x
x                                                                            x
x                                                                            x
x                                                                            x
x                                                                            x
x                                                                            x
x                                                                            x
xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx"""

# 25 cols x 25 rows zigzag corridor. Horizontal walls at rows 4, 8, 12, 16, 20
# with doors alternating right/left/right/left/right. Shortest path from
# (1, 1) to (23, 23) is ~132 cells — > 100 actions even on the optimal route.
_BIG_MAZE_MAP = """
xxxxxxxxxxxxxxxxxxxxxxxxx
x                       x
x                       x
x                       x
xxxxxxxxxxxxxxxxxxxxxxx x
x                       x
x                       x
x                       x
x xxxxxxxxxxxxxxxxxxxxxxx
x                       x
x                       x
x                       x
xxxxxxxxxxxxxxxxxxxxxxx x
x                       x
x                       x
x                       x
x xxxxxxxxxxxxxxxxxxxxxxx
x                       x
x                       x
x                       x
xxxxxxxxxxxxxxxxxxxxxxx x
x                       x
x                       x
x                       x
xxxxxxxxxxxxxxxxxxxxxxxxx"""


# 36x38 U-maze: a single hairpin with a 3-cell-wide corridor. Down the left
# arm (cols 1-3), across the bottom (rows 34-36), up the right arm (cols
# 32-34). Shortest path (1,1)->(1,34) is 99 cells.
_U_MAZE_MAP = """
xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx
x   xxxxxxxxxxxxxxxxxxxxxxxxxxxx   x
x   xxxxxxxxxxxxxxxxxxxxxxxxxxxx   x
x   xxxxxxxxxxxxxxxxxxxxxxxxxxxx   x
x   xxxxxxxxxxxxxxxxxxxxxxxxxxxx   x
x   xxxxxxxxxxxxxxxxxxxxxxxxxxxx   x
x   xxxxxxxxxxxxxxxxxxxxxxxxxxxx   x
x   xxxxxxxxxxxxxxxxxxxxxxxxxxxx   x
x   xxxxxxxxxxxxxxxxxxxxxxxxxxxx   x
x   xxxxxxxxxxxxxxxxxxxxxxxxxxxx   x
x   xxxxxxxxxxxxxxxxxxxxxxxxxxxx   x
x   xxxxxxxxxxxxxxxxxxxxxxxxxxxx   x
x   xxxxxxxxxxxxxxxxxxxxxxxxxxxx   x
x   xxxxxxxxxxxxxxxxxxxxxxxxxxxx   x
x   xxxxxxxxxxxxxxxxxxxxxxxxxxxx   x
x   xxxxxxxxxxxxxxxxxxxxxxxxxxxx   x
x   xxxxxxxxxxxxxxxxxxxxxxxxxxxx   x
x   xxxxxxxxxxxxxxxxxxxxxxxxxxxx   x
x   xxxxxxxxxxxxxxxxxxxxxxxxxxxx   x
x   xxxxxxxxxxxxxxxxxxxxxxxxxxxx   x
x   xxxxxxxxxxxxxxxxxxxxxxxxxxxx   x
x   xxxxxxxxxxxxxxxxxxxxxxxxxxxx   x
x   xxxxxxxxxxxxxxxxxxxxxxxxxxxx   x
x   xxxxxxxxxxxxxxxxxxxxxxxxxxxx   x
x   xxxxxxxxxxxxxxxxxxxxxxxxxxxx   x
x   xxxxxxxxxxxxxxxxxxxxxxxxxxxx   x
x   xxxxxxxxxxxxxxxxxxxxxxxxxxxx   x
x   xxxxxxxxxxxxxxxxxxxxxxxxxxxx   x
x   xxxxxxxxxxxxxxxxxxxxxxxxxxxx   x
x   xxxxxxxxxxxxxxxxxxxxxxxxxxxx   x
x   xxxxxxxxxxxxxxxxxxxxxxxxxxxx   x
x   xxxxxxxxxxxxxxxxxxxxxxxxxxxx   x
x   xxxxxxxxxxxxxxxxxxxxxxxxxxxx   x
x                                  x
x                                  x
x                                  x
xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx"""

# 35x7 S-maze: three single-cell corridors (rows 1, 3, 5) joined by doors on
# alternating sides. Shortest path (1,1)->(5,33) is 100 cells.
_S_MAZE_MAP = """
xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx
x                                 x
xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx x
x                                 x
x xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx
x                                 x
xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx"""

# 15x15 spiral: a single corridor coiling inward clockwise from the outer ring
# to the center. Shortest path (1,1)->(7,7) is 96 cells, no shortcuts.
_SPIRAL_MAZE_MAP = """
xxxxxxxxxxxxxxx
x             x
xxxxxxxxxxxxx x
x           x x
x xxxxxxxxx x x
x x       x x x
x x xxxxx x x x
x x x   x x x x
x x x xxx x x x
x x x     x x x
x x xxxxxxx x x
x x         x x
x xxxxxxxxxxx x
x             x
xxxxxxxxxxxxxxx"""


# 17x17 perfect maze (recursive-backtracker, seed 18). Single winding solution
# path with a handful of dead-end branches — no loops. Shortest path
# (1,1)->(11,3) is 100 cells. Stresses buffer coverage: a noisy policy spends
# time in dead ends that aren't on the optimal route.
_TWISTY_MAZE_MAP = """
xxxxxxxxxxxxxxxxx
x   x     x     x
xxx x xxx xxxxx x
x x x   x       x
x x xxx xxxxxxx x
x x     x       x
x xxxxxxx xxxxxxx
x   x     x     x
x x x xxxxx xxx x
x x   x   x   x x
x xxxxx x xxx x x
x x     x     x x
x xxxxxxxxxxxxx x
x               x
xxxxxxxxxxxxxxx x
x               x
xxxxxxxxxxxxxxxxx"""

# 19x19 perfect maze (recursive-backtracker, seed 18). Bigger version of
# _TWISTY_MAZE_MAP with more dead ends. Shortest path (1,1)->(11,15) is 100.
_LABYRINTH_MAP = """
xxxxxxxxxxxxxxxxxxx
x   x     x       x
xxx x xxx xxxxxxx x
x x x   x       x x
x x xxx xxxxxxx x x
x x     x       x x
x xxxxxxx xxxxxxx x
x   x     x       x
x x x xxxxx x xxxxx
x x   x     x     x
x xxxxx xxxxxxxxx x
x x             x x
x xxxxxxxxxxxxxxx x
x                 x
xxxxxxxxxxxxxxxxx x
x           x     x
x x xxxxxxxxx xxxxx
x x               x
xxxxxxxxxxxxxxxxxxx"""

# 19x19 maze WITH loops (recursive-backtracker + ~10% extra walls removed,
# seed 53). 32 junction cells — there are multiple distinct routes between
# most pairs of states. Shortest path (1,1)->(17,1) is 82. The multimodal
# future-state distribution makes this the interesting stress test for the
# contrastive critic (a single (s,a) can lead to several disjoint regions).
_LOOPS_MAZE_MAP = """
xxxxxxxxxxxxxxxxxxx
x   x         x   x
xxx xxxxx xxx x x x
x x       x x x x x
x xxxxxxxxx x x xxx
x           x x   x
x x x x x xxx x   x
x     x       x x x
xxxxx xxxxxx xx x x
x   x x   x     x x
x x x x x x xxx   x
x x x       x x   x
x x xxxxxxxxx x x x
x x     x     x x x
x x xxx x xxx x   x
x x   x x x   x   x
x xxx xxx x xxxxx x
x   x     x       x
xxxxxxxxxxxxxxxxxxx"""


# 14x17 zigzag: eight single-cell corridors joined by doors on alternating
# sides. Shortest path (1,1)->(15,1) is 102 cells.
_ZIGZAG_MAZE_MAP = """
xxxxxxxxxxxxxx
x            x
xxxxxxxxxxxx x
x            x
x xxxxxxxxxxxx
x            x
xxxxxxxxxxxx x
x            x
x xxxxxxxxxxxx
x            x
xxxxxxxxxxxx x
x            x
x xxxxxxxxxxxx
x            x
xxxxxxxxxxxx x
x            x
xxxxxxxxxxxxxx"""

# 25x15 impossible maze: a 4-corridor zigzag with 3-thick walls. The goal
# (3, 12) is a single open cell embedded in the first wall block, sealed on
# all four sides. BFS start->goal is infinite, but the goal sits only ~11
# cells from the start corridor — the agent can repeatedly get *near* the
# goal (cell (1,12) is directly above it) without ever reaching it. Tests
# whether the policy/critic make the agent linger by the unreachable goal.
# Reachable region still spans ~100 cells.
_IMPOSSIBLE_MAZE_MAP = """
xxxxxxxxxxxxxxxxxxxxxxxxx
x                       x
xxxxxxxxxxxxxxxxxxxxxxx x
xxxxxxxxxxxx xxxxxxxxxx x
xxxxxxxxxxxxxxxxxxxxxxx x
x                       x
x xxxxxxxxxxxxxxxxxxxxxxx
x xxxxxxxxxxxxxxxxxxxxxxx
x xxxxxxxxxxxxxxxxxxxxxxx
x                       x
xxxxxxxxxxxxxxxxxxxxxxx x
xxxxxxxxxxxxxxxxxxxxxxx x
xxxxxxxxxxxxxxxxxxxxxxx x
x                       x
xxxxxxxxxxxxxxxxxxxxxxxxx"""


# 53x53 four-rooms: four 25x25 rooms split by a central cross of walls, with
# one doorway per wall segment (classic four-rooms topology). Shortest path
# (1,1)->(51,51) is 100 cells — there are two symmetric routes (via the
# top-right room or the bottom-left room), so the future-state distribution
# is genuinely bimodal at states before the first doorway.
_FOUR_ROOMS_LARGE_MAP = """
xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx
x                         x                         x
x                         x                         x
x                         x                         x
x                         x                         x
x                         x                         x
x                         x                         x
x                         x                         x
x                         x                         x
x                         x                         x
x                         x                         x
x                         x                         x
x                         x                         x
x                                                   x
x                         x                         x
x                         x                         x
x                         x                         x
x                         x                         x
x                         x                         x
x                         x                         x
x                         x                         x
x                         x                         x
x                         x                         x
x                         x                         x
x                         x                         x
x                         x                         x
xxxxxxxxxxxxx xxxxxxxxxxxxxxxxxxxxxxxxx xxxxxxxxxxxxx
x                         x                         x
x                         x                         x
x                         x                         x
x                         x                         x
x                         x                         x
x                         x                         x
x                         x                         x
x                         x                         x
x                         x                         x
x                         x                         x
x                         x                         x
x                         x                         x
x                                                   x
x                         x                         x
x                         x                         x
x                         x                         x
x                         x                         x
x                         x                         x
x                         x                         x
x                         x                         x
x                         x                         x
x                         x                         x
x                         x                         x
x                         x                         x
x                         x                         x
xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx"""


LAYOUTS: dict[MapLayout, LayoutSpec] = {
    MapLayout.FOUR_ROOMS: LayoutSpec(_FOUR_ROOMS_MAP, (4, 1), (8, 9)),
    MapLayout.EMPTY: LayoutSpec(_EMPTY_MAP, (1, 1), (11, 11)),
    MapLayout.TWO_ROOMS: LayoutSpec(_TWO_ROOMS_MAP, (3, 1), (3, 11)),
    MapLayout.HALLWAY: LayoutSpec(_HALLWAY_MAP, (2, 1), (2, 11)),
    MapLayout.LARGE_OPEN: LayoutSpec(_LARGE_OPEN_MAP, (1, 1), (25, 76)),
    MapLayout.BIG_MAZE: LayoutSpec(_BIG_MAZE_MAP, (1, 1), (23, 23)),
    MapLayout.U_MAZE: LayoutSpec(_U_MAZE_MAP, (1, 1), (1, 34)),
    MapLayout.S_MAZE: LayoutSpec(_S_MAZE_MAP, (1, 1), (5, 33)),
    MapLayout.SPIRAL_MAZE: LayoutSpec(_SPIRAL_MAZE_MAP, (1, 1), (7, 7)),
    MapLayout.TWISTY_MAZE: LayoutSpec(_TWISTY_MAZE_MAP, (1, 1), (11, 3)),
    MapLayout.LABYRINTH: LayoutSpec(_LABYRINTH_MAP, (1, 1), (11, 15)),
    MapLayout.LOOPS_MAZE: LayoutSpec(_LOOPS_MAZE_MAP, (1, 1), (17, 1)),
    MapLayout.ZIGZAG_MAZE: LayoutSpec(_ZIGZAG_MAZE_MAP, (1, 1), (15, 1)),
    MapLayout.IMPOSSIBLE_MAZE: LayoutSpec(_IMPOSSIBLE_MAZE_MAP, (1, 1), (3, 12)),
    MapLayout.FOUR_ROOMS_LARGE: LayoutSpec(_FOUR_ROOMS_LARGE_MAP, (1, 1), (51, 51)),
}


def get_layout(layout: "MapLayout | str") -> LayoutSpec:
    """Resolve a layout enum or string to its `LayoutSpec`."""
    return LAYOUTS[MapLayout(layout)]


def string_to_bool_map(str_map: str) -> jax.Array:
    """Convert string map into boolean walking map."""
    bool_map = []
    for row in str_map.split("\n")[1:]:
        bool_map.append([r == " " for r in row])
    return jnp.array(bool_map)


class GridWorld(environment.Environment[EnvState, EnvParams]):
    """JAX grid-world navigation environment with selectable map layouts."""

    def __init__(
        self,
        layout: "MapLayout | str" = MapLayout.FOUR_ROOMS,
        use_visual_obs: bool = False,
        include_goal_in_obs: bool = True,
        goal_fixed: list[int] | None = None,
        pos_fixed: list[int] | None = None,
    ):
        super().__init__()
        self.layout = MapLayout(layout)
        spec = get_layout(self.layout)
        self.env_map = string_to_bool_map(spec.str_map)
        self.occupied_map = 1 - self.env_map
        coords = []
        for y in range(self.env_map.shape[0]):
            for x in range(self.env_map.shape[1]):
                if self.env_map[y, x]:  # If it's an open space
                    coords.append([y, x])
        self.coords = jnp.array(coords)
        self.directions = jnp.array([[-1, 0], [0, 1], [1, 0], [0, -1]])

        # Any open space in the map can be a goal for the agent
        self.available_goals = self.coords

        # Whether to use 3D visual observation
        # Channel ID 0 - Wall (1) or not occupied (0)
        # Channel ID 1 - Agent location in maze
        self.use_visual_obs = use_visual_obs
        # Non-visual obs: True -> [pos_y, pos_x, goal_y, goal_x] (4-dim)
        #                 False -> [pos_y, pos_x]                  (2-dim)
        # Goal is always tracked internally on EnvState; this only controls
        # whether it is exposed to the agent via the observation.
        self.include_goal_in_obs = include_goal_in_obs

        # Set fixed goal and position if we dont resample each time
        if goal_fixed is None:
            goal_fixed = list(spec.default_goal)
        if pos_fixed is None:
            pos_fixed = list(spec.default_pos)
        self.goal_fixed = jnp.array(goal_fixed)
        self.pos_fixed = jnp.array(pos_fixed)

    @property
    def default_params(self) -> EnvParams:
        # Default environment parameters
        return EnvParams()

    def step_env(
        self,
        key: jax.Array,
        state: EnvState,
        action: int | float | jax.Array,
        params: EnvParams,
    ) -> tuple[jax.Array, EnvState, jax.Array, jax.Array, dict[Any, Any]]:
        """Perform single timestep state transition."""
        key_random, key_action = jax.random.split(key)
        # Sample whether to choose a random action
        choose_random = jax.random.uniform(key_random, ()) < params.fail_prob * 4 / 3
        action = jax.lax.select(
            choose_random, self.action_space(params).sample(key_action), action
        )

        p = state.pos + self.directions[action]
        in_map = self.env_map[p[0], p[1]]
        new_pos = jax.lax.select(in_map, p, state.pos)
        reward = jnp.logical_and(
            new_pos[0] == state.goal[0], new_pos[1] == state.goal[1]
        ).astype(jnp.float32)

        # Update state dict and evaluate termination conditions
        state = EnvState(pos=new_pos, goal=state.goal, time=state.time + 1)
        done = self.is_terminal(state, params)
        return (
            jax.lax.stop_gradient(self.get_obs(state)),
            jax.lax.stop_gradient(state),
            reward,
            done,
            {"discount": self.discount(state, params)},
        )

    def reset_env(
        self, key: jax.Array, params: EnvParams
    ) -> tuple[jax.Array, EnvState]:
        """Reset environment state by sampling initial position."""
        # Reset both the agents position and the goal location
        key_goal, key_pos = jax.random.split(key, 2)
        goal_new = reset_goal(key_goal, self.available_goals, params)
        # Only use resampled position if specified in EnvParams
        goal = jax.lax.select(params.resample_goal_pos, goal_new, self.goal_fixed)

        pos_new = reset_pos(key_pos, self.coords, goal)
        pos = jax.lax.select(params.resample_init_pos, pos_new, self.pos_fixed)
        state = EnvState(pos=pos, goal=goal, time=0)
        return self.get_obs(state), state

    def get_obs(self, state: EnvState, params=None, key=None) -> jax.Array:
        """Return observation from raw state trafo."""
        if not self.use_visual_obs:
            fields = [state.pos[0], state.pos[1]]
            if self.include_goal_in_obs:
                fields += [state.goal[0], state.goal[1]]
            return jnp.array(fields, dtype=jnp.float32)
        else:
            agent_map = jnp.zeros(self.occupied_map.shape)
            agent_map = agent_map.at[state.pos[1], state.pos[0]].set(1)
            obs_array = jnp.stack([self.occupied_map, agent_map], axis=2)
            return obs_array

    def is_terminal(self, state: EnvState, params: EnvParams) -> jax.Array:
        """Check whether state is terminal."""
        # Check number of steps in episode termination condition
        done_steps = state.time >= params.max_steps_in_episode
        # Check if agent has found the goal
        done_goal = jnp.logical_and(
            state.pos[0] == state.goal[0],
            state.pos[1] == state.goal[1],
        )
        done = jnp.logical_or(done_goal, done_steps)
        return done

    @property
    def name(self) -> str:
        """Environment name."""
        return f"GridWorld-{self.layout.value}"

    @property
    def num_actions(self) -> int:
        """Number of actions possible in environment."""
        return 4

    def action_space(self, params: EnvParams | None = None) -> spaces.Discrete:
        """Action space of the environment."""
        return spaces.Discrete(4)

    def observation_space(self, params: EnvParams) -> spaces.Box:
        """Observation space of the environment."""
        if self.use_visual_obs:
            return spaces.Box(0, 1, (*self.occupied_map.shape, 2), jnp.float32)
        else:
            n_features = 4 if self.include_goal_in_obs else 2
            return spaces.Box(
                jnp.min(self.coords), jnp.max(self.coords), (n_features,), jnp.float32
            )

    def state_space(self, params: EnvParams) -> spaces.Dict:
        """State space of the environment."""
        return spaces.Dict(
            {
                "pos": spaces.Box(
                    jnp.min(self.coords),
                    jnp.max(self.coords),
                    (2,),
                    jnp.float32,
                ),
                "goal": spaces.Box(
                    jnp.min(self.coords),
                    jnp.max(self.coords),
                    (2,),
                    jnp.float32,
                ),
                "time": spaces.Discrete(params.max_steps_in_episode),
            }
        )

    def render(self, state: EnvState, _: EnvParams):
        """Small utility for plotting the agent's state."""

        fig, ax = plt.subplots()
        ax.imshow(self.occupied_map, cmap="Greys")
        ax.annotate(
            "A",
            fontsize=20,
            xy=(state.pos[1], state.pos[0]),
            xycoords="data",
            xytext=(state.pos[1] - 0.3, state.pos[0] + 0.25),
        )
        ax.annotate(
            "G",
            fontsize=20,
            xy=(state.goal[1], state.goal[0]),
            xycoords="data",
            xytext=(state.goal[1] - 0.3, state.goal[0] + 0.25),
        )
        ax.set_xticks([])
        ax.set_yticks([])
        return fig, ax


def reset_goal(key: jax.Array, available_goals: jax.Array, _: EnvParams) -> jax.Array:
    """Reset the goal state/position in the environment."""
    goal_index = jax.random.randint(key, (), 0, available_goals.shape[0])
    goal = available_goals[goal_index][:]
    return goal


def reset_pos(key: jax.Array, coords: jax.Array, goal: jax.Array) -> jax.Array:
    """Reset the position of the agent."""
    pos_index = jax.random.randint(key, (), 0, coords.shape[0] - 1)
    collision = jnp.logical_and(
        coords[pos_index][0] == goal[0], coords[pos_index][1] == goal[1]
    )
    pos_index = jax.lax.select(collision, coords.shape[0] - 1, pos_index)
    return coords[pos_index][:]
