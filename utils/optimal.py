"""BFS-based optimal-policy oracle for grid-shaped envs in this repo.

For any env where state space is a 2D grid of cells and the agent has cardinal
mobility, BFS from the goal cell gives the exact shortest-cell-distance value
function. The optimal policy at any position is "step toward the open neighbor
with the lowest BFS distance."

For envs with momentum (pointmass), the same policy is a useful heuristic: pick
a cardinal direction and apply full-magnitude force in that direction. The
agent will overshoot/undershoot at turns but will still make progress along the
BFS-found path.

Top-level entry point: `make_optimal_policy(env, env_params)` dispatches based
on env type. Returns (policy_fn, dist_table) where policy_fn matches the
`GCPolicy` interface — (params, obs, goal, key) -> action — and dist_table is
a numpy (H, W) array of cell distances (INT32_MAX for unreachable).
"""
import collections
from typing import Callable, Tuple

import jax
import jax.numpy as jnp
import numpy as np

from envs.chain import ChainEnv
from envs.gridworld import GridWorld
from envs.point_spiral import PointSpiralEnv
from utils.types import GCPolicy


def _bfs_dist(walls: np.ndarray, goal_cell: tuple[int, int]) -> np.ndarray:
    """4-connected BFS from goal_cell over the wall grid.

    walls: (H, W) numpy, 1 = wall, 0 = open.
    Returns: (H, W) int32 distance to goal; unreachable cells get INT32_MAX.
    """
    H, W = walls.shape
    INF = np.iinfo(np.int32).max
    dist = np.full((H, W), INF, dtype=np.int32)
    gi, gj = goal_cell
    if not (0 <= gi < H and 0 <= gj < W):
        raise ValueError(f"goal_cell {goal_cell} out of bounds for {walls.shape}")
    if walls[gi, gj] == 1:
        raise ValueError(f"goal_cell {goal_cell} is inside a wall")

    dist[gi, gj] = 0
    q: collections.deque[tuple[int, int]] = collections.deque([(gi, gj)])
    while q:
        i, j = q.popleft()
        for di, dj in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
            ni, nj = i + di, j + dj
            if 0 <= ni < H and 0 <= nj < W and walls[ni, nj] == 0 \
                    and dist[ni, nj] > dist[i, j] + 1:
                dist[ni, nj] = dist[i, j] + 1
                q.append((ni, nj))
    return dist


def _make_grid_policy_fn(
    dist: np.ndarray,
    obs_to_cell: Callable[[jax.Array], jax.Array],
    action_lookup: jax.Array,
) -> GCPolicy:
    """Generic policy_fn factory.

    dist: (H, W) numpy distance table (INT32_MAX for unreachable / wall).
    obs_to_cell: jit-friendly fn `obs -> (i, j)` int32 array.
    action_lookup: (4, ...) array where row k is the action for cardinal index k
        (0=up, 1=down, 2=left, 3=right). The action shape/dtype is env-specific.
    """
    H, W = dist.shape
    INF = np.iinfo(np.int32).max
    # Pad with INF so out-of-bounds neighbor lookups return "infinitely far"
    # without needing per-index bounds checks inside the jitted policy.
    padded = np.full((H + 2, W + 2), INF, dtype=np.int32)
    padded[1:-1, 1:-1] = dist
    dist_jax = jnp.asarray(padded)

    def policy_fn(_params, obs, _goal, _key):
        ij = obs_to_cell(obs)  # (2,) int32
        # +1 for the padding offset
        i = jnp.clip(ij[0], 0, H - 1) + 1
        j = jnp.clip(ij[1], 0, W - 1) + 1
        neighbor_dists = jnp.stack([
            dist_jax[i - 1, j],  # up
            dist_jax[i + 1, j],  # down
            dist_jax[i, j - 1],  # left
            dist_jax[i, j + 1],  # right
        ])
        return action_lookup[jnp.argmin(neighbor_dists)]

    return policy_fn


# ============================================================================
# Per-env oracles
# ============================================================================

def _make_point_spiral_oracle(env: PointSpiralEnv) -> Tuple[GCPolicy, np.ndarray]:
    """obs = [pos_y, pos_x], action = (dy, dx) continuous in [-1, 1]^2.
    Spiral env_map convention: 1 = wall, 0 = open.
    """
    walls = np.asarray(env.env_map)
    goal_yx = np.asarray(env.goal_fixed)
    goal_cell = (int(np.floor(goal_yx[0])), int(np.floor(goal_yx[1])))
    dist = _bfs_dist(walls, goal_cell)
    H, W = walls.shape

    def obs_to_cell(obs):
        return jnp.floor(obs[:2]).astype(jnp.int32)

    # action[0] adds to pos[0] (row), action[1] adds to pos[1] (col).
    # Cardinal direction in (di, dj) maps directly to action (di, dj).
    action_lookup = jnp.array([
        [-1.0, 0.0],   # up (di=-1)
        [1.0, 0.0],    # down (di=+1)
        [0.0, -1.0],   # left (dj=-1)
        [0.0, 1.0],    # right (dj=+1)
    ], dtype=jnp.float32)
    return _make_grid_policy_fn(dist, obs_to_cell, action_lookup), dist


def _make_gridworld_oracle(env: GridWorld) -> Tuple[GCPolicy, np.ndarray]:
    """obs = [pos_y, pos_x] (or [y, x, goal_y, goal_x]), action = discrete int 0-3.
    Gridworld env_map convention: 1 = open, 0 = wall  (INVERTED from spiral).
    Gridworld discrete actions per gridworld.py:206:
        directions = [[-1, 0], [0, 1], [1, 0], [0, -1]]  →  0=N, 1=E, 2=S, 3=W
    """
    # Invert convention to match _bfs_dist's expectation (1=wall, 0=open).
    walls = 1 - np.asarray(env.env_map)
    goal_yx = np.asarray(env.goal_fixed)
    goal_cell = (int(goal_yx[0]), int(goal_yx[1]))
    dist = _bfs_dist(walls, goal_cell)
    H, W = walls.shape

    def obs_to_cell(obs):
        return jnp.floor(obs[:2]).astype(jnp.int32)

    # BFS cardinal order: [up, down, left, right]
    # Gridworld action order: 0=N(up), 1=E(right), 2=S(down), 3=W(left)
    # Map BFS idx → gridworld action: 0→0, 1→2, 2→3, 3→1
    action_lookup = jnp.array([0, 2, 3, 1], dtype=jnp.int32)
    return _make_grid_policy_fn(dist, obs_to_cell, action_lookup), dist


def _make_pointmass_oracle(env, env_params) -> Tuple[GCPolicy, np.ndarray]:
    """pointax-based env. obs = [pos_x, pos_y, vel_x, vel_y], action = (force_x, force_y) ∈ [-1, 1]^2.
    pointax maze_map convention: 1 = wall, 0 = open.

    World ↔ cell conversion (per pointax/env.py:302-314):
        i = floor((y_c - pos_y) / scaling)
        j = floor((pos_x + x_c) / scaling)
    Increasing i = decreasing world y, increasing j = increasing world x.
    BFS picks a cardinal (di, dj); we apply force in the world direction that
    moves toward that neighbor cell — full magnitude on one axis.
    """
    walls = np.asarray(env_params.maze_map)
    x_c = float(env_params.x_map_center)
    y_c = float(env_params.y_map_center)
    scaling = float(env_params.maze_size_scaling)

    goal_pos = np.asarray(env._goal_obs[:2])
    gi = int(np.floor((y_c - goal_pos[1]) / scaling))
    gj = int(np.floor((goal_pos[0] + x_c) / scaling))
    goal_cell = (gi, gj)
    dist = _bfs_dist(walls, goal_cell)

    def obs_to_cell(obs):
        # obs[0] = pos_x, obs[1] = pos_y
        i = jnp.floor((y_c - obs[1]) / scaling).astype(jnp.int32)
        j = jnp.floor((obs[0] + x_c) / scaling).astype(jnp.int32)
        return jnp.stack([i, j])

    # Cardinal (di, dj) → world force (fx, fy):
    #   up (i-)    → world y INCREASES → fy = +1
    #   down (i+)  → world y DECREASES → fy = -1
    #   left (j-)  → world x DECREASES → fx = -1
    #   right (j+) → world x INCREASES → fx = +1
    action_lookup = jnp.array([
        [0.0, 1.0],    # up
        [0.0, -1.0],   # down
        [-1.0, 0.0],   # left
        [1.0, 0.0],    # right
    ], dtype=jnp.float32)
    return _make_grid_policy_fn(dist, obs_to_cell, action_lookup), dist


def _make_chain_oracle(env: ChainEnv) -> Tuple[GCPolicy, np.ndarray]:
    """Trivial 1D oracle: action=1 (right) when pos < goal, 0 (left) otherwise.
    dist_table is shape (length,) with dist[i] = |i - goal|.
    """
    length = env.length
    goal = int(env.goal_fixed)
    dist = np.abs(np.arange(length) - goal).astype(np.int32)

    def policy_fn(_params, obs, _goal, _key):
        # obs is shape (1,) float; the agent's position.
        pos = obs[0]
        # Right if behind goal, left if past goal. (Ties → left, which is
        # fine since pos == goal already means we've reached.)
        return jnp.where(pos < goal, jnp.int32(1), jnp.int32(0))

    return policy_fn, dist


def _wrap_epsilon_greedy(policy_fn: GCPolicy, action_space, epsilon: float) -> GCPolicy:
    """Wrap a greedy policy with ε-greedy exploration. With probability
    epsilon, return a uniformly random action from action_space; otherwise
    return the greedy action. `key` (required for sampling) is the same one
    passed into the greedy fn — the underlying greedy oracles ignore it,
    so reusing is safe.
    """
    def eps_policy(params, obs, goal, key):
        coin_key, rand_key = jax.random.split(key)
        greedy = policy_fn(params, obs, goal, key)
        random = action_space.sample(rand_key)
        choose_random = jax.random.uniform(coin_key) < epsilon
        return jnp.where(choose_random, random, greedy)
    return eps_policy


def make_optimal_policy(
    env, env_params, *, epsilon: float = 0.0,
) -> Tuple[GCPolicy, np.ndarray]:
    """Build an oracle policy for any env in this repo.

    Returns (policy_fn, dist_table). policy_fn has signature
    `(params, obs, goal, key) -> action` matching GCPolicy; params/goal are
    ignored (the oracle is deterministic and uses env's fixed goal). When
    `epsilon > 0`, the policy is ε-greedy — with probability `epsilon` it
    returns a uniform random action from `env.action_space(env_params)`,
    otherwise the BFS-greedy action. dist_table is a numpy distance array —
    (length,) for chain, (H, W) for grids — useful as a ground-truth value
    function overlay.
    """
    if isinstance(env, ChainEnv):
        policy_fn, dist = _make_chain_oracle(env)
    elif isinstance(env, PointSpiralEnv):
        policy_fn, dist = _make_point_spiral_oracle(env)
    elif isinstance(env, GridWorld):
        policy_fn, dist = _make_gridworld_oracle(env)
    elif hasattr(env_params, "maze_map") and hasattr(env_params, "x_map_center"):
        policy_fn, dist = _make_pointmass_oracle(env, env_params)
    else:
        raise ValueError(
            f"No oracle policy implemented for env type {type(env).__name__}. "
            f"Supported: ChainEnv, PointSpiralEnv, GridWorld, pointax.PointMazeEnv."
        )

    if epsilon > 0.0:
        policy_fn = _wrap_epsilon_greedy(
            policy_fn, env.action_space(env_params), epsilon,
        )
    return policy_fn, dist
