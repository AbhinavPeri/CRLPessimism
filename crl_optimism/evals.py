"""Visualization helpers for crl_optimism.

Each renderer is split into (compute, draw):
  - compute: jitted GPU computation, returns plain JAX arrays
  - draw:    host-side matplotlib that consumes those arrays

Splitting lets runner.py fuse all GPU compute (overlay sample + max-Q + rollout)
into one jit dispatch, then run matplotlib on the host afterwards.
"""
from typing import Any, Callable, Tuple

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
import pointax
from gymnax.environments import environment
from gymnax.environments.spaces import Discrete, Space
from matplotlib.figure import Figure

from crl_optimism.losses import energy_fn
from crl_optimism.networks import CriticParams, Networks
from envs.env_factory import EnvSpec, get_env_goal
from envs.chain import ChainEnv
from envs.gridworld import GridWorld

PointmassBins: int = 64

HeatmapCompute = Callable[[CriticParams], jax.Array]                          # (critic_params) -> v: (H, W)
HeatmapDraw = Callable[[jax.Array, jax.Array], Figure]                        # (v, sampled_obs) -> Figure
VideoCompute = Callable[[Any, jax.Array], Tuple[jax.Array, jax.Array]]        # (actor_params, key) -> (obs_traj, term_traj)
VideoDraw = Callable[[jax.Array, jax.Array], Tuple[np.ndarray, int]]          # (obs_traj, term_traj) -> (frames TCHW, n_actual)


# =============================================================================
# Buffer overlay sample
# =============================================================================

def sample_obs_for_overlay(
    replay_buffer, buffer_state, key: jax.Array,
    fraction: float = 0.1, mode: str = "random",
) -> jax.Array:
    """Pull observations from the buffer for the heatmap scatter overlay.

    mode="random": uniform random observations from across all sampled
        trajectories and timesteps. Shows the agent's overall visitation.
    mode="last":   the last observation in each sampled trajectory. Shows
        where trajectories ended (often near the goal once the policy learns
        it, or wherever the agent got stuck if it didn't).
    """
    viz_batch = replay_buffer.sample(buffer_state, key).experience
    if mode == "last":
        # (B, T, obs_dim) -> (B, obs_dim)
        return viz_batch.observation[:, -1, :]
    if mode == "random":
        flat_obs = viz_batch.observation.reshape(-1, viz_batch.observation.shape[-1])
        n_sample = max(1, int(flat_obs.shape[0] * fraction))
        sub_key = jax.random.fold_in(key, 1)
        idx = jax.random.randint(sub_key, (n_sample,), 0, flat_obs.shape[0])
        return flat_obs[idx]
    raise ValueError(f"unknown overlay mode: {mode!r}")


# =============================================================================
# Critic heatmap
# =============================================================================

# For continuous-action envs (pointmass), grid-sample actions to approximate
# max_a Q(s, a, g). Each axis is sampled at this resolution → action_grid has
# resolution^action_dim points (e.g. 9^2 = 81 candidates per state).
_CONTINUOUS_ACTION_SAMPLES = 9


def make_critic_heatmap_renderer(
    env: environment.Environment,
    env_params: environment.EnvParams,
    networks: Networks,
    *,
    env_spec: EnvSpec,
    energy_fn_name: str,
) -> Tuple[HeatmapCompute, HeatmapDraw]:
    """Returns (compute, draw) for the max_a Q(s, a, g_env) heatmap.

    `g_env` is the env's fixed goal (in obs-shape, via env._goal_obs). Discrete
    actions are enumerated; continuous actions are grid-sampled.
    """
    if env_spec.startswith("gridworld"):
        return _make_gridworld_heatmap(env, env_params, networks, energy_fn_name)
    if env_spec.startswith("pointmass"):
        return _make_pointmass_heatmap(env, env_params, networks, energy_fn_name)
    if env_spec == "point-spiral11":
        return _make_point_spiral_heatmap(env, env_params, networks, energy_fn_name)
    if env_spec.startswith("chain"):
        return _make_chain_heatmap(env, env_params, networks, energy_fn_name)
    raise ValueError(f"No heatmap renderer for env_spec={env_spec!r}")


def _make_max_q_compute(
    networks, state_grid, action_grid, goal_obs, energy_fn_name, output_shape,
):
    """Build a jitted compute_max_q(critic_params) → V(s) ≈ max_a Q(s, a, g).

    state_grid: (n_states, state_dim)
    action_grid: (n_actions, action_dim)
    goal_obs:   (goal_dim,) — fixed env goal in obs-shape
    output_shape: (H, W) for reshape of the n_states output
    """
    n_states = state_grid.shape[0]
    n_actions = action_grid.shape[0]
    state_dim = state_grid.shape[-1]
    action_dim = action_grid.shape[-1]
    sa_input = jnp.concatenate(
        [
            jnp.broadcast_to(state_grid[:, None, :], (n_states, n_actions, state_dim)),
            jnp.broadcast_to(action_grid[None, :, :], (n_states, n_actions, action_dim)),
        ],
        axis=-1,
    ).reshape(n_states * n_actions, state_dim + action_dim)

    @jax.jit
    def compute_max_q(critic_params: CriticParams) -> jax.Array:
        sa_repr = networks["sa_encoder"].apply(critic_params["sa_encoder"], sa_input)
        g_repr = networks["g_encoder"].apply(critic_params["g_encoder"], goal_obs[None, :])
        q = energy_fn(energy_fn_name, sa_repr, g_repr)        # (n_states*n_actions,)
        v = jnp.max(q.reshape(n_states, n_actions), axis=-1)  # (n_states,)
        return v.reshape(*output_shape)

    return compute_max_q


def _make_point_spiral_heatmap(env, env_params, networks, energy_fn_name) -> Tuple[HeatmapCompute, HeatmapDraw]:
    """Continuous-action heatmap for PointSpiralEnv (mirrors pointmass approach
    but uses the gridworld figure for the 2D maze visual). Open-cell mask uses
    env.env_map; cell centers are state samples; actions are a 9x9 grid in
    [-1, 1]^2 matching the env's continuous action space.
    """
    env_map = np.asarray(env.env_map)
    H, W = env_map.shape

    yy, xx = np.meshgrid(np.arange(H), np.arange(W), indexing="ij")
    # State grid: cell centers (yi + 0.5, xi + 0.5) match the env's float position semantics.
    state_grid = jnp.asarray(
        (np.stack([yy, xx], axis=-1) + 0.5).reshape(-1, 2), jnp.float32,
    )

    axis = jnp.linspace(-1.0, 1.0, _CONTINUOUS_ACTION_SAMPLES)
    mesh = jnp.meshgrid(axis, axis, indexing="ij")
    action_grid = jnp.stack([m.flatten() for m in mesh], axis=-1)
    n_actions = action_grid.shape[0]

    goal_obs = jnp.asarray(env._goal_obs).astype(jnp.float32)
    compute = _make_max_q_compute(
        networks, state_grid, action_grid, goal_obs, energy_fn_name, (H, W),
    )

    start_yx = np.asarray(env.pos_fixed)
    goal_yx = np.asarray(env.goal_fixed)

    def draw(v: jax.Array, sampled_obs: jax.Array) -> Figure:
        # Spiral env_map: 1=wall, 0=open. Mask v over open cells.
        masked = np.where(env_map == 0, np.asarray(v), np.nan)
        return _point_spiral_heatmap_figure(env_map, masked, sampled_obs, start_yx, goal_yx, n_actions)

    return compute, draw


def _point_spiral_heatmap_figure(env_map, masked_v, sampled_obs, start_yx, goal_yx, n_actions) -> Figure:
    """Like _gridworld_heatmap_figure but with imshow extent so env continuous
    coords align with display coords (so (5.5, 5.5) renders inside cell (5, 5)).
    """
    H, W = env_map.shape
    sampled = np.asarray(sampled_obs)

    fig, ax = plt.subplots(figsize=(max(W * 0.4, 4), max(H * 0.4, 3)))
    ax.imshow(env_map, cmap="Greys", vmin=0, vmax=1, extent=[0, W, H, 0])  # 1=wall
    im = ax.imshow(masked_v, cmap="viridis", extent=[0, W, H, 0], alpha=0.85)

    # No jitter for spiral overlay — positions are already continuous.
    ax.scatter(
        sampled[:, 1], sampled[:, 0],
        c="red", s=15, alpha=0.4, zorder=2.5, linewidths=0,
        label=f"buffer obs (n={len(sampled)})",
    )
    _draw_start_goal(ax, start_yx[1], start_yx[0], goal_yx[1], goal_yx[0])
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    _strip_axes(ax)
    ax.set_title(f"max_a Q(s, a, g_env)  —  goal=({goal_yx[0]},{goal_yx[1]}), |A|={n_actions} sampled")
    ax.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    return fig


def _make_chain_heatmap(env: ChainEnv, env_params, networks, energy_fn_name) -> Tuple[HeatmapCompute, HeatmapDraw]:
    """Chain critic heatmap. For a 1D state space with discrete actions, a
    per-action line plot is much more informative than a thin max-Q strip:
    you can directly see whether the critic has learned Q(s, right) >
    Q(s, left) at every state. compute() returns shape (L, |A|).
    """
    length = env.length
    state_grid = jnp.asarray(np.arange(length)[:, None], jnp.float32)   # (L, 1)
    n_actions = 2
    action_grid = jax.nn.one_hot(jnp.arange(n_actions), n_actions, dtype=jnp.float32)
    goal_obs = jnp.asarray(env._goal_obs).astype(jnp.float32)
    state_dim = state_grid.shape[-1]
    action_dim = action_grid.shape[-1]
    # All (s, a) pairs as one batch.
    sa_input = jnp.concatenate([
        jnp.broadcast_to(state_grid[:, None, :], (length, n_actions, state_dim)),
        jnp.broadcast_to(action_grid[None, :, :], (length, n_actions, action_dim)),
    ], axis=-1).reshape(length * n_actions, state_dim + action_dim)

    @jax.jit
    def compute(critic_params: CriticParams) -> jax.Array:
        sa_repr = networks["sa_encoder"].apply(critic_params["sa_encoder"], sa_input)
        g_repr = networks["g_encoder"].apply(critic_params["g_encoder"], goal_obs[None, :])
        q = energy_fn(energy_fn_name, sa_repr, g_repr)        # (L * |A|,)
        return q.reshape(length, n_actions)                   # (L, |A|)

    start = int(env.pos_fixed)
    goal = int(env.goal_fixed)
    action_names = ["left", "right"]

    def draw(q: jax.Array, sampled_obs: jax.Array) -> Figure:
        return _chain_heatmap_figure(np.asarray(q), np.asarray(sampled_obs),
                                      start, goal, action_names)

    return compute, draw


def _chain_heatmap_figure(q, sampled_obs, start, goal, action_names) -> Figure:
    """Two-panel figure:
      • top: Q(s, a) curves for each action, with vertical lines marking
        start/goal. A dashed black line shows max_a Q for reference.
      • bottom: histogram of buffer-sampled positions (visitation density).
    """
    L, A = q.shape
    fig, (ax_q, ax_buf) = plt.subplots(
        2, 1, figsize=(10, 4.5),
        gridspec_kw={"height_ratios": [4, 1]}, dpi=120, sharex=True,
    )

    xs = np.arange(L)
    palette = ["tab:red", "tab:blue", "tab:green", "tab:orange"]
    for a in range(A):
        name = action_names[a] if a < len(action_names) else f"a={a}"
        ax_q.plot(xs, q[:, a], color=palette[a % len(palette)],
                  label=f"Q(s, {name})", linewidth=1.8)
    ax_q.plot(xs, q.max(axis=1), color="black", linestyle="--",
              linewidth=1, alpha=0.5, label="max_a Q")

    # Start / goal markers (vertical dotted lines + text labels at the top).
    ax_q.axvline(start, color="red",  linestyle=":", linewidth=1.5, alpha=0.8)
    ax_q.axvline(goal,  color="lime", linestyle=":", linewidth=1.5, alpha=0.8)
    ymax = ax_q.get_ylim()[1]
    ax_q.text(start, ymax, f" start={start}", ha="left",  va="top",
              color="red",   fontsize=9, weight="bold")
    ax_q.text(goal,  ymax, f"goal={goal} ",  ha="right", va="top",
              color="green", fontsize=9, weight="bold")

    ax_q.set_ylabel("Q(s, a, g_env)")
    ax_q.set_title(f"Chain critic — |S|={L}, |A|={A}")
    ax_q.legend(loc="lower right", fontsize=9, framealpha=0.9)
    ax_q.grid(True, alpha=0.3)

    # Bottom panel: visitation histogram from the buffer.
    if len(sampled_obs) > 0:
        s = np.asarray(sampled_obs).reshape(-1)
        ax_buf.hist(s, bins=L, range=(-0.5, L - 0.5),
                    color="tab:red", alpha=0.6, edgecolor="none")
    ax_buf.set_xlabel("state (position)")
    ax_buf.set_ylabel(f"buffer obs\n(n={len(sampled_obs)})", fontsize=8)
    ax_buf.set_xlim(-0.5, L - 0.5)
    ax_buf.grid(True, alpha=0.3, axis="x")

    fig.tight_layout()
    return fig


_GRIDWORLD_ACTION_NAMES = ("up", "right", "down", "left")


def _pick_stay_action(env_map: np.ndarray, pos: np.ndarray, directions: np.ndarray) -> int:
    """Find an action whose effect at `pos` is "stay in place" (target cell is
    wall or out of bounds). Used for the reverse-Q heatmap so the fixed (s, a)
    represents "what goals does the critic associate with staying at the
    start?". Falls back to action 0 if every direction is open.
    """
    H, W = env_map.shape
    for a in range(directions.shape[0]):
        dy, dx = int(directions[a, 0]), int(directions[a, 1])
        ny, nx = int(pos[0]) + dy, int(pos[1]) + dx
        if not (0 <= ny < H and 0 <= nx < W) or not bool(env_map[ny, nx]):
            return a
    return 0


def _make_gridworld_heatmap(env: GridWorld, env_params, networks, energy_fn_name) -> Tuple[HeatmapCompute, HeatmapDraw]:
    """Three-panel critic visualization for gridworld:
      (1) fwd: max_a Q(s, a, g_env) with argmax-direction arrows
      (2) rev: Q(s_start, a_stay, g) over all goals g
      (3) buffer state density (2D histogram)

    compute() returns a dict of jax arrays; draw() builds the figure.
    """
    env_map = np.asarray(env.env_map)
    H, W = env_map.shape
    n_actions = int(env.action_space(env_params).n)
    directions = np.asarray(env.directions)  # (n_actions, 2) in (drow, dcol)

    yy, xx = np.meshgrid(np.arange(H), np.arange(W), indexing="ij")
    state_grid = jnp.asarray(np.stack([yy, xx], axis=-1).reshape(-1, 2), jnp.float32)
    action_grid = jax.nn.one_hot(jnp.arange(n_actions), n_actions, dtype=jnp.float32)
    goal_obs = jnp.asarray(env._goal_obs).astype(jnp.float32)
    state_dim = state_grid.shape[-1]
    action_dim = action_grid.shape[-1]

    # Forward: all (s, a) pairs, fixed g = env._goal_obs
    fwd_sa = jnp.concatenate([
        jnp.broadcast_to(state_grid[:, None, :], (H * W, n_actions, state_dim)),
        jnp.broadcast_to(action_grid[None, :, :], (H * W, n_actions, action_dim)),
    ], axis=-1).reshape(H * W * n_actions, state_dim + action_dim)

    # Reverse: fixed (s_start, a_stay), vary g over the whole grid.
    start_yx = np.asarray(env.pos_fixed)
    goal_yx = np.asarray(env.goal_fixed)
    stay_action_idx = _pick_stay_action(env_map, start_yx, directions)
    sa_fixed = jnp.concatenate([
        jnp.asarray(start_yx, jnp.float32),
        jax.nn.one_hot(jnp.asarray(stay_action_idx), n_actions, dtype=jnp.float32),
    ])[None, :]

    @jax.jit
    def compute(critic_params: CriticParams) -> dict:
        sa_repr_fwd = networks["sa_encoder"].apply(critic_params["sa_encoder"], fwd_sa)
        g_repr_env = networks["g_encoder"].apply(critic_params["g_encoder"], goal_obs[None, :])
        q_fwd = energy_fn(energy_fn_name, sa_repr_fwd, g_repr_env).reshape(H, W, n_actions)
        v_fwd = jnp.max(q_fwd, axis=-1)
        a_argmax = jnp.argmax(q_fwd, axis=-1)

        sa_repr_rev = networks["sa_encoder"].apply(critic_params["sa_encoder"], sa_fixed)
        g_repr_grid = networks["g_encoder"].apply(critic_params["g_encoder"], state_grid)
        v_rev = energy_fn(energy_fn_name, sa_repr_rev, g_repr_grid).reshape(H, W)
        return {"fwd_v": v_fwd, "fwd_argmax": a_argmax, "rev_v": v_rev}

    def draw(v_arr, sampled_obs: jax.Array) -> Figure:
        return _gridworld_heatmap_figure(
            env_map, v_arr, np.asarray(sampled_obs), start_yx, goal_yx,
            stay_action_idx, directions, n_actions,
        )

    return compute, draw


def _make_pointmass_heatmap(env, env_params, networks, energy_fn_name) -> Tuple[HeatmapCompute, HeatmapDraw]:
    geom = _pointmass_heatmap_geometry(env, env_params)

    # State grid is what _pointmass_heatmap_geometry built: obs-shape per cell
    # with zero velocity (and goal_field if include_goal_in_obs).
    state_grid = geom["grid_obs"]

    # Continuous action grid in [-1, 1]^2 — pointmass action_space is Box(2,).
    action_dim = int(env.action_space(env_params).shape[0])
    axis = jnp.linspace(-1.0, 1.0, _CONTINUOUS_ACTION_SAMPLES)
    mesh = jnp.meshgrid(*([axis] * action_dim), indexing="ij")
    action_grid = jnp.stack([m.flatten() for m in mesh], axis=-1)
    n_actions = action_grid.shape[0]

    goal_obs = jnp.asarray(env._goal_obs).astype(jnp.float32)
    compute = _make_max_q_compute(
        networks, state_grid, action_grid, goal_obs, energy_fn_name,
        (PointmassBins, PointmassBins),
    )

    def draw(v: jax.Array, sampled_obs: jax.Array) -> Figure:
        masked = np.where(geom["open_mask"], np.asarray(v), np.nan)
        return _pointmass_heatmap_figure(
            geom["maze_map"], masked, sampled_obs,
            geom["start_pos"], geom["goal_pos"], geom["extent"], geom["map_dims"],
            n_actions,
        )

    return compute, draw


def _pointmass_heatmap_geometry(env: pointax.PointMazeEnv, env_params: pointax.EnvParams) -> dict:
    """Pre-compute static geometry for the pointmass heatmap (grid, masks, start/goal)."""
    maze_map = np.asarray(env_params.maze_map)
    map_h, map_w = maze_map.shape
    scale = float(env_params.maze_size_scaling)
    x_c, y_c = float(env_params.x_map_center), float(env_params.y_map_center)
    extent = (-x_c, x_c, -y_c, y_c)

    # row 0 is at y_max so the (BINS, BINS) array aligns with imshow's default origin.
    xs = jnp.linspace(-x_c, x_c, PointmassBins)
    ys = jnp.linspace(y_c, -y_c, PointmassBins)
    xx, yy = jnp.meshgrid(xs, ys, indexing="xy")
    grid_pos = jnp.stack([xx, yy], axis=-1)

    # Deterministic reset.
    start_obs, start_state = env.reset_env(jax.random.PRNGKey(0), env_params)
    fixed_goal = jnp.asarray(start_state.desired_goal)

    # g_encoder takes obs-shape (goal == state). Build a synthetic obs at each
    # grid cell: position varies, velocity is zero, and (only if the env's obs
    # includes the desired_goal) goal field set to the env's constant goal.
    obs_dim = int(env.observation_space(env_params).shape[0])
    zeros_vel = jnp.zeros((PointmassBins, PointmassBins, 2))
    if obs_dim == 6:
        goal_field = jnp.broadcast_to(fixed_goal, (PointmassBins, PointmassBins, 2))
        grid_obs = jnp.concatenate([grid_pos, zeros_vel, goal_field], axis=-1).reshape(-1, 6)
    else:
        grid_obs = jnp.concatenate([grid_pos, zeros_vel], axis=-1).reshape(-1, 4)

    sa_input = jnp.concatenate([start_obs, jnp.zeros((2,))])[None]

    # Wall mask in bin coords — mirrors PointMazeEnv._world_to_cell.
    cell_i = jnp.clip(jnp.floor((y_c - yy) / scale).astype(jnp.int32), 0, map_h - 1)
    cell_j = jnp.clip(jnp.floor((xx + x_c) / scale).astype(jnp.int32), 0, map_w - 1)
    open_mask = np.asarray(env_params.maze_map[cell_i, cell_j] != 1)

    return dict(
        maze_map=maze_map, grid_obs=grid_obs, sa_input=sa_input, extent=extent,
        open_mask=open_mask, start_pos=np.asarray(start_obs[:2]),
        goal_pos=np.asarray(fixed_goal), map_dims=(map_h, map_w),
    )


def _gridworld_heatmap_figure(
    env_map, v_arr, sampled_obs, start_yx, goal_yx,
    stay_action_idx, directions, n_actions,
) -> Figure:
    """3-panel side-by-side figure. Panels share map background; only the
    overlay differs:
      • fwd : max_a Q(s, a, g_env), arrows = argmax_a direction
      • rev : Q(s_start, a_stay, g) over goals
      • buf : 2D histogram of buffer observations (state density)
    """
    H, W = env_map.shape
    fwd_v = np.asarray(v_arr["fwd_v"])
    fwd_argmax = np.asarray(v_arr["fwd_argmax"])
    rev_v = np.asarray(v_arr["rev_v"])
    fwd_masked = np.where(env_map, fwd_v, np.nan)
    rev_masked = np.where(env_map, rev_v, np.nan)

    if len(sampled_obs) > 0:
        s = np.asarray(sampled_obs)
        hist, _, _ = np.histogram2d(
            s[:, 0], s[:, 1],
            bins=[np.arange(H + 1) - 0.5, np.arange(W + 1) - 0.5],
        )
    else:
        hist = np.zeros((H, W))
    hist_masked = np.where(env_map & (hist > 0), hist, np.nan)

    panel_w = max(W * 0.35, 3.5)
    panel_h = max(H * 0.35, 3.0)
    fig, axes = plt.subplots(1, 3, figsize=(panel_w * 3, panel_h), dpi=120)

    # --- Panel 1: fwd Q + argmax arrows -----------------------------------
    ax = axes[0]
    ax.imshow(1 - env_map, cmap="Greys", vmin=0, vmax=1)
    im = ax.imshow(fwd_masked, cmap="viridis")
    # Arrows at each open cell. directions[a] = (drow, dcol). In image axes
    # with origin='upper' the y-axis is inverted, so quiver's v=drow already
    # points the right way on screen.
    open_yx = np.argwhere(env_map.astype(bool))
    drows = directions[fwd_argmax][..., 0]
    dcols = directions[fwd_argmax][..., 1]
    Y = open_yx[:, 0]
    X = open_yx[:, 1]
    U = dcols[Y, X]
    V = drows[Y, X]
    ax.quiver(
        X, Y, U, V, color="white", pivot="middle",
        scale=1.0, scale_units="xy", angles="xy",
        width=0.005, headwidth=4, headlength=4, alpha=0.9, zorder=2.5,
    )
    _draw_start_goal(ax, start_yx[1], start_yx[0], goal_yx[1], goal_yx[0])
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    _strip_axes(ax)
    ax.set_title(f"fwd: max_a Q(s, a, g_env)\ngoal=({goal_yx[0]},{goal_yx[1]}), |A|={n_actions}")
    ax.legend(loc="upper right", fontsize=8)

    # --- Panel 2: rev Q (fixed s, a; vary g) ------------------------------
    ax = axes[1]
    ax.imshow(1 - env_map, cmap="Greys", vmin=0, vmax=1)
    im = ax.imshow(rev_masked, cmap="viridis")
    a_name = (_GRIDWORLD_ACTION_NAMES[stay_action_idx]
              if stay_action_idx < len(_GRIDWORLD_ACTION_NAMES)
              else f"a={stay_action_idx}")
    ax.scatter(
        start_yx[1], start_yx[0], c="red", s=140, marker="o",
        edgecolors="white", linewidths=1.5,
        label=f"fixed s=({start_yx[0]},{start_yx[1]})\nfixed a={a_name!r} (wall→stay)",
        zorder=3,
    )
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    _strip_axes(ax)
    ax.set_title("rev: Q(s_start, a_stay, g)\nover all goals g")
    ax.legend(loc="upper right", fontsize=8)

    # --- Panel 3: buffer state density ------------------------------------
    ax = axes[2]
    ax.imshow(1 - env_map, cmap="Greys", vmin=0, vmax=1)
    im = ax.imshow(hist_masked, cmap="Reds")
    _draw_start_goal(ax, start_yx[1], start_yx[0], goal_yx[1], goal_yx[0])
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    _strip_axes(ax)
    ax.set_title(f"buffer state density\n(n={len(sampled_obs)})")
    ax.legend(loc="upper right", fontsize=8)

    fig.tight_layout()
    return fig


def _pointmass_heatmap_figure(
    maze_map, masked_v, sampled_obs, start_pos, goal_pos, extent, map_dims, n_actions,
) -> Figure:
    map_h, map_w = map_dims
    sampled = np.asarray(sampled_obs)

    fig, ax = plt.subplots(figsize=(map_w * 0.4, map_h * 0.4))
    ax.imshow(np.asarray(maze_map), cmap="Greys", vmin=0, vmax=1, extent=extent, alpha=0.5)
    im = ax.imshow(masked_v, cmap="viridis", extent=extent)
    # Pointmass obs is (x, y, ...) in world coords matching extent.
    ax.scatter(
        sampled[:, 0], sampled[:, 1],
        c="red", s=20, alpha=0.5, zorder=2.5, linewidths=0,
        label=f"buffer obs (n={len(sampled)})",
    )
    _draw_start_goal(ax, *start_pos, *goal_pos)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    _strip_axes(ax)
    ax.set_title(
        f"max_a Q(s, a, g_env)  —  goal=({goal_pos[0]:.1f},{goal_pos[1]:.1f}), |A|={n_actions} sampled"
    )
    ax.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    return fig


def _draw_start_goal(ax, start_x, start_y, goal_x, goal_y) -> None:
    ax.scatter(start_x, start_y, c="red", s=140, marker="o", edgecolors="white",
               linewidths=1.5, label="start", zorder=3)
    ax.scatter(goal_x, goal_y, c="lime", s=180, marker="*", edgecolors="black",
               linewidths=1.0, label="goal", zorder=3)


def _strip_axes(ax) -> None:
    ax.set_xticks([])
    ax.set_yticks([])


# =============================================================================
# Rollout video
# =============================================================================

def make_rollout_video_renderer(
    env: environment.Environment,
    env_params: environment.EnvParams,
    networks: Networks,
    action_space: Space,
    *,
    env_spec: EnvSpec,
    max_steps: int,
    frame_stride: int = 5,
) -> Tuple[VideoCompute, VideoDraw]:
    """Returns (compute, draw):

      compute(actor_params, key) -> (obs_traj, term_traj)
        Jitted single-env rollout up to max_steps. obs_traj: (max_steps, obs_dim);
        term_traj: (max_steps,) bool, True from first done onwards. Built ONCE
        — actor_params flow in at runtime, no per-call recompile.

      draw(obs_traj, term_traj) -> (frames, n_actual)
        Host-side matplotlib per frame; truncates at first terminal step.
        Renders every `frame_stride`-th step to bound render time on long
        episodes (matplotlib is ~3ms/frame). frames shape (n_rendered, 3, H, W)
        uint8, ready for wandb.Video. n_actual is the true (unsampled) length.
    """
    compute = _make_jitted_rollout(env, env_params, networks, action_space, max_steps)

    if env_spec.startswith("gridworld"):
        render_frame = _make_gridworld_frame_renderer(env)
    elif env_spec.startswith("pointmass"):
        render_frame = _make_pointmass_frame_renderer(env, env_params)
    elif env_spec == "point-spiral11":
        render_frame = _make_point_spiral_frame_renderer(env)
    elif env_spec.startswith("chain"):
        render_frame = _make_chain_frame_renderer(env)
    else:
        raise ValueError(f"No rollout renderer for env_spec={env_spec!r}")

    def draw(obs_traj: jax.Array, term_traj: jax.Array) -> Tuple[np.ndarray, int]:
        term_np = np.asarray(term_traj)
        n_actual = int(np.argmax(term_np)) + 1 if term_np.any() else max_steps
        obs_np = np.asarray(obs_traj[:n_actual:frame_stride])
        frames = np.stack([render_frame(o) for o in obs_np], axis=0)      # (T, H, W, 3)
        return np.transpose(frames, (0, 3, 1, 2)), n_actual               # (T, 3, H, W)

    return compute, draw


def _make_jitted_rollout(env, env_params, networks: Networks, action_space, max_steps: int):
    """Single-env rollout that takes actor_params at runtime (built once)."""
    actor = networks["actor"]
    is_discrete = isinstance(action_space, Discrete)
    goal = jnp.asarray(env._goal_obs).astype(jnp.float32)

    @jax.jit
    def rollout(actor_params, key):
        key, reset_key = jax.random.split(key)
        obs, env_state = env.reset_env(reset_key, env_params)

        def step(carry, _):
            key, obs, env_state, terminated = carry
            key, ak, sk = jax.random.split(key, 3)
            output = actor.apply(actor_params, jnp.concatenate([obs, goal], axis=-1))
            if is_discrete:
                action = jax.random.categorical(ak, output)
            else:
                mean, log_std = output
                std = jnp.exp(log_std)
                action = jnp.tanh(mean + std * jax.random.normal(ak, shape=mean.shape))
            next_obs, env_state, _, done, _ = env.step_env(sk, env_state, action, env_params)
            terminated = jnp.logical_or(terminated, done)
            return (key, next_obs, env_state, terminated), (obs, terminated)

        _, (obs_traj, term_traj) = jax.lax.scan(
            step, (key, obs, env_state, jnp.array(False)), None, length=max_steps,
        )
        return obs_traj, term_traj

    return rollout


def _make_point_spiral_frame_renderer(env) -> Callable[[np.ndarray], np.ndarray]:
    """Frame renderer for PointSpiralEnv, styled to match pointax's render():
    circle patches for the agent (green) and goal (red) with a light-red goal
    threshold disk. extent=[0, W, H, 0] so env continuous coords align with
    display coords. PointSpiral doesn't expose robot_radius/goal_threshold as
    params, so we hardcode visually-reasonable values for the 11×11 grid.
    """
    import matplotlib.patches as patches
    env_map = np.asarray(env.env_map)
    H, W = env_map.shape
    goal_yx = np.asarray(env.goal_fixed)
    AGENT_RADIUS = 0.3
    GOAL_RADIUS = 0.25
    GOAL_THRESHOLD = 1.0  # matches PointSpiralEnv's EnvParams.goal_threshold

    def render_frame(obs: np.ndarray) -> np.ndarray:
        fig, ax = plt.subplots(figsize=(W * 0.3, H * 0.3), dpi=150)
        ax.set_aspect("equal")
        ax.axis("off")
        # 1=wall, so invert to put walls dark and open cells light.
        maze_visual = (env_map != 1).astype(float)
        ax.imshow(maze_visual, cmap="gray", extent=[0, W, H, 0],
                  origin="upper", vmin=0, vmax=1, interpolation="nearest")
        # Goal threshold disk (light red).
        ax.add_patch(patches.Circle(
            (goal_yx[1], goal_yx[0]), GOAL_THRESHOLD,
            color="red", alpha=0.2, zorder=8,
        ))
        # Goal marker (red).
        ax.add_patch(patches.Circle(
            (goal_yx[1], goal_yx[0]), GOAL_RADIUS,
            color="red", alpha=1.0, zorder=10,
        ))
        # Agent (green).
        ax.add_patch(patches.Circle(
            (obs[1], obs[0]), AGENT_RADIUS,
            color="green", alpha=1.0, zorder=11,
        ))
        fig.tight_layout(pad=0)
        frame = _fig_to_array(fig)
        plt.close(fig)
        return frame

    return render_frame


def _make_gridworld_frame_renderer(env: GridWorld) -> Callable[[np.ndarray], np.ndarray]:
    env_map = np.asarray(env.env_map)
    H, W = env_map.shape
    goal_yx = np.asarray(env.goal_fixed)

    def render_frame(obs: np.ndarray) -> np.ndarray:
        fig, ax = plt.subplots(figsize=(max(W * 0.3, 3), max(H * 0.3, 3)))
        ax.imshow(1 - env_map, cmap="Greys", vmin=0, vmax=1)
        ax.scatter(obs[1], obs[0], c="red", s=200, marker="o",
                   edgecolors="white", linewidths=1.5, zorder=3)
        ax.scatter(goal_yx[1], goal_yx[0], c="lime", s=180, marker="*",
                   edgecolors="black", linewidths=1.0, zorder=3)
        _strip_axes(ax)
        fig.tight_layout(pad=0)
        frame = _fig_to_array(fig)
        plt.close(fig)
        return frame

    return render_frame


def _make_chain_frame_renderer(env: ChainEnv) -> Callable[[np.ndarray], np.ndarray]:
    """Single-row frame: draw the chain as a horizontal track, mark start/goal,
    place a green dot at the agent's current position.
    """
    import matplotlib.patches as patches
    length = env.length
    start = int(env.pos_fixed)
    goal = int(env.goal_fixed)

    def render_frame(obs: np.ndarray) -> np.ndarray:
        fig, ax = plt.subplots(figsize=(max(length * 0.1, 6), 1.2), dpi=120)
        ax.set_xlim(-0.5, length - 0.5)
        ax.set_ylim(-1, 1)
        ax.set_yticks([])
        ax.set_xticks([0, start, goal, length - 1])
        # Track (light gray strip).
        ax.add_patch(patches.Rectangle(
            (-0.5, -0.25), length, 0.5, color="lightgray", zorder=1,
        ))
        # Goal marker (red star).
        ax.scatter([goal], [0], c="red", s=180, marker="*",
                   edgecolors="black", linewidths=1.0, zorder=3)
        # Start marker (small red circle).
        ax.scatter([start], [0], c="red", s=60, marker="o",
                   edgecolors="white", linewidths=1.0, alpha=0.6, zorder=2)
        # Agent (green circle).
        ax.scatter([float(obs[0])], [0], c="green", s=200, marker="o",
                   edgecolors="white", linewidths=1.5, zorder=4)
        ax.spines[["top", "right", "left"]].set_visible(False)
        fig.tight_layout(pad=0.2)
        frame = _fig_to_array(fig)
        plt.close(fig)
        return frame

    return render_frame


def _make_pointmass_frame_renderer(env: pointax.PointMazeEnv, env_params: pointax.EnvParams) -> Callable[[np.ndarray], np.ndarray]:
    """Use pointax's native render() (pointax/env.py:430) by reconstructing
    a minimal EnvState from the rollout obs. obs is [pos_x, pos_y, vel_x, vel_y]
    per _PointMazeNoGoalEnv.get_obs; we plug env._goal_obs[:2] in as the
    desired_goal so the rendered goal marker matches the actor's goal target.
    Returns an (H, W, 3) uint8 frame matching the other frame renderers.
    """
    from pointax.types import EnvState as PointaxState
    goal_pos = jnp.asarray(env._goal_obs[:2]).astype(jnp.float32)

    def render_frame(obs: np.ndarray) -> np.ndarray:
        state = PointaxState(
            position=jnp.asarray(obs[:2]),
            velocity=jnp.asarray(obs[2:4]),
            desired_goal=goal_pos,
            time=0,  # not used by render
        )
        return env.render(state, env_params, mode="rgb_array")

    return render_frame


def _fig_to_array(fig: Figure) -> np.ndarray:
    """Render a matplotlib Figure to (H, W, 3) uint8 numpy."""
    fig.canvas.draw()
    buf = np.asarray(fig.canvas.buffer_rgba())  # (H, W, 4)
    return buf[..., :3].copy()


# =============================================================================
# Data-only MI diagnostic
#
# Computes an empirical upper bound on what the contrastive critic CAN learn
# from the buffer, independent of the trained model. For each future offset k,
# bins (s_t, a_t, s_{t+k}) into a joint histogram and computes:
#     I(s, a; g_k) = Σ p(s,a,g) log[ p(s,a,g) / (p(s,a) p(g)) ]   (nats)
#     H(g_k)         (marginal goal entropy)
#     H(g_k | s, a)  (conditional)
# At convergence, the InfoNCE / binary_nce critic recovers at most I(s,a;g_k).
# If this is small at the geometric-mean offset 1/(1-γ), the loss has nothing
# to learn no matter how long you train.
# =============================================================================

MIDiagnosticsCompute = Callable[[Any, jax.Array], Tuple[jax.Array, jax.Array]]   # (buffer_state, key) -> (obs, actions)
MIDiagnosticsDraw = Callable[[np.ndarray, np.ndarray], Figure]                    # (obs, actions) -> Figure

_MI_DEFAULT_OFFSETS = (1, 2, 5, 10, 20, 50, 100, 200)


def make_mi_diagnostics_renderer(
    env: environment.Environment,
    env_params: environment.EnvParams,
    replay_buffer,
    *,
    env_spec: EnvSpec,
    gamma: float,
    offsets: Tuple[int, ...] = _MI_DEFAULT_OFFSETS,
) -> Tuple[MIDiagnosticsCompute, MIDiagnosticsDraw]:
    """Returns (compute, draw) for the data-only MI diagnostic.

    Returns (None, None) for env types where binning isn't implemented yet
    (pointmass, point-spiral). Runner should skip logging in that case.
    """
    if env_spec.startswith("gridworld"):
        binner = _gridworld_binner(env, env_params)
    elif env_spec.startswith("chain"):
        binner = _chain_binner(env, env_params)
    else:
        return None, None

    @jax.jit
    def compute(buffer_state, key) -> Tuple[jax.Array, jax.Array]:
        """Sample a fresh batch of trajectories. Returns observations and
        actions as JAX arrays — the host does the binning and MI math."""
        batch = replay_buffer.sample(buffer_state, key).experience
        return batch.observation, batch.action

    def draw(obs: np.ndarray, actions: np.ndarray) -> Figure:
        return _mi_diagnostics_figure(
            np.asarray(obs), np.asarray(actions), binner, gamma, offsets,
        )

    return compute, draw


def _gridworld_binner(env: GridWorld, env_params) -> dict:
    """State binner for gridworld envs. Returns dict with helpers + sizes."""
    env_map = np.asarray(env.env_map)
    H, W = env_map.shape
    n_actions = int(env.action_space(env_params).n)

    def state_to_bin(obs: np.ndarray) -> np.ndarray:
        """obs shape (..., 2) in (y, x); returns flat cell index (...,)."""
        y = obs[..., 0].astype(np.int64)
        x = obs[..., 1].astype(np.int64)
        return y * W + x

    def action_to_bin(action: np.ndarray) -> np.ndarray:
        return action.astype(np.int64)

    return dict(
        state_to_bin=state_to_bin,
        action_to_bin=action_to_bin,
        n_states=H * W,
        n_actions=n_actions,
        name="gridworld",
    )


def _chain_binner(env: ChainEnv, env_params) -> dict:
    """State binner for chain envs. State is shape (1,) with the agent's position."""
    length = env.length
    n_actions = 2

    def state_to_bin(obs: np.ndarray) -> np.ndarray:
        return obs[..., 0].astype(np.int64)

    def action_to_bin(action: np.ndarray) -> np.ndarray:
        return action.astype(np.int64)

    return dict(
        state_to_bin=state_to_bin,
        action_to_bin=action_to_bin,
        n_states=length,
        n_actions=n_actions,
        name="chain",
    )


def _empirical_mi_and_entropies(
    s_bins: np.ndarray, a_bins: np.ndarray, g_bins: np.ndarray,
    n_states: int, n_actions: int,
) -> Tuple[float, float, float]:
    """Joint binning + MI in nats. All inputs are flat int arrays of equal length.
    Returns (I(s,a;g), H(g), H(g|s,a)). For sparse joints we keep only nonzero
    bins to avoid 0·log0 hazards and a 625·4·625 = 1.56M dense allocation.
    """
    sa_flat = s_bins * n_actions + a_bins                       # (N,)
    n_sa = n_states * n_actions

    # Encode (sa, g) into a single int for np.bincount.
    joint_idx = sa_flat * n_states + g_bins
    joint_counts = np.bincount(joint_idx, minlength=n_sa * n_states)
    total = joint_counts.sum()
    if total == 0:
        return 0.0, 0.0, 0.0

    p_joint = joint_counts / total
    p_joint_mat = p_joint.reshape(n_sa, n_states)
    p_sa = p_joint_mat.sum(axis=1)                              # (n_sa,)
    p_g = p_joint_mat.sum(axis=0)                               # (n_states,)

    # Nonzero joint cells only.
    nz = joint_counts.nonzero()[0]
    p_nz = p_joint[nz]
    sa_idx_nz = nz // n_states
    g_idx_nz = nz % n_states

    log_p_joint = np.log(p_nz)
    log_p_sa = np.log(p_sa[sa_idx_nz])
    log_p_g = np.log(p_g[g_idx_nz])

    mi = float(np.sum(p_nz * (log_p_joint - log_p_sa - log_p_g)))

    p_g_nz = p_g[p_g > 0]
    h_g = float(-np.sum(p_g_nz * np.log(p_g_nz)))

    # H(g|s,a) = H(s,a,g) − H(s,a) = (mi-based identity) H(g) − I(s,a;g).
    h_g_given_sa = h_g - mi
    return mi, h_g, h_g_given_sa


def _mi_diagnostics_figure(
    obs: np.ndarray, actions: np.ndarray, binner: dict, gamma: float,
    offsets: Tuple[int, ...],
) -> Figure:
    """obs shape (B, T, obs_dim); actions shape (B, T)."""
    B, T = obs.shape[:2]
    state_bins = binner["state_to_bin"](obs)                    # (B, T)
    action_bins = binner["action_to_bin"](actions)              # (B, T)
    n_states = binner["n_states"]
    n_actions = binner["n_actions"]

    ks: list[int] = []
    mi_vals: list[float] = []
    h_g_vals: list[float] = []
    h_cond_vals: list[float] = []
    for k in offsets:
        if k >= T:
            continue
        s = state_bins[:, : T - k].reshape(-1)
        a = action_bins[:, : T - k].reshape(-1)
        g = state_bins[:, k:].reshape(-1)
        mi, h_g, h_cond = _empirical_mi_and_entropies(s, a, g, n_states, n_actions)
        ks.append(k)
        mi_vals.append(mi)
        h_g_vals.append(h_g)
        h_cond_vals.append(h_cond)

    gamma_mean_k = 1.0 / max(1e-6, 1.0 - gamma)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4), dpi=120)

    ax1.plot(ks, mi_vals, marker="o", color="tab:blue", linewidth=1.8)
    ax1.set_xscale("log")
    ax1.set_xlabel("future offset k")
    ax1.set_ylabel("I(s, a; g_k)  [nats]")
    ax1.set_title("Mutual information vs future offset")
    ax1.grid(alpha=0.3)
    ax1.axvline(gamma_mean_k, color="black", linestyle="--", alpha=0.6,
                label=f"γ={gamma:.3f} → mean k={gamma_mean_k:.1f}")
    ax1.legend(loc="best", fontsize=9)

    ax2.plot(ks, h_g_vals, marker="o", color="tab:orange", label="H(g_k)", linewidth=1.8)
    ax2.plot(ks, h_cond_vals, marker="s", color="tab:green", label="H(g_k | s, a)", linewidth=1.8)
    ax2.set_xscale("log")
    ax2.set_xlabel("future offset k")
    ax2.set_ylabel("entropy  [nats]")
    ax2.set_title("Marginal vs conditional goal entropy")
    ax2.axvline(gamma_mean_k, color="black", linestyle="--", alpha=0.6)
    ax2.grid(alpha=0.3)
    ax2.legend(loc="best", fontsize=9)

    fig.suptitle(
        f"MI diagnostics  —  env={binner['name']}, batch={B}×{T}, "
        f"|S|={n_states}, |A|={n_actions}",
        fontsize=10,
    )
    fig.tight_layout()
    return fig
