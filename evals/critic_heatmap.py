"""Render the contrastive critic's energy as a heatmap over candidate goals.

Fix the start observation and action (the (s, a) input to the sa-encoder).
Sweep the goal observation g over the spatial grid of the environment, run
both encoders, color each grid cell by `energy_fn(sa_repr, g_repr)`. The
encoder forward is jitted so static layout (grid, wall mask, start state) is
built once and only the per-call params change.
"""
from typing import Callable

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
import pointax
from gymnax.environments import environment
from matplotlib.figure import Figure

from config import TrainingConfig
from envs.gridworld import GridWorld
from training.critic_losses import energy_fn
from utils.types import CriticNetworks, CriticParams

PointmassBins: int = 64

HeatmapRenderer = Callable[[CriticParams], Figure]


def make_critic_heatmap_renderer(
    cfg: TrainingConfig,
    env: environment.Environment,
    env_params: environment.EnvParams,
    networks: CriticNetworks,
) -> HeatmapRenderer:
    """Dispatch to the env-specific renderer for `cfg.env_spec`.

    Prefix-matched on `gridworld` / `pointmass` so any layout (open, maze, ...)
    routes to the right renderer.
    """
    if cfg.env_spec.startswith("gridworld"):
        return _gridworld_renderer(cfg, env, networks)
    if cfg.env_spec.startswith("pointmass"):
        return _pointmass_renderer(cfg, env, env_params, networks)
    raise ValueError(f"No heatmap renderer for env_spec={cfg.env_spec!r}")


def _gridworld_renderer(
    cfg: TrainingConfig,
    env: GridWorld,
    networks: CriticNetworks,
) -> HeatmapRenderer:
    env_map = np.asarray(env.env_map)
    H, W = env_map.shape

    yy, xx = np.meshgrid(np.arange(H), np.arange(W), indexing="ij")
    goal_obs = jnp.asarray(np.stack([yy, xx], axis=-1).reshape(-1, 2), jnp.float32)

    start_yx = np.asarray(env.pos_fixed)
    goal_yx = np.asarray(env.goal_fixed)
    start_obs = jnp.asarray(start_yx, jnp.float32)
    # Discrete action 0 (up); training-side concat treats actions as a single
    # scalar feature (see network_factory + critic_losses).
    start_action = jnp.zeros((1,), jnp.float32)
    sa_input = jnp.concatenate([start_obs, start_action])[None]

    @jax.jit
    def compute_energy(critic_params: CriticParams) -> jax.Array:
        sa_repr = networks["sa_encoder"].apply(critic_params["sa_encoder"], sa_input)
        g_repr = networks["g_encoder"].apply(critic_params["g_encoder"], goal_obs)
        e = energy_fn(cfg.energy_fn, sa_repr[:, None, :], g_repr[None, :, :])
        return e[0].reshape(H, W)

    def render(critic_params: CriticParams) -> Figure:
        energy = np.asarray(compute_energy(critic_params))
        masked = np.where(env_map, energy, np.nan)

        fig, ax = plt.subplots(figsize=(max(W * 0.4, 4), max(H * 0.4, 3)))
        ax.imshow(1 - env_map, cmap="Greys", vmin=0, vmax=1)
        im = ax.imshow(masked, cmap="viridis")
        ax.scatter(start_yx[1], start_yx[0], c="red", s=140, marker="o",
                   edgecolors="white", linewidths=1.5, label="start", zorder=3)
        ax.scatter(goal_yx[1], goal_yx[0], c="lime", s=180, marker="*",
                   edgecolors="black", linewidths=1.0, label="goal", zorder=3)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(f"critic energy — start=({start_yx[0]},{start_yx[1]}), action=0")
        ax.legend(loc="upper right", fontsize=8)
        fig.tight_layout()
        return fig

    return render


def _pointmass_renderer(
    cfg: TrainingConfig,
    env: pointax.PointMazeEnv,
    env_params: pointax.EnvParams,
    networks: CriticNetworks,
) -> HeatmapRenderer:
    maze_map = np.asarray(env_params.maze_map)
    map_h, map_w = maze_map.shape
    scale = float(env_params.maze_size_scaling)
    x_c = float(env_params.x_map_center)
    y_c = float(env_params.y_map_center)
    x_min, x_max = -x_c, x_c
    y_min, y_max = -y_c, y_c

    # row 0 is at y_max so the (BINS, BINS) array aligns with imshow's default
    # origin="upper" — top row drawn at the top of the data extent.
    xs = jnp.linspace(x_min, x_max, PointmassBins)
    ys = jnp.linspace(y_max, y_min, PointmassBins)
    xx, yy = jnp.meshgrid(xs, ys, indexing="xy")
    grid_pos = jnp.stack([xx, yy], axis=-1)

    # Deterministic reset (factory sets position_noise_range=0.0).
    start_obs, start_state = env.reset_env(jax.random.PRNGKey(0), env_params)
    fixed_goal = jnp.asarray(start_state.desired_goal)
    start_pos = np.asarray(start_obs[:2])
    goal_pos = np.asarray(fixed_goal)

    # goal_obs = [grid_x, grid_y, 0, 0, fixed_env_goal_x, fixed_env_goal_y].
    # The trailing two dims mirror what the buffer holds for trained obs.
    zeros_vel = jnp.zeros((PointmassBins, PointmassBins, 2))
    goal_field = jnp.broadcast_to(fixed_goal, (PointmassBins, PointmassBins, 2))
    grid_obs = jnp.concatenate([grid_pos, zeros_vel, goal_field], axis=-1).reshape(-1, 6)

    start_action = jnp.zeros((2,), jnp.float32)
    sa_input = jnp.concatenate([start_obs, start_action])[None]

    # Wall mask in bin coords — mirrors PointMazeEnv._world_to_cell.
    cell_i = jnp.floor((y_c - yy) / scale).astype(jnp.int32)
    cell_j = jnp.floor((xx + x_c) / scale).astype(jnp.int32)
    cell_i = jnp.clip(cell_i, 0, map_h - 1)
    cell_j = jnp.clip(cell_j, 0, map_w - 1)
    open_mask = np.asarray(env_params.maze_map[cell_i, cell_j] != 1)

    @jax.jit
    def compute_energy(critic_params: CriticParams) -> jax.Array:
        sa_repr = networks["sa_encoder"].apply(critic_params["sa_encoder"], sa_input)
        g_repr = networks["g_encoder"].apply(critic_params["g_encoder"], grid_obs)
        e = energy_fn(cfg.energy_fn, sa_repr[:, None, :], g_repr[None, :, :])
        return e[0].reshape(PointmassBins, PointmassBins)

    extent = (x_min, x_max, y_min, y_max)

    def render(critic_params: CriticParams) -> Figure:
        energy = np.asarray(compute_energy(critic_params))
        masked = np.where(open_mask, energy, np.nan)

        fig, ax = plt.subplots(figsize=(map_w * 0.4, map_h * 0.4))
        ax.imshow(maze_map, cmap="Greys", vmin=0, vmax=1, extent=extent, alpha=0.5)
        im = ax.imshow(masked, cmap="viridis", extent=extent)
        ax.scatter(*start_pos, c="red", s=140, marker="o", edgecolors="white",
                   linewidths=1.5, label="start", zorder=3)
        ax.scatter(*goal_pos, c="lime", s=180, marker="*", edgecolors="black",
                   linewidths=1.0, label="goal", zorder=3)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(
            f"critic energy — start=({start_pos[0]:.1f},{start_pos[1]:.1f}), action=[0,0]"
        )
        ax.legend(loc="upper right", fontsize=8)
        fig.tight_layout()
        return fig

    return render
