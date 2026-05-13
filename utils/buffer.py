from typing import Protocol, Tuple

import flashbax as fbx
import jax
import jax.numpy as jnp
from flashbax.buffers.trajectory_buffer import BufferState, TrajectoryBuffer
from gymnax.environments.spaces import Space

from utils.types import Transition


class BufferConfig(Protocol):
    traj_length: int
    replay_capacity: int
    replay_min_size: int
    replay_batch_size: int


def initialize_replay_buffer(
    obs_space: Space,
    action_space: Space,
    cfg: BufferConfig,
) -> Tuple[TrajectoryBuffer, BufferState]:
    """Build a flashbax item-buffer where each item is a length-K trajectory.

    Add chunks shaped (num_envs, traj_length, ...) — each row is treated as
    one trajectory item. Sampling yields `replay_batch_size` full trajectories
    shaped (B, traj_length, ...) with no overlap between sample windows.
    """
    probe_key = jax.random.PRNGKey(0)
    obs_sample = obs_space.sample(probe_key)
    act_sample = action_space.sample(probe_key)

    dummy_traj = Transition(
        observation=jnp.zeros((cfg.traj_length, *obs_sample.shape), dtype=obs_sample.dtype),
        action=jnp.zeros((cfg.traj_length, *act_sample.shape), dtype=act_sample.dtype),
        reward=jnp.zeros((cfg.traj_length,), dtype=jnp.float32),
        discount=jnp.zeros((cfg.traj_length,), dtype=jnp.float32),
    )
    buffer = fbx.make_item_buffer(
        max_length=cfg.replay_capacity,
        min_length=cfg.replay_min_size,
        sample_batch_size=cfg.replay_batch_size,
        add_batches=True,
    )
    return buffer, buffer.init(dummy_traj)
