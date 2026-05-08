"""Env rollout helpers: chunk collection + jit-able prefill."""
from math import ceil
from typing import Callable

import jax
import jax.numpy as jnp
from flashbax.buffers.trajectory_buffer import BufferState, TrajectoryBuffer
from gymnax.environments import environment
from gymnax.environments.spaces import Space

from config import TrainingConfig
from utils.types import TrainingState, Transition


def make_collect_chunk(cfg: TrainingConfig, env, env_params, action_space: Space) -> Callable:
    """Return collect_chunk(key) -> ((N, T, ...) trajectories, new_key)."""

    def single_step(carry, _):
        key, obs, env_state = carry
        key, act_key, step_key = jax.random.split(key, 3)
        act_keys = jax.random.split(act_key, cfg.num_envs)
        step_keys = jax.random.split(step_key, cfg.num_envs)

        with jax.named_scope("policy_sample"):
            actions = jax.vmap(action_space.sample)(act_keys)
        with jax.named_scope("env_step"):
            next_obs, env_state, reward, done, _ = jax.vmap(
                env.step_env, in_axes=(0, 0, 0, None)
            )(step_keys, env_state, actions, env_params)

        transition = Transition(
            observation=obs,
            action=actions,
            reward=reward,
            discount=1.0 - done.astype(jnp.float32),
        )
        return (key, next_obs, env_state), transition

    def collect_chunk(key):
        key, reset_key = jax.random.split(key)
        env_keys = jax.random.split(reset_key, cfg.num_envs)
        obs, env_state = jax.vmap(env.reset_env, in_axes=(0, None))(env_keys, env_params)
        (key, _, _), trajs = jax.lax.scan(
            single_step, (key, obs, env_state), None, length=cfg.traj_length
        )
        # (T, N, ...) -> (N, T, ...) for buffer.add(add_batches=True).
        trajs = jax.tree.map(lambda x: jnp.swapaxes(x, 0, 1), trajs)
        return trajs, key

    return collect_chunk


def make_collect_chunks(cfg: TrainingConfig, env, env_params, action_space: Space) -> Callable:
    """Return collect_chunks(key, n_chunks) that scans collect_chunk n_chunks times."""
    collect_chunk = make_collect_chunk(cfg, env, env_params, action_space)

    def collect_chunks(key, n_chunks):
        def f(carry_key, _):
            chunk, new_key = collect_chunk(carry_key)
            return new_key, chunk

        key, chunks = jax.lax.scan(f, key, None, length=n_chunks)
        # (C, N, T, ...) -> (C*N, T, ...)
        chunks = jax.tree.map(
            lambda x: jnp.reshape(x, (cfg.num_envs * n_chunks, *x.shape[2:])), chunks
        )
        return chunks, key

    return collect_chunks


def make_prefill(
    cfg: TrainingConfig,
    env: environment.Environment,
    env_params,
    action_space: Space,
    replay_buffer: TrajectoryBuffer,
) -> Callable:
    """Return a jitted prefill(key, buffer_state, training_state) that collects
    enough chunks to fill the buffer and bumps env_steps accordingly.
    """
    n_prefill_chunks = ceil(cfg.replay_capacity / cfg.num_envs)
    collect_chunks = make_collect_chunks(cfg, env, env_params, action_space)

    @jax.jit
    def prefill(key, buffer_state: BufferState, training_state: TrainingState):
        chunks, key = collect_chunks(key, n_prefill_chunks)
        buffer_state = replay_buffer.add(buffer_state, chunks)
        training_state = training_state.replace(
            env_steps=training_state.env_steps
            + n_prefill_chunks * cfg.num_envs * cfg.traj_length
        )
        return key, buffer_state, training_state

    return prefill
