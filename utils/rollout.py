"""Env rollout helpers: chunk collection + jit-able prefill.

Policies are passed at construction time (immutable, captured by closure).
Policy params flow through at call time, so changing params block-to-block
hits the jit cache instead of recompiling.
"""
from typing import Any, Callable, Protocol

import chex
import jax
import jax.numpy as jnp
from flashbax.buffers.trajectory_buffer import BufferState, TrajectoryBuffer
from gymnax.environments.environment import Environment, EnvParams
from gymnax.environments.spaces import Space

from envs.env_factory import get_env_goal
from utils.types import GCPolicy, Transition


class EnvStepCarrier(Protocol):
    """Minimal interface prefill needs from the per-experiment training state:
    an env_steps counter it can read and update via .replace()."""
    env_steps: jax.Array
    def replace(self, **kwargs: Any) -> "EnvStepCarrier": ...


def make_random_policy(action_space: Space) -> GCPolicy:
    """Stateless random policy. params/state/goal args are ignored."""
    def policy(params, state, goal, key):
        del params, state, goal
        return action_space.sample(key)
    return policy


def make_collect_chunk(
    env: Environment, env_params: EnvParams, policy_fn: GCPolicy, *, num_envs: int, traj_length: int,
) -> Callable:
    """Return collect_chunk(key, params) -> ((N, T, ...) trajectories, new_key).

    `policy_fn` is captured by closure (immutable for the life of this object).
    `params` is taken at call time so changing actor weights doesn't recompile.
    """

    goal = get_env_goal(env)

    def single_step(carry, _):
        key, obs, env_state, params = carry
        key, act_key, step_key = jax.random.split(key, 3)
        act_keys = jax.random.split(act_key, num_envs)
        step_keys = jax.random.split(step_key, num_envs)

        # goal and params are fixed across the vmap (no per-env axis).
        actions = jax.vmap(policy_fn, in_axes=(None, 0, None, 0))(
            params, obs, goal, act_keys,
        )
        next_obs, env_state, reward, done, _ = jax.vmap(
            env.step_env, in_axes=(0, 0, 0, None)
        )(step_keys, env_state, actions, env_params)

        transition = Transition(
            observation=obs,
            action=actions,
            reward=reward,
            discount=1.0 - done.astype(jnp.float32),
        )
        return (key, next_obs, env_state, params), transition

    def collect_chunk(key, params):
        key, reset_key = jax.random.split(key)
        env_keys = jax.random.split(reset_key, num_envs)
        obs, env_state = jax.vmap(env.reset_env, in_axes=(0, None))(env_keys, env_params)
        (key, _, _, _), trajs = jax.lax.scan(
            single_step, (key, obs, env_state, params), None, length=traj_length
        )
        # (T, N, ...) -> (N, T, ...) for buffer.add(add_batches=True).
        trajs = jax.tree.map(lambda x: jnp.swapaxes(x, 0, 1), trajs)
        return trajs, key

    return collect_chunk


def make_collect_chunks(
    env: Environment, env_params: EnvParams, policy_fn: GCPolicy, *, num_envs: int, traj_length: int,
) -> Callable:
    """Return collect_chunks(key, n_chunks, params) that scans collect_chunk n_chunks times."""
    collect_chunk = make_collect_chunk(
        env, env_params, policy_fn, num_envs=num_envs, traj_length=traj_length,
    )

    def collect_chunks(key, n_chunks, params):
        def f(carry, _):
            carry_key, params = carry
            chunk, new_key = collect_chunk(carry_key, params)
            return (new_key, params), chunk

        (key, _), chunks = jax.lax.scan(f, (key, params), None, length=n_chunks)
        # (C, N, T, ...) -> (C*N, T, ...)
        chunks = jax.tree.map(
            lambda x: jnp.reshape(x, (num_envs * n_chunks, *x.shape[2:])), chunks
        )
        return chunks, key

    return collect_chunks


def make_prefill(
    env: Environment,
    env_params: EnvParams,
    policy_fn: GCPolicy,
    replay_buffer: TrajectoryBuffer,
    *,
    num_envs: int,
    traj_length: int,
    n_prefill_chunks: int,
) -> Callable:
    """Return a jitted prefill(key, buffer_state, training_state, params) that
    collects `n_prefill_chunks` chunks and adds them to the buffer, bumping
    env_steps. `params` flows through to the policy at call time (so swapping
    actor weights doesn't trigger a recompile).
    """
    collect_chunks = make_collect_chunks(
        env, env_params, policy_fn, num_envs=num_envs, traj_length=traj_length,
    )

    @jax.jit
    @chex.assert_max_traces(n=1)
    def prefill(key, buffer_state: BufferState, training_state: EnvStepCarrier, params):
        chunks, key = collect_chunks(key, n_prefill_chunks, params)
        buffer_state = replay_buffer.add(buffer_state, chunks)
        training_state = training_state.replace(
            env_steps=training_state.env_steps
            + n_prefill_chunks * num_envs * traj_length
        )
        return key, buffer_state, training_state

    return prefill
