"""Discrete chain env: 1D corridor, two actions (left/right), reach the end.

Classic exploration testbed — optimal policy is "always right" but a naive
random policy takes O(length²) steps in expectation to reach the end. Used as
a sanity-check env for goal-conditioned RL: if your algorithm can't solve a
100-step chain it can't solve a 2D maze.
"""
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from flax import struct
from gymnax.environments import environment, spaces


@struct.dataclass
class EnvState(environment.EnvState):
    pos: jax.Array     # int32 in [0, length-1]
    goal: jax.Array    # int32 in [0, length-1]
    time: int


@struct.dataclass
class EnvParams(environment.EnvParams):
    length: int = 100
    fixed_start: int = 0
    fixed_goal: int = 99
    fail_prob: float = 0.0           # probability of taking a random action
    resample_start: bool = False
    resample_goal: bool = False
    max_steps_in_episode: int = 200


class ChainEnv(environment.Environment[EnvState, EnvParams]):
    """Discrete 1D chain. Actions: 0=left, 1=right. Reward 1 when pos==goal."""

    def __init__(self, length: int = 100):
        super().__init__()
        self.length = length
        self.env_map = jnp.zeros((length,), dtype=jnp.int32)  # all-open chain
        # Mirror gridworld's interface so consumers (heatmap renderer, optimal
        # policy) can read .pos_fixed / .goal_fixed without env-spec branching.
        self.pos_fixed = jnp.asarray(0, jnp.int32)
        self.goal_fixed = jnp.asarray(length - 1, jnp.int32)

    @property
    def default_params(self) -> EnvParams:
        return EnvParams(
            length=self.length,
            fixed_start=0,
            fixed_goal=self.length - 1,
        )

    def step_env(self, key, state, action, params):
        # Optional stochastic action flip (mirrors gridworld.fail_prob).
        key_random, key_action = jax.random.split(key)
        choose_random = jax.random.uniform(key_random, ()) < params.fail_prob
        sampled = self.action_space(params).sample(key_action)
        action = jax.lax.select(choose_random, sampled, action)

        delta = jnp.where(action == 1, 1, -1)  # 0=left, 1=right
        new_pos = jnp.clip(state.pos + delta, 0, params.length - 1)
        new_state = state.replace(pos=new_pos, time=state.time + 1)
        reward = (new_pos == state.goal).astype(jnp.float32)
        done = self.is_terminal(new_state, params)
        return (
            jax.lax.stop_gradient(self.get_obs(new_state)),
            jax.lax.stop_gradient(new_state),
            reward,
            done,
            {"discount": self.discount(new_state, params)},
        )

    def reset_env(self, key, params):
        ks, kg = jax.random.split(key)
        rand_s = jax.random.randint(ks, (), 0, params.length)
        rand_g = jax.random.randint(kg, (), 0, params.length)
        pos = jax.lax.select(params.resample_start, rand_s, jnp.asarray(params.fixed_start, jnp.int32))
        goal = jax.lax.select(params.resample_goal, rand_g, jnp.asarray(params.fixed_goal, jnp.int32))
        state = EnvState(pos=pos, goal=goal, time=0)
        return self.get_obs(state), state

    def get_obs(self, state, params=None, key=None):
        # 1D float obs: just the (continuous-valued) position. Matches the
        # rest of this codebase's convention of obs being a 1D float array.
        return jnp.asarray([state.pos], dtype=jnp.float32)

    def is_terminal(self, state, params):
        return state.time >= params.max_steps_in_episode

    @property
    def name(self) -> str:
        return f"Chain-{self.length}"

    @property
    def num_actions(self) -> int:
        return 2

    def action_space(self, params=None) -> spaces.Discrete:
        return spaces.Discrete(2)

    def observation_space(self, params) -> spaces.Box:
        return spaces.Box(
            low=jnp.array([0.0], jnp.float32),
            high=jnp.array([float(self.length)], jnp.float32),
            shape=(1,),
            dtype=jnp.float32,
        )

    def state_space(self, params) -> spaces.Dict:
        return spaces.Dict({
            "pos": spaces.Discrete(params.length),
            "goal": spaces.Discrete(params.length),
            "time": spaces.Discrete(params.max_steps_in_episode),
        })
