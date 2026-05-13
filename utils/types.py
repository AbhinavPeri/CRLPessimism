"""Pytree types shared across all experiments."""
from typing import Any, Mapping, NamedTuple, Protocol

import jax

State = jax.Array
Goal = jax.Array
Observation = jax.Array
Action = jax.Array
PRNGKey = jax.Array
Extra = Mapping[str, Any]


class Transition(NamedTuple):
    """Container for a transition.

    `discount` is 0 iff this step ended the episode — used as both the
    bootstrap multiplier (no future value past terminal) and the episode-end
    signal that downstream code reads to detect trajectory boundaries.
    """

    observation: Observation
    action: Action
    reward: jax.Array
    discount: jax.Array
    extras: jax.Array = ()


class GCPolicy(Protocol):
    """Goal-conditioned policy: (params, state, goal, key) -> action.

    `params` is a pytree (or None for stateless policies like random). Taking
    params at call time — rather than capturing them in a closure — keeps the
    function identity stable across calls so JAX's jit cache can reuse the
    compiled XLA program when params change.
    """

    def __call__(
            self,
            params: Any,
            state: State,
            goal: Goal,
            key: PRNGKey,
    ) -> Action:
        pass
