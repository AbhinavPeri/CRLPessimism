"""Pytree types that flow through the training loop."""
from typing import Any, NamedTuple, TypedDict

import jax.numpy as jnp
from flax import struct
from flax.training.train_state import TrainState

from models.networks import Encoder


@struct.dataclass
class TrainingState:
    """Frozen pytree — threads cleanly through jax.lax.scan / jit / vmap.

    Mutate via `state.replace(field=new_value)`; `+=` and attribute assignment
    are not supported on frozen flax structs.
    """

    env_steps: jnp.ndarray
    gradient_steps: jnp.ndarray
    critic_state: TrainState


class CriticParams(TypedDict):
    """Param tree for the contrastive critic. Keys are required."""
    sa_encoder: Any
    g_encoder: Any


class CriticNetworks(TypedDict):
    """Encoder modules for the contrastive critic. Keys are required."""
    sa_encoder: Encoder
    g_encoder: Encoder


class Transition(NamedTuple):
    """Container for a transition."""

    observation: jnp.ndarray
    action: jnp.ndarray
    reward: jnp.ndarray
    discount: jnp.ndarray
    extras: jnp.ndarray = ()
