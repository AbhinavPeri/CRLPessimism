from typing import Tuple

import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax.training.train_state import TrainState
from gymnax.environments.spaces import Discrete, Space

from config import TrainingConfig
from models.networks import Encoder
from utils.types import CriticNetworks, CriticParams, TrainingState


def initialize_networks(
    key: jax.Array,
    obs_space: Space,
    action_space: Space,
    cfg: TrainingConfig,
) -> Tuple[TrainingState, CriticNetworks]:
    """Build encoders, init their params, and wrap in a TrainState.

    Returns the TrainingState plus a CriticNetworks dict of the encoder
    modules themselves (caller needs them to call `.apply` in update_critic).
    """
    sa_key, g_key = jax.random.split(key, 2)

    obs_dim = int(np.prod(obs_space.shape))
    if isinstance(action_space, Discrete):
        # Discrete actions concat as a single int feature; would normally
        # one-hot before feeding to sa_encoder. Left as-is for now.
        action_dim = 1
    else:
        action_dim = int(np.prod(action_space.shape))

    sa_encoder = Encoder(
        repr_dim=cfg.repr_dim,
        network_width=cfg.network_width,
        network_depth=cfg.network_depth,
        skip_connections=cfg.skip_connections,
        use_relu=cfg.use_relu,
        use_ln=cfg.use_ln,
    )
    sa_encoder_params = sa_encoder.init(sa_key, jnp.zeros((1, obs_dim + action_dim)))

    g_encoder = Encoder(
        repr_dim=cfg.repr_dim,
        network_width=cfg.network_width,
        network_depth=cfg.network_depth,
        skip_connections=cfg.skip_connections,
        use_relu=cfg.use_relu,
        use_ln=cfg.use_ln,
    )
    g_encoder_params = g_encoder.init(g_key, jnp.zeros((1, obs_dim)))

    critic_params: CriticParams = {
        "sa_encoder": sa_encoder_params,
        "g_encoder": g_encoder_params,
    }
    critic_state = TrainState.create(
        apply_fn=None,
        params=critic_params,
        tx=optax.adam(learning_rate=cfg.critic_lr),
    )
    networks: CriticNetworks = {"sa_encoder": sa_encoder, "g_encoder": g_encoder}

    return (
        TrainingState(
            env_steps=jnp.array(0, jnp.int32),
            gradient_steps=jnp.array(0, jnp.int32),
            critic_state=critic_state,
        ),
        networks,
    )
