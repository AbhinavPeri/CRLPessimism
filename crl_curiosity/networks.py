"""CRL critic architecture: sa+g encoder primitives, init factory, param/module types."""
import logging
from typing import Any, Tuple, TypedDict

import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax import struct
from flax.linen.initializers import variance_scaling
from flax.training.train_state import TrainState
from gymnax.environments.spaces import Discrete, Space

from crl_curiosity.config import TrainingConfig


@struct.dataclass
class TrainingState:
    """Frozen pytree threaded through the crl_curiosity training loop.

    Mutate via `state.replace(field=new_value)`; `+=` and attribute assignment
    are not supported on frozen flax structs.
    """

    env_steps: jax.Array
    gradient_steps: jax.Array
    critic_state: TrainState


class Encoder(nn.Module):
    repr_dim: int = 64
    network_width: int = 256
    network_depth: int = 4
    skip_connections: int = (
        0  # 0 for no skip connections, >= 0 means the frequency of skip connections (every X layers)
    )
    use_relu: bool = False
    use_ln: bool = False

    @nn.compact
    def __call__(self, data: jax.Array):
        logging.info("encoder input shape: %s", data.shape)
        lecun_unfirom = variance_scaling(1 / 3, "fan_in", "uniform")
        bias_init = nn.initializers.zeros

        if self.use_ln:
            normalize = lambda x: nn.LayerNorm()(x)
        else:
            normalize = lambda x: x

        if self.use_relu:
            activation = nn.relu
        else:
            activation = nn.swish

        x = data
        for i in range(self.network_depth):
            x = nn.Dense(self.network_width, kernel_init=lecun_unfirom, bias_init=bias_init)(x)
            x = normalize(x)
            x = activation(x)

            if self.skip_connections:
                if i == 0:
                    skip = x
                if i > 0 and i % self.skip_connections == 0:
                    x = x + skip
                    skip = x

        x = nn.Dense(self.repr_dim, kernel_init=lecun_unfirom, bias_init=bias_init)(x)
        return x


class Actor(nn.Module):
    action_size: int
    network_width: int = 256
    network_depth: int = 4
    skip_connections: int = (
        0  # 0 for no skip connections, >= 0 means the frequency of skip connections (every X layers)
    )
    use_relu: bool = False
    use_ln: bool = False
    LOG_STD_MAX = 2
    LOG_STD_MIN = -5

    @nn.compact
    def __call__(self, x):
        if self.use_ln:
            normalize = lambda x: nn.LayerNorm()(x)
        else:
            normalize = lambda x: x

        if self.use_relu:
            activation = nn.relu
        else:
            activation = nn.swish

        lecun_unfirom = variance_scaling(1 / 3, "fan_in", "uniform")
        bias_init = nn.initializers.zeros

        logging.info("actor input shape: %s", x.shape)
        for i in range(self.network_depth):
            x = nn.Dense(self.network_width, kernel_init=lecun_unfirom, bias_init=bias_init)(x)
            x = normalize(x)
            x = activation(x)

            if self.skip_connections:
                if i == 0:
                    skip = x
                if i > 0 and i % self.skip_connections == 0:
                    x = x + skip
                    skip = x

        mean = nn.Dense(self.action_size, kernel_init=lecun_unfirom, bias_init=bias_init)(x)
        log_std = nn.Dense(self.action_size, kernel_init=lecun_unfirom, bias_init=bias_init)(x)

        log_std = nn.tanh(log_std)
        log_std = self.LOG_STD_MIN + 0.5 * (self.LOG_STD_MAX - self.LOG_STD_MIN) * (
            log_std + 1
        )  # From SpinUp / Denis Yarats

        return mean, log_std


class CriticParams(TypedDict):
    """Param tree for the contrastive critic. Keys are required."""
    sa_encoder: Any
    g_encoder: Any


class CriticNetworks(TypedDict):
    """Encoder modules for the contrastive critic. Keys are required."""
    sa_encoder: Encoder
    g_encoder: Encoder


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
