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
from gymnax.environments import environment
from gymnax.environments.spaces import Discrete, Space

from crl_optimism.config import TrainingConfig
from utils.types import GCPolicy, Observation, PRNGKey, Action, Goal


@struct.dataclass
class TrainingState:
    """Frozen pytree threaded through the crl_optimism training loop.

    Mutate via `state.replace(field=new_value)`; `+=` and attribute assignment
    are not supported on frozen flax structs.
    """

    env_steps: jax.Array
    gradient_steps: jax.Array
    critic_state: TrainState
    actor_state: TrainState
    alpha_state: TrainState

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
    discrete_action_space: bool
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

        lecun_uniform = variance_scaling(1 / 3, "fan_in", "uniform")
        bias_init = nn.initializers.zeros

        logging.info("actor input shape: %s", x.shape)
        for i in range(self.network_depth):
            x = nn.Dense(self.network_width, kernel_init=lecun_uniform, bias_init=bias_init)(x)
            x = normalize(x)
            x = activation(x)

            if self.skip_connections:
                if i == 0:
                    skip = x
                if i > 0 and i % self.skip_connections == 0:
                    x = x + skip
                    skip = x

        if self.discrete_action_space:
            logits = nn.Dense(self.action_size, kernel_init=lecun_uniform, bias_init=bias_init)(x)

            return logits
        else:
            mean = nn.Dense(self.action_size, kernel_init=lecun_uniform, bias_init=bias_init)(x)
            log_std = nn.Dense(self.action_size, kernel_init=lecun_uniform, bias_init=bias_init)(x)

            log_std = nn.tanh(log_std)
            log_std = self.LOG_STD_MIN + 0.5 * (self.LOG_STD_MAX - self.LOG_STD_MIN) * (
                log_std + 1
            )  # From SpinUp / Denis Yarats

            return mean, log_std


class CriticParams(TypedDict):
    """Param tree for the contrastive critic. Keys are required."""
    sa_encoder: Any
    g_encoder: Any

class AlphaParams(TypedDict):
    """Type for alpha parameter. Keys are required"""
    log_alpha: jax.Array

class Networks(TypedDict):
    """Encoder modules for the contrastive critic. Keys are required."""
    sa_encoder: Encoder
    g_encoder: Encoder
    actor: Actor

def initialize_networks(
    key: jax.Array,
    env: environment.Environment,
    env_params: environment.EnvParams,
    cfg: TrainingConfig,
) -> Tuple[TrainingState, Networks]:
    """Build encoders, init their params, and wrap in a TrainState.

    Returns the TrainingState plus a CriticNetworks dict of the encoder
    modules themselves (caller needs them to call `.apply` in update_critic).
    """
    sa_key, g_key, actor_key, alpha_key = jax.random.split(key, 4)

    obs_space = env.observation_space(env_params)
    action_space = env.action_space(env_params)
    obs_dim = int(np.prod(obs_space.shape))
    is_discrete = isinstance(action_space, Discrete)
    if is_discrete:
        # Discrete actions are one-hot encoded before the sa_encoder so that
        # action ids are orthogonal in the encoder's input space.
        action_dim = action_space.n   # actor output size (logits)
        sa_dim = obs_dim + action_space.n
    else:
        action_dim = int(np.prod(action_space.shape))
        sa_dim = obs_dim + action_dim

    actor = Actor(
        action_size=action_dim,
        discrete_action_space=is_discrete,
        network_width=cfg.network_width,
        network_depth=cfg.network_depth,
        skip_connections=cfg.skip_connections,
        use_relu=cfg.use_relu,
        use_ln=cfg.use_ln,
    )

    actor_state = TrainState.create(
        apply_fn=actor.apply,
        params=actor.init(actor_key, jnp.ones((1, obs_dim + obs_dim))),
        tx=optax.adam(learning_rate=cfg.policy_lr),
    )

    sa_encoder = Encoder(
        repr_dim=cfg.repr_dim,
        network_width=cfg.network_width,
        network_depth=cfg.network_depth,
        skip_connections=cfg.skip_connections,
        use_relu=cfg.use_relu,
        use_ln=cfg.use_ln,
    )
    sa_encoder_params = sa_encoder.init(sa_key, jnp.zeros((1, sa_dim)))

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

    alpha_state = TrainState.create(
        apply_fn=None,
        params={"log_alpha": jnp.asarray(0.0, dtype=jnp.float32)},
        tx=optax.adam(learning_rate=cfg.alpha_lr),
    )

    networks: Networks = {"sa_encoder": sa_encoder, "g_encoder": g_encoder, "actor": actor}

    return (
        TrainingState(
            env_steps=jnp.array(0, jnp.int32),
            gradient_steps=jnp.array(0, jnp.int32),
            critic_state=critic_state,
            actor_state=actor_state,
            alpha_state=alpha_state,
        ),
        networks,
    )

def make_policy(networks: Networks, action_space: Space) -> GCPolicy:
    """Build the trained policy fn ONCE at startup. Returned signature is
    (params, obs, goal, key) -> action — params flow at call time so updated
    actor weights don't trigger a recompile."""
    actor = networks["actor"]
    is_discrete = isinstance(action_space, Discrete)

    if is_discrete:
        def policy(params, obs: Observation, goal: Goal, key: PRNGKey) -> Action:
            logits = actor.apply(params, jnp.concatenate((obs, goal), axis=-1))
            return jax.random.categorical(key, logits)
    else:
        def policy(params, obs: Observation, goal: Goal, key: PRNGKey) -> Action:
            mean, log_std = actor.apply(params, jnp.concatenate((obs, goal), axis=-1))
            std = jnp.exp(log_std)
            noise = jax.random.normal(key, shape=mean.shape)
            return jnp.tanh(mean + std * noise)

    return policy
