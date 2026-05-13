"""Contrastive critic loss + update step.

Two flavors of update are exposed:
  - `make_update_critic` — combined value-and-grad + optimizer step. Used by
    the production loop in runner.py inside the lax.scan.
  - `make_critic_value_and_grad` + `critic_apply_gradients` — split into two
    pieces so profile.py can put nvtx bands around each independently.
"""
from typing import Any, Callable

import jax
import jax.numpy as jnp

from crl_curiosity.config import TrainingConfig
from crl_curiosity.networks import CriticNetworks, CriticParams, TrainingState
from utils.types import Transition


def energy_fn(name, x, y):
    if name == "norm":
        return -jnp.sqrt(jnp.sum((x - y) ** 2, axis=-1) + 1e-6)
    elif name == "dot":
        return jnp.sum(x * y, axis=-1)
    elif name == "cosine":
        return jnp.sum(x * y, axis=-1) / (
            jnp.linalg.norm(x, axis=-1) * jnp.linalg.norm(y, axis=-1) + 1e-6
        )
    elif name == "l2":
        return -jnp.sum((x - y) ** 2, axis=-1)
    else:
        raise ValueError(f"Unknown energy function: {name}")


def contrastive_loss_fn(name, logits):
    if name == "fwd_infonce":
        return -jnp.mean(jnp.diag(logits) - jax.nn.logsumexp(logits, axis=1))
    elif name == "bwd_infonce":
        return -jnp.mean(jnp.diag(logits) - jax.nn.logsumexp(logits, axis=0))
    elif name == "sym_infonce":
        return -jnp.mean(
            2 * jnp.diag(logits)
            - jax.nn.logsumexp(logits, axis=1)
            - jax.nn.logsumexp(logits, axis=0)
        )
    elif name == "binary_nce":
        return -jnp.mean(jax.nn.sigmoid(logits))
    else:
        raise ValueError(f"Unknown contrastive loss function: {name}")


def make_critic_loss(cfg: TrainingConfig, networks: CriticNetworks) -> Callable:
    """Closes over cfg and networks so the returned callable matches the
    (params, transitions, key) signature that jax.value_and_grad expects.
    """
    def critic_loss(
        critic_params: CriticParams,
        transitions: Transition,
        sample_key: jax.Array,
    ):
        sa_encoder_params = critic_params["sa_encoder"]
        g_encoder_params = critic_params["g_encoder"]

        sa_key, g_key = jax.random.split(sample_key)
        sa_idx = jax.random.randint(
            sa_key,
            shape=(cfg.replay_batch_size,),
            minval=0,
            maxval=cfg.traj_length,
            dtype=jnp.int32,
        )
        offsets = jax.random.geometric(
            g_key, p=(1 - cfg.gamma), shape=sa_idx.shape, dtype=jnp.int32
        )
        g_idx = jnp.minimum(sa_idx + offsets, cfg.traj_length - 1)

        idx = jnp.arange(cfg.replay_batch_size)
        state = transitions.observation[idx, sa_idx]
        action = transitions.action[idx, sa_idx]
        goals = transitions.observation[idx, g_idx]

        # Discrete actions arrive as scalar ints (B,); promote to (B, 1) float
        # so they concatenate with state along the feature axis.
        if action.ndim == state.ndim - 1:
            action = action[..., None].astype(state.dtype)

        with jax.named_scope("encoders_forward"):
            sa_repr = networks["sa_encoder"].apply(
                sa_encoder_params, jnp.concatenate([state, action], axis=-1)
            )
            g_repr = networks["g_encoder"].apply(g_encoder_params, goals)

        with jax.named_scope("critic_logits"):
            logits = energy_fn(cfg.energy_fn, sa_repr[:, None, :], g_repr[None, :, :])
            loss = contrastive_loss_fn(cfg.contrastive_loss_fn, logits)

        logsumexp = jax.nn.logsumexp(logits + 1e-6, axis=1)
        loss += cfg.logsumexp_penalty_coeff * jnp.mean(logsumexp**2)

        I = jnp.eye(logits.shape[0])
        correct = jnp.argmax(logits, axis=1) == jnp.argmax(I, axis=1)
        logits_pos = jnp.sum(logits * I) / jnp.sum(I)
        logits_neg = jnp.sum(logits * (1 - I)) / jnp.sum(1 - I)

        return loss, (logsumexp, correct, logits_pos, logits_neg)

    return critic_loss


def _build_metrics(loss, aux):
    logsumexp, correct, logits_pos, logits_neg = aux
    return {
        "categorical_accuracy": jnp.mean(correct),
        "logits_pos": logits_pos,
        "logits_neg": logits_neg,
        "logsumexp": logsumexp.mean(),
        "critic_loss": loss,
    }


def make_update_critic(cfg: TrainingConfig, networks: CriticNetworks) -> Callable:
    """Combined value-and-grad + optimizer step. Used inside the production scan."""
    critic_loss = make_critic_loss(cfg, networks)

    def update_critic(transitions: Transition, training_state: TrainingState, key: jax.Array):
        key, sample_key = jax.random.split(key)
        with jax.named_scope("critic_value_and_grad"):
            (loss, aux), grad = jax.value_and_grad(critic_loss, has_aux=True)(
                training_state.critic_state.params, transitions, sample_key
            )
        with jax.named_scope("optimizer_step"):
            new_critic_state = training_state.critic_state.apply_gradients(grads=grad)
        training_state = training_state.replace(
            critic_state=new_critic_state,
            gradient_steps=training_state.gradient_steps + 1,
        )
        return training_state, _build_metrics(loss, aux), key

    return update_critic


def make_critic_value_and_grad(cfg: TrainingConfig, networks: CriticNetworks) -> Callable:
    """Just value-and-grad, no optimizer step. Returns (grad, metrics, key).

    Pair with `critic_apply_gradients` so profile.py can wrap each in its own
    nvtx band — splitting these is the only way to attribute time between the
    backward pass and the Adam update separately.
    """
    critic_loss = make_critic_loss(cfg, networks)

    def fn(transitions: Transition, training_state: TrainingState, key: jax.Array):
        key, sample_key = jax.random.split(key)
        (loss, aux), grad = jax.value_and_grad(critic_loss, has_aux=True)(
            training_state.critic_state.params, transitions, sample_key
        )
        return grad, _build_metrics(loss, aux), key

    return fn


def critic_apply_gradients(training_state: TrainingState, grad: Any) -> TrainingState:
    """Just the optimizer step. Companion to make_critic_value_and_grad."""
    new_critic_state = training_state.critic_state.apply_gradients(grads=grad)
    return training_state.replace(
        critic_state=new_critic_state,
        gradient_steps=training_state.gradient_steps + 1,
    )
