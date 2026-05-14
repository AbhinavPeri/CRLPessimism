"""Contrastive critic loss + update step.

Two flavors of update are exposed:
  - `make_update_critic` — combined value-and-grad + optimizer step. Used by
    the production loop in runner.py inside the lax.scan.
  - `make_critic_value_and_grad` + `critic_apply_gradients` — split into two
    pieces so profile.py can put nvtx bands around each independently.
"""
from typing import Any, Callable

import chex
import distrax
import jax
import jax.numpy as jnp
import numpy as np
from gymnax.environments import environment
from gymnax.environments.spaces import Discrete

from crl_optimism.config import TrainingConfig
from crl_optimism.networks import AlphaParams, CriticParams, Networks, TrainingState
from envs.env_factory import get_env_goal
from utils.types import PRNGKey, Transition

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
        # Sigmoid BCE with identity labels: positives on the diagonal
        # (matched (s,a)/future-g pairs) get pushed up, off-diagonal negatives
        # get pushed down. Mirrors JaxGCRL's implementation; equivalent to
        # optax.sigmoid_binary_cross_entropy(logits, jnp.eye(B)).
        # The previous form `-mean(sigmoid(logits))` was broken — it has no
        # positive/negative distinction and just pushes ALL logits to +∞.
        labels = jnp.eye(logits.shape[0])
        return jnp.mean(
            -labels * jax.nn.log_sigmoid(logits)
            - (1 - labels) * jax.nn.log_sigmoid(-logits)
        )
    else:
        raise ValueError(f"Unknown contrastive loss function: {name}")

def get_sa_g_idxs(cfg: TrainingConfig, sample_key: PRNGKey):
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

    return sa_idx, g_idx

def make_critic_loss(
    cfg: TrainingConfig, networks: Networks, env: environment.Environment,
) -> Callable:
    """Closes over cfg, networks, env so the returned callable matches the
    (params, transitions, key) signature that jax.value_and_grad expects.
    `env` is needed to know the action space for discrete one-hot encoding.
    """
    action_space = env.action_space(env.default_params)
    is_discrete = isinstance(action_space, Discrete)
    n_actions = int(action_space.n) if is_discrete else None

    def critic_loss(
        critic_params: CriticParams,
        transitions: Transition,
        sample_key: PRNGKey,
    ):
        sa_encoder_params = critic_params["sa_encoder"]
        g_encoder_params = critic_params["g_encoder"]

        sa_idx, g_idx = get_sa_g_idxs(cfg, sample_key)

        idx = jnp.arange(cfg.replay_batch_size)
        state = transitions.observation[idx, sa_idx]
        action = transitions.action[idx, sa_idx]
        goals = transitions.observation[idx, g_idx]

        # Discrete actions arrive as scalar ints (B,) — one-hot encode them
        # so action ids are orthogonal in the sa_encoder's input space.
        if is_discrete:
            action = jax.nn.one_hot(action, n_actions, dtype=state.dtype)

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


def _build_critic_metrics(loss, aux):
    logsumexp, correct, logits_pos, logits_neg = aux
    return {
        "categorical_accuracy": jnp.mean(correct),
        "logits_pos": logits_pos,
        "logits_neg": logits_neg,
        "logsumexp": logsumexp.mean(),
        "critic_loss": loss,
    }


def make_update_critic(
    cfg: TrainingConfig, networks: Networks, env: environment.Environment,
) -> Callable:
    """Combined value-and-grad + optimizer step. Used inside the production scan."""
    critic_loss = make_critic_loss(cfg, networks, env)

    def update_critic(transitions: Transition, training_state: TrainingState, key: PRNGKey):
        key, sample_key = jax.random.split(key)
        with jax.named_scope("critic_value_and_grad"):
            (loss, aux), grad = jax.value_and_grad(critic_loss, has_aux=True)(
                training_state.critic_state.params, transitions, sample_key
            )
        with jax.named_scope("optimizer_step"):
            new_critic_state = training_state.critic_state.apply_gradients(grads=grad)
        training_state = training_state.replace(
            critic_state=new_critic_state,
        )
        return training_state, _build_critic_metrics(loss, aux), key

    return update_critic


def make_actor_and_alpha_losses(
    cfg: TrainingConfig,
    networks: Networks,
    env: environment.Environment,
):
    """Closes over (cfg, networks, env). Returns (actor_loss, alpha_loss).

    State is sampled at random timesteps from each trajectory (mirrors
    critic_loss); goal is the fixed env goal broadcast across the batch;
    action is sampled fresh from the current policy via distrax.
    """
    actor = networks["actor"]
    action_space = env.action_space(env.default_params)
    is_discrete = isinstance(action_space, Discrete)
    n_actions = int(action_space.n) if is_discrete else None
    action_dim = 1 if is_discrete else int(np.prod(action_space.shape))
    target_entropy = 0.5 * (jnp.log(action_space.n) if is_discrete else action_dim)

    # goal = get_env_goal(env).astype(jnp.float32)  # (goal_dim,)

    def actor_loss(
        actor_params: Any,
        critic_params: CriticParams,
        log_alpha: jax.Array,
        transitions: Transition,
        key: PRNGKey,
    ):
        sample_key, action_key = jax.random.split(key)

        sa_idx, g_idx = get_sa_g_idxs(cfg, sample_key)

        idx = jnp.arange(cfg.replay_batch_size)
        state = transitions.observation[idx, sa_idx]
        goals = transitions.observation[idx, g_idx]

        state = jnp.concatenate([state, state], axis=0)
        goals = jnp.concatenate([goals, jnp.roll(goals, 1, axis=0)], axis=0)

        actor_input = jnp.concatenate([state, goals], axis=-1)

        actor_output = actor.apply(actor_params, actor_input)
        if is_discrete:
            # Gumbel-softmax reparameterization (Jang et al. 2016 / Maddison
            # et al. 2016). A plain Categorical sample is non-differentiable —
            # one_hot(argmax(logits + gumbel)) kills the gradient to
            # actor_params, so the actor never learns. Gumbel-softmax produces
            # a SOFT one-hot whose gradient flows through softmax. As τ → 0
            # the output approaches a hard Categorical sample.
            logits = actor_output                                 # (B, |A|)
            u = jax.random.uniform(
                action_key, logits.shape,
                minval=jnp.finfo(logits.dtype).tiny, maxval=1.0,
            )
            gumbel = -jnp.log(-jnp.log(u))
            action_for_critic = jax.nn.softmax(
                (logits + gumbel) / cfg.gumbel_temperature, axis=-1
            )                                                     # (B, |A|) soft one-hot

            # Exact Categorical entropy for the alpha update + entropy metric.
            # log_prob convention (matches continuous branch): log_prob = -H(π).
            #   H(π) = -Σ_a π_a log π_a
            #   log_prob = Σ_a π_a log π_a
            # We regularize the underlying Categorical's entropy toward
            # target_entropy, not the Concrete relaxation's entropy.
            probs = jax.nn.softmax(logits, axis=-1)
            log_probs = jax.nn.log_softmax(logits, axis=-1)
            log_prob = jnp.sum(probs * log_probs, axis=-1)        # (B,)
        else:
            means, log_stds = actor_output
            base = distrax.Normal(loc=means, scale=jnp.exp(log_stds))
            dist = distrax.Transformed(base, distrax.Tanh())
            action, log_prob = dist.sample_and_log_prob(seed=action_key)
            log_prob = log_prob.sum(-1)
            action_for_critic = action

        sa_repr = networks["sa_encoder"].apply(
            critic_params["sa_encoder"],
            jnp.concatenate([state, action_for_critic], axis=-1),
        )
        g_repr = networks["g_encoder"].apply(critic_params["g_encoder"], goals)
        qf_pi = energy_fn(cfg.energy_fn, sa_repr, g_repr)

        loss = jnp.mean(jnp.exp(log_alpha) * log_prob - qf_pi)
        # loss = -jnp.mean(qf_pi)
        return loss, log_prob

    def alpha_loss(alpha_params: AlphaParams, log_prob: jax.Array):
        alpha = jnp.exp(alpha_params["log_alpha"])
        return alpha * jnp.mean(jax.lax.stop_gradient(-log_prob - target_entropy))

    return actor_loss, alpha_loss


def _build_actor_alpha_metrics(actor_loss, alpha_loss, log_prob, log_alpha):
    return {
        "actor_loss": actor_loss,
        "alpha_loss": alpha_loss,
        "alpha": jnp.exp(log_alpha),
        "policy_entropy": -log_prob.mean(),
    }


def make_update_actor_alpha(
    cfg: TrainingConfig,
    networks: Networks,
    env: environment.Environment,
) -> Callable:
    actor_loss_fn, alpha_loss_fn = make_actor_and_alpha_losses(cfg, networks, env)

    def update_actor_alpha(
        transitions: Transition, training_state: TrainingState, key: PRNGKey,
    ):
        key, sample_key = jax.random.split(key)

        (a_loss, log_prob), actor_grad = jax.value_and_grad(actor_loss_fn, has_aux=True)(
            training_state.actor_state.params,
            training_state.critic_state.params,
            training_state.alpha_state.params["log_alpha"],
            transitions,
            sample_key,
        )
        new_actor_state = training_state.actor_state.apply_gradients(grads=actor_grad)

        al_loss, alpha_grad = jax.value_and_grad(alpha_loss_fn)(
            training_state.alpha_state.params, log_prob,
        )
        new_alpha_state = training_state.alpha_state.apply_gradients(grads=alpha_grad)

        training_state = training_state.replace(
            actor_state=new_actor_state,
            alpha_state=new_alpha_state,
        )
        log_alpha = training_state.alpha_state.params["log_alpha"]
        metrics = _build_actor_alpha_metrics(a_loss, al_loss, log_prob, log_alpha)
        return training_state, metrics, key

    return update_actor_alpha


def make_update_step(
    cfg: TrainingConfig,
    networks: Networks,
    env: environment.Environment,
) -> Callable:
    """One full training step: critic update + actor/alpha update + bump gradient_steps.

    Both update fns share the same transitions; each splits its own sample_key
    internally, so passing the carried key through is safe.
    """
    update_critic = make_update_critic(cfg, networks, env)
    update_actor_alpha = make_update_actor_alpha(cfg, networks, env)

    @chex.assert_max_traces(n=1)
    def update_step(
        transitions: Transition, training_state: TrainingState, key: PRNGKey,
    ):
        training_state, critic_metrics, key = update_critic(transitions, training_state, key)
        training_state, actor_alpha_metrics, key = update_actor_alpha(transitions, training_state, key)
        training_state = training_state.replace(
            gradient_steps=training_state.gradient_steps + 1,
        )
        return training_state, {**critic_metrics, **actor_alpha_metrics}, key

    return update_step


