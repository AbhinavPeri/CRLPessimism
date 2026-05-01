import dataclasses
import time
from dataclasses import dataclass
from math import ceil
from pathlib import Path
from typing import Any, NamedTuple, Optional, Tuple, TypedDict

import jax
import jax.numpy as jnp
import jax.random
import numpy as np
import optax
import pointax
import tyro
import wandb
from flashbax.buffers.trajectory_buffer import TrajectoryBuffer, BufferState
from flax import struct
from flax.training.train_state import TrainState
from gymnax.environments import environment, EnvState
from gymnax.environments.spaces import Discrete, Space
from rich.progress import (
    BarColumn,
    MofNCompleteColumn,
    Progress,
    TextColumn,
    TimeElapsedColumn,
    TimeRemainingColumn,
)
import flashbax as fbx

from gridworld import GridWorld, MapLayout
from networks import Encoder
from serialization import save_pytree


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
    """Container for a transition"""

    observation: jnp.ndarray
    action: jnp.ndarray
    reward: jnp.ndarray
    discount: jnp.ndarray
    extras: jnp.ndarray = ()


@dataclass
class TrainingConfig:
    """All knobs for training. Each field becomes a CLI flag via tyro."""

    # Algo Config
    repr_dim: int = 64
    network_width: int = 256
    network_depth: int = 2
    skip_connections: int = 4
    use_relu: bool = False
    use_ln: bool = False
    critic_lr: float = 3e-4
    energy_fn: str = "norm"
    contrastive_loss_fn: str = "fwd_infonce"
    logsumexp_penalty_coeff: float = 0.1
    gamma: float = 0.95

    # Replay Buffer Config
    traj_length: int = 32
    replay_capacity: int = 10240     # number of trajectories the buffer holds
    replay_min_size: int = 64       # min trajectories before sampling allowed
    replay_batch_size: int = 256     # trajectories per sample

    # Training Config
    env_spec: str = "gridworld-open"
    seed: int = 0
    num_envs: int = 8
    num_train_steps: int = 1000000     # gradient updates total
    eval_every: int = 100000           # epochs per scan block; also wandb log cadence

    # Logging / experiment
    wandb_project: str = "crl-pessimism"
    wandb_run_name: Optional[str] = None
    wandb_mode: str = "online"      # "online" | "offline" | "disabled"
    checkpoint_dir: str = "checkpoints"
    checkpoint_every: int = 500     # save every N gradient steps; 0 = only final


def make_env(env_spec: str) -> Tuple[environment.Environment, environment.TEnvParams]:
    match env_spec:
        case "gridworld-open":
            env = GridWorld(layout=MapLayout.LARGE_OPEN, include_goal_in_obs=False)
            return env, env.default_params
        case "pointmass-open":
            # 24 cols x 16 rows, walls on the border, fully open interior.
            # 'R' spawn cell and 'G' goal cell sit at opposite corners.
            _W, _H = 24, 16
            LARGE_OPEN_LAYOUT = (
                    [[1] * _W]
                    + [[1, "R"] + [0] * (_W - 3) + [1]]
                    + [[1] + [0] * (_W - 2) + [1] for _ in range(_H - 4)]
                    + [[1] + [0] * (_W - 3) + ["G", 1]]
                    + [[1] * _W]
            )

            env = pointax.make_custom(LARGE_OPEN_LAYOUT, maze_id="LargeOpen")
            # Zero position noise so spawn/goal sit exactly at the R/G cell centers.
            params = env.default_params.replace(position_noise_range=0.0)
            return env, params
        case _:
            raise ValueError(f"Unknown env_spec: {env_spec!r}")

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

def initialize_replay_buffer(
    obs_space: Space,
    action_space: Space,
    cfg: TrainingConfig = TrainingConfig(),
) -> Tuple[TrajectoryBuffer, BufferState]:
    """Build a flashbax item-buffer where each item is a length-K trajectory.

    Add chunks shaped (num_envs, traj_length, ...) — each row is treated as
    one trajectory item. Sampling yields `replay_batch_size` full trajectories
    shaped (B, traj_length, ...) with no overlap between sample windows.
    """
    probe_key = jax.random.PRNGKey(0)
    obs_sample = obs_space.sample(probe_key)
    act_sample = action_space.sample(probe_key)

    dummy_traj = Transition(
        observation=jnp.zeros((cfg.traj_length, *obs_sample.shape), dtype=obs_sample.dtype),
        action=jnp.zeros((cfg.traj_length, *act_sample.shape), dtype=act_sample.dtype),
        reward=jnp.zeros((cfg.traj_length,), dtype=jnp.float32),
        discount=jnp.zeros((cfg.traj_length,), dtype=jnp.float32),
    )

    buffer = fbx.make_item_buffer(
        max_length=cfg.replay_capacity,
        min_length=cfg.replay_min_size,
        sample_batch_size=cfg.replay_batch_size,
        add_batches=True,
    )
    return buffer, buffer.init(dummy_traj)

def energy_fn(name, x, y):
    if name == "norm":
        return -jnp.sqrt(jnp.sum((x - y) ** 2, axis=-1) + 1e-6)
    elif name == "dot":
        return jnp.sum(x * y, axis=-1)
    elif name == "cosine":
        return jnp.sum(x * y, axis=-1) / (jnp.linalg.norm(x, axis=-1) * jnp.linalg.norm(y, axis=-1) + 1e-6)
    elif name == "l2":
        return -jnp.sum((x - y) ** 2, axis=-1)
    else:
        raise ValueError(f"Unknown energy function: {name}")


def contrastive_loss_fn(name, logits):
    if name == "fwd_infonce":
        critic_loss = -jnp.mean(jnp.diag(logits) - jax.nn.logsumexp(logits, axis=1))
    elif name == "bwd_infonce":
        critic_loss = -jnp.mean(jnp.diag(logits) - jax.nn.logsumexp(logits, axis=0))
    elif name == "sym_infonce":
        critic_loss = -jnp.mean(
            2 * jnp.diag(logits) - jax.nn.logsumexp(logits, axis=1) - jax.nn.logsumexp(logits, axis=0)
        )
    elif name == "binary_nce":
        critic_loss = -jnp.mean(jax.nn.sigmoid(logits))
    else:
        raise ValueError(f"Unknown contrastive loss function: {name}")
    return critic_loss

def update_critic(cfg: TrainingConfig, networks: CriticNetworks, transitions: Transition, training_state: TrainingState, key: jax.Array) -> Tuple[TrainingState, Any, jax.Array]:
    def critic_loss(critic_params: CriticParams, transitions: Transition, sample_key: jax.Array):
        sa_encoder_params, g_encoder_params = (
            critic_params["sa_encoder"],
            critic_params["g_encoder"],
        )


        sa_key, g_key = jax.random.split(sample_key)
        sa_idx = jax.random.randint(sa_key, shape=(cfg.replay_batch_size,), minval=0, maxval=cfg.traj_length, dtype=jnp.int32)
        offsets = jax.random.geometric(g_key, p=(1-cfg.gamma), shape=sa_idx.shape, dtype=jnp.int32)
        g_idx = jnp.minimum(sa_idx + offsets, cfg.traj_length - 1)

        state = transitions.observation[jnp.arange(cfg.replay_batch_size,), sa_idx]
        action = transitions.action[jnp.arange(cfg.replay_batch_size,), sa_idx]
        goals = transitions.observation[jnp.arange(cfg.replay_batch_size,), g_idx]

        # Discrete actions arrive as scalar ints (B,); promote to (B, 1) float
        # so they concatenate with state along the feature axis.
        if action.ndim == state.ndim - 1:
            action = action[..., None].astype(state.dtype)

        sa_repr = networks["sa_encoder"].apply(sa_encoder_params, jnp.concatenate([state, action], axis=-1))
        g_repr = networks["g_encoder"].apply(
            g_encoder_params, goals
        )

        # InfoNCE
        logits = energy_fn(cfg.energy_fn, sa_repr[:, None, :], g_repr[None, :, :])
        critic_loss = contrastive_loss_fn(cfg.contrastive_loss_fn, logits)

        # logsumexp regularisation
        logsumexp = jax.nn.logsumexp(logits + 1e-6, axis=1)
        critic_loss += cfg.logsumexp_penalty_coeff * jnp.mean(logsumexp**2)

        I = jnp.eye(logits.shape[0])
        correct = jnp.argmax(logits, axis=1) == jnp.argmax(I, axis=1)
        logits_pos = jnp.sum(logits * I) / jnp.sum(I)
        logits_neg = jnp.sum(logits * (1 - I)) / jnp.sum(1 - I)

        return critic_loss, (logsumexp, I, correct, logits_pos, logits_neg)

    key, sample_key = jax.random.split(key)
    (loss, (logsumexp, I, correct, logits_pos, logits_neg)), grad = jax.value_and_grad(
        critic_loss, has_aux=True
    )(training_state.critic_state.params, transitions, sample_key)
    new_critic_state = training_state.critic_state.apply_gradients(grads=grad)
    training_state = training_state.replace(
        critic_state=new_critic_state,
        gradient_steps=training_state.gradient_steps + 1,
    )

    metrics = {
        "categorical_accuracy": jnp.mean(correct),
        "logits_pos": logits_pos,
        "logits_neg": logits_neg,
        "logsumexp": logsumexp.mean(),
        "critic_loss": loss,
    }

    return training_state, metrics, key


def train_crl_critic(cfg: TrainingConfig) -> TrainingState:
    """Run the contrastive critic training loop.

    Lifecycle: init wandb -> build env/networks/buffer -> prefill -> for each
    eval block, scan `eval_every` updates -> log metrics + SPS to wandb ->
    optional checkpoint -> final checkpoint -> return TrainingState.
    """
    wandb.init(
        project=cfg.wandb_project,
        name=cfg.wandb_run_name,
        config=dataclasses.asdict(cfg),
        mode=cfg.wandb_mode,
    )
    checkpoint_dir = Path(cfg.checkpoint_dir)

    key = jax.random.PRNGKey(cfg.seed)
    key, net_key, prefill_key = jax.random.split(key, 3)

    env, env_params = make_env(cfg.env_spec)
    obs_space = env.observation_space(env_params)
    action_space = env.action_space(env_params)

    training_state, networks = initialize_networks(net_key, obs_space, action_space, cfg)
    replay_buffer, buffer_state = initialize_replay_buffer(obs_space, action_space, cfg)

    def collect_chunk(key: jax.Array) -> Tuple[Transition, jax.Array]:
        """Reset cfg.num_envs envs, scan cfg.traj_length steps, return (N, K, ...)."""
        def single_step(carry, _):
            key, obs, env_state = carry
            key, act_key, step_key = jax.random.split(key, 3)
            act_keys = jax.random.split(act_key, cfg.num_envs)
            step_keys = jax.random.split(step_key, cfg.num_envs)

            actions = jax.vmap(action_space.sample)(act_keys)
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

        key, reset_key = jax.random.split(key)
        env_keys = jax.random.split(reset_key, cfg.num_envs)
        obs, env_state = jax.vmap(env.reset_env, in_axes=(0, None))(env_keys, env_params)

        (key, _, _), trajs = jax.lax.scan(
            single_step, (key, obs, env_state), None, length=cfg.traj_length
        )

        # (T, N, ...) -> (N, T, ...) for buffer.add(add_batches=True).
        trajs = jax.tree.map(lambda x: jnp.swapaxes(x, 0, 1), trajs)
        return trajs, key

    def collect_chunks(key: jax.Array, n_chunks: int) -> Tuple[Transition, jax.Array]:
        def f(carry_key, _):
            chunk, new_key = collect_chunk(carry_key)
            return new_key, chunk

        key, chunks = jax.lax.scan(f, key, None, length=n_chunks)
        # (C, N, T, ...) -> (C*N, T, ...)
        chunks = jax.tree.map(
            lambda x: jnp.reshape(x, (cfg.num_envs * n_chunks, *x.shape[2:])), chunks
        )
        return chunks, key

    # ------------------------------------------------------------------ prefill
    n_prefill_chunks = ceil(cfg.replay_min_size / cfg.num_envs)

    @jax.jit
    def prefill(key, buffer_state, training_state):
        chunks, key = collect_chunks(key, n_prefill_chunks)
        buffer_state = replay_buffer.add(buffer_state, chunks)
        training_state = training_state.replace(
            env_steps=training_state.env_steps
            + n_prefill_chunks * cfg.num_envs * cfg.traj_length
        )
        return key, buffer_state, training_state

    prefill_key, buffer_state, training_state = prefill(
        prefill_key, buffer_state, training_state
    )
    assert bool(replay_buffer.can_sample(buffer_state)), (
        "prefill did not satisfy replay_min_size"
    )

    # ------------------------------------------------------- inner scan helper
    @jax.jit
    def run_eval_block(key, training_state):
        """Scan cfg.eval_every updates; return new state and stacked metrics."""
        def single_epoch(carry, _):
            key, training_state = carry
            key, sample_key = jax.random.split(key)
            batch = replay_buffer.sample(buffer_state, sample_key).experience
            training_state, metrics, key = update_critic(
                cfg, networks, batch, training_state, key
            )
            return (key, training_state), metrics

        (key, training_state), metrics_history = jax.lax.scan(
            single_epoch, (key, training_state), None, length=cfg.eval_every
        )
        return key, training_state, metrics_history

    # ------------------------------------------------------------- outer loop
    n_blocks = max(1, cfg.num_train_steps // cfg.eval_every)
    last_time = time.time()
    last_grad_steps = int(training_state.gradient_steps)

    progress = Progress(
        TextColumn("[bold blue]{task.description}"),
        BarColumn(),
        MofNCompleteColumn(),
        TextColumn("•"),
        TimeElapsedColumn(),
        TextColumn("/"),
        TimeRemainingColumn(),
        # disable=True,
    )
    with progress:
        task = progress.add_task("training", total=n_blocks * cfg.eval_every)
        for block in range(n_blocks):
            key, training_state, metrics_history = run_eval_block(
                key, training_state
            )
            jax.block_until_ready(training_state.gradient_steps)  # accurate SPS

            now = time.time()
            cur_grad_steps = int(training_state.gradient_steps)
            sps = (cur_grad_steps - last_grad_steps) / max(now - last_time, 1e-9)
            last_time, last_grad_steps = now, cur_grad_steps

            metrics_means = {
                k: float(jnp.mean(v)) for k, v in metrics_history.items()
            }
            wandb.log(
                {
                    **metrics_means,
                    "sps": sps,
                    "env_steps": int(training_state.env_steps),
                    "gradient_steps": cur_grad_steps,
                },
                step=cur_grad_steps,
            )
            progress.update(task, advance=cfg.eval_every)

    final_path = save_pytree(training_state, checkpoint_dir / "final.bin")
    print(f"saved final checkpoint to {final_path}")
    wandb.finish()
    return training_state


def main() -> None:
    cfg = tyro.cli(TrainingConfig)
    train_crl_critic(cfg)


if __name__ == "__main__":
    main()













