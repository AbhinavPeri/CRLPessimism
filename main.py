"""Production training entry point.

For per-section profiling (nvtx-bracketed Python loop with individually-jitted
sub-ops), run profile.py instead.
"""
import dataclasses
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import jax.random
import matplotlib.pyplot as plt
import tyro
import wandb
from rich.progress import (
    BarColumn,
    MofNCompleteColumn,
    Progress,
    TextColumn,
    TimeElapsedColumn,
    TimeRemainingColumn,
)

from config import TrainingConfig
from envs.env_factory import make_env
from evals.critic_heatmap import make_critic_heatmap_renderer
from models.network_factory import initialize_networks
from training.buffer_factory import initialize_replay_buffer
from training.critic_losses import make_update_critic
from training.rollout import make_prefill
from utils.serialization import save_pytree
from utils.types import TrainingState


def train_crl_critic(cfg: TrainingConfig) -> TrainingState:
    """Run the contrastive critic training loop.

    Lifecycle: init wandb -> build env/networks/buffer -> prefill -> for each
    eval block, scan `eval_every` updates -> log metrics + SPS to wandb ->
    final checkpoint -> return TrainingState.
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

    update_critic = make_update_critic(cfg, networks)
    prefill = make_prefill(cfg, env, env_params, action_space, replay_buffer)
    render_heatmap = make_critic_heatmap_renderer(cfg, env, env_params, networks)

    prefill_key, buffer_state, training_state = prefill(
        prefill_key, buffer_state, training_state
    )
    assert bool(replay_buffer.can_sample(buffer_state)), (
        "prefill did not satisfy replay_min_size"
    )

    @jax.jit
    def run_eval_block(key, training_state):
        """Scan cfg.eval_every updates; return new state and stacked metrics."""
        def single_epoch(carry, _):
            key, training_state = carry
            key, sample_key = jax.random.split(key)
            batch = replay_buffer.sample(buffer_state, sample_key).experience
            training_state, metrics, key = update_critic(batch, training_state, key)
            return (key, training_state), metrics

        (key, training_state), metrics_history = jax.lax.scan(
            single_epoch, (key, training_state), None, length=cfg.eval_every
        )
        return key, training_state, metrics_history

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
    )
    with progress:
        task = progress.add_task("training", total=n_blocks * cfg.eval_every)
        for block in range(n_blocks):
            key, training_state, metrics_history = run_eval_block(key, training_state)
            jax.block_until_ready(training_state.gradient_steps)  # accurate SPS

            now = time.time()
            cur_grad_steps = int(training_state.gradient_steps)
            sps = (cur_grad_steps - last_grad_steps) / max(now - last_time, 1e-9)
            last_time, last_grad_steps = now, cur_grad_steps

            metrics_means = {
                k: float(jnp.mean(v)) for k, v in metrics_history.items()
            }
            heatmap_fig = render_heatmap(training_state.critic_state.params)
            wandb.log(
                {
                    **metrics_means,
                    "sps": sps,
                    "env_steps": int(training_state.env_steps),
                    "gradient_steps": cur_grad_steps,
                    "critic_heatmap": wandb.Image(heatmap_fig),
                },
                step=cur_grad_steps,
            )
            plt.close(heatmap_fig)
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
