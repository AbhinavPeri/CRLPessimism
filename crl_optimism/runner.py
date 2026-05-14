"""Production training entry point for crl_random.

For per-section profiling (nvtx-bracketed Python loop with individually-jitted
sub-ops), run profile.py instead.
"""
import dataclasses
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from math import ceil
from pathlib import Path

import chex
import jax
import jax.numpy as jnp
import jax.random
import matplotlib.pyplot as plt
import numpy as np
import tyro
import wandb

# Persistent JAX compilation cache — turns ~5s cold compile into ~1s on reruns.
# Safe to call before any other JAX use; settings are global.
jax.config.update("jax_compilation_cache_dir", "/tmp/jax_cache")
jax.config.update("jax_persistent_cache_min_entry_size_bytes", -1)
jax.config.update("jax_persistent_cache_min_compile_time_secs", 0)
from rich.progress import (
    BarColumn,
    MofNCompleteColumn,
    Progress,
    TextColumn,
    TimeElapsedColumn,
    TimeRemainingColumn,
)

from crl_optimism.config import TrainingConfig
from crl_optimism.evals import (
    make_critic_heatmap_renderer,
    make_mi_diagnostics_renderer,
    make_rollout_video_renderer,
    sample_obs_for_overlay,
)
from crl_optimism.losses import make_update_critic, make_update_step
from crl_optimism.networks import TrainingState, initialize_networks, make_policy
from envs.env_factory import make_env
from utils.buffer import initialize_replay_buffer
from utils.rollout import make_collect_chunk, make_collect_chunks, make_prefill
from utils.serialization import save_pytree
from utils.optimal import make_optimal_policy


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def train_crl(cfg: TrainingConfig) -> TrainingState:
    """Run the contrastive critic training loop.

    Lifecycle: init wandb -> build env/networks/buffer -> prefill -> for each
    eval block, scan `eval_every` updates -> log metrics + SPS to wandb ->
    final checkpoint -> return TrainingState.
    """
    _log("init wandb")
    wandb.init(
        project=cfg.wandb_project,
        name=cfg.wandb_run_name,
        config=dataclasses.asdict(cfg),
        mode=cfg.wandb_mode,
    )
    checkpoint_dir = Path(cfg.checkpoint_dir)

    key = jax.random.PRNGKey(cfg.seed)
    key, net_key, prefill_key = jax.random.split(key, 3)

    _log(f"build env (env_spec={cfg.env_spec})")
    env, env_params = make_env(cfg.env_spec)
    obs_space = env.observation_space(env_params)
    action_space = env.action_space(env_params)

    _log("init networks + replay buffer")
    training_state, networks = initialize_networks(net_key, env, env_params, cfg)
    replay_buffer, buffer_state = initialize_replay_buffer(obs_space, action_space, cfg)

    # Build the policy fns ONCE (signature: (params, obs, goal, key) -> action).
    # Same Python object across all calls — params flow at runtime so changing
    # actor weights doesn't trigger a recompile in any consumer.
    #   random_policy_fn — always used for prefill + the warmup phase.
    #   policy_fn        — used for online collection after warmup; selected by
    #                      cfg.behavior_policy.
    random_policy_fn = lambda _params, _obs, _goal, _key: action_space.sample(_key)
    match cfg.behavior_policy:
        case "random":
            policy_fn = random_policy_fn
        case "optimal":
            policy_fn, _oracle_dist = make_optimal_policy(
                env, env_params, epsilon=cfg.oracle_epsilon,
            )
        case "learned":
            policy_fn = make_policy(networks, action_space)
        case other:
            raise ValueError(
                f"unknown behavior_policy={other!r} "
                f"(expected 'random' | 'optimal' | 'learned')"
            )
    _log(f"behavior_policy={cfg.behavior_policy}"
         + (f" (oracle_epsilon={cfg.oracle_epsilon})"
            if cfg.behavior_policy == "optimal" else ""))

    _log("build update / collect / render closures")
    prefill = make_prefill(
        env, env_params, random_policy_fn, replay_buffer,
        num_envs=cfg.num_envs, traj_length=cfg.traj_length,
        n_prefill_chunks=ceil(cfg.replay_min_size / cfg.num_envs),
    )
    # Two parallel collect closures so single_update_collect can pick at runtime
    # via lax.cond based on training_state.gradient_steps (SGCRL's
    # InitiallyRandomActor — keep emitting uniform random actions until the
    # learner has produced a meaningfully-trained policy).
    online_collect_random = make_collect_chunks(
        env, env_params, random_policy_fn,
        num_envs=cfg.num_envs, traj_length=cfg.traj_length,
    )
    online_collect_trained = make_collect_chunks(
        env, env_params, policy_fn,
        num_envs=cfg.num_envs, traj_length=cfg.traj_length,
    )
    update_step = make_update_step(cfg, networks, env)
    heatmap_compute, heatmap_draw = make_critic_heatmap_renderer(
        env, env_params, networks,
        env_spec=cfg.env_spec, energy_fn_name=cfg.energy_fn,
    )
    video_compute, video_draw = make_rollout_video_renderer(
        env, env_params, networks, action_space,
        env_spec=cfg.env_spec, max_steps=cfg.traj_length,
        frame_stride=cfg.video_frame_stride,
    )
    # MI diagnostic — None for envs that don't have a discrete binner yet
    # (pointmass, spiral). Runner branches on this below.
    mi_compute, mi_draw = make_mi_diagnostics_renderer(
        env, env_params, replay_buffer,
        env_spec=cfg.env_spec, gamma=cfg.gamma,
    )
    has_mi = mi_compute is not None

    @jax.jit
    @chex.assert_max_traces(n=1)
    def eval_compute(key, training_state, buffer_state):
        """One jitted dispatch for all eval GPU compute: overlay sample +
        max_a Q(s,a,g) heatmap + rollout for the video + (optional) MI
        diagnostic batch. Returns plain JAX arrays; matplotlib draws on the
        host afterwards."""
        key, viz_key, video_key, mi_key = jax.random.split(key, 4)
        sampled_obs = sample_obs_for_overlay(replay_buffer, buffer_state, viz_key)
        v = heatmap_compute(training_state.critic_state.params)
        obs_traj, term_traj = video_compute(training_state.actor_state.params, video_key)
        if has_mi:
            mi_obs, mi_actions = mi_compute(buffer_state, mi_key)
        else:
            mi_obs = jnp.zeros((0,), jnp.float32)
            mi_actions = jnp.zeros((0,), jnp.int32)
        return key, sampled_obs, v, obs_traj, term_traj, mi_obs, mi_actions

    _log(f"prefill ({cfg.replay_min_size} trajectories)")
    t0 = time.time()
    prefill_key, buffer_state, training_state = prefill(
        prefill_key, buffer_state, training_state, None,
    )
    jax.block_until_ready(training_state.env_steps)
    _log(f"prefill done in {time.time()-t0:.1f}s")

    assert bool(replay_buffer.can_sample(buffer_state)), (
        "prefill did not satisfy replay_min_size"
    )

    @jax.jit
    @chex.assert_max_traces(n=1)
    def run_eval_block(key, training_state, buffer_state):
        """Scan cfg.eval_every gradient updates, then collect one fresh chunk
        with the updated policy and add it to the buffer.
        """
        def single_update(carry, _):
            key, training_state, buffer_state = carry
            key, sample_key = jax.random.split(key)
            batch = replay_buffer.sample(buffer_state, sample_key).experience
            training_state, metrics, key = update_step(batch, training_state, key)
            return (key, training_state, buffer_state), metrics

        def single_update_collect(carry, _):
            key, training_state, buffer_state = carry
            (key, training_state, buffer_state), metrics = jax.lax.scan(
                single_update, (key, training_state, buffer_state), None, length=10 * cfg.num_envs,
            )

            key, rollout_key = jax.random.split(key)
            # InitiallyRandomActor (sgcrl/contrastive/utils.py:191-204): use
            # uniform random actions until the learned policy has been updated
            # warmup_gradient_steps times. Both branches return (chunk, key).
            chunk, _ = jax.lax.cond(
                training_state.gradient_steps < cfg.warmup_gradient_steps,
                lambda: online_collect_random(rollout_key, 1, training_state.actor_state.params),
                lambda: online_collect_trained(rollout_key, 1, training_state.actor_state.params),
            )
            buffer_state = replay_buffer.add(buffer_state, chunk)
            training_state = training_state.replace(
                env_steps=training_state.env_steps + cfg.num_envs * cfg.traj_length,
            )
            return (key, training_state, buffer_state), metrics


        (key, training_state, buffer_state), metrics_history = jax.lax.scan(
            single_update_collect, (key, training_state, buffer_state), None, length=cfg.eval_every // (10 * cfg.num_envs),
        )
        metrics_history = jax.tree_util.tree_map(
            lambda x: x.reshape(-1, *x.shape[2:]),
            metrics_history
        )

        return key, training_state, buffer_state, metrics_history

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
        disable=True
    )

    # Background thread for matplotlib + wandb.log so the next block's GPU
    # compute can start without waiting on host-side rendering. max_workers=1
    # keeps logs ordered and bounds memory (don't queue up dozens of pending
    # frames).
    log_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="render")

    def render_and_log(block_idx, v_np, sampled_obs_np, obs_traj_np, term_traj_np,
                       mi_obs_np, mi_actions_np,
                       metrics_means, sps, env_steps_val, grad_steps_val):
        """Runs in background thread. Inputs are pre-materialized numpy arrays
        to avoid touching JAX state from a non-main thread."""
        try:
            t0 = time.time()
            heatmap_fig = heatmap_draw(v_np, sampled_obs_np)
            frames, n_actual = video_draw(obs_traj_np, term_traj_np)
            mi_fig = mi_draw(mi_obs_np, mi_actions_np) if has_mi else None
            draw_dt = time.time() - t0

            payload = {
                **metrics_means,
                "sps": sps,
                "env_steps": env_steps_val,
                "gradient_steps": grad_steps_val,
                "critic_heatmap": wandb.Image(heatmap_fig),
                "rollout_video": wandb.Video(frames, fps=15, format="mp4"),
                "rollout_length": n_actual,
            }
            if mi_fig is not None:
                payload["mi_diagnostics"] = wandb.Image(mi_fig)
            wandb.log(payload, step=grad_steps_val)
            plt.close(heatmap_fig)
            if mi_fig is not None:
                plt.close(mi_fig)
            _log(f"block {block_idx}/{n_blocks-1}: render+log={draw_dt:.1f}s [bg]")
        except Exception:
            # Thread exceptions vanish silently otherwise — surface them.
            _log(f"render_and_log block {block_idx} FAILED:\n{traceback.format_exc()}")

    _log(f"start training loop — {n_blocks} blocks of {cfg.eval_every} steps each")
    try:
        with progress:
            task = progress.add_task("training", total=n_blocks * cfg.eval_every)
            for block in range(n_blocks):
                block_start = time.time()
                key, training_state, buffer_state, metrics_history = run_eval_block(
                    key, training_state, buffer_state,
                )
                jax.block_until_ready(training_state.gradient_steps)  # accurate SPS
                block_dt = time.time() - block_start
                if block == 0:
                    _log(f"block 0 done in {block_dt:.1f}s (includes JIT compile)")
                elif block == 1:
                    _log(f"block 1 done in {block_dt:.1f}s (steady-state)")

                now = time.time()
                cur_grad_steps = int(training_state.gradient_steps)
                sps = (cur_grad_steps - last_grad_steps) / max(now - last_time, 1e-9)
                last_time, last_grad_steps = now, cur_grad_steps

                metrics_means = {k: float(jnp.mean(v)) for k, v in metrics_history.items()}

                # Single jitted GPU dispatch for all eval compute.
                t0 = time.time()
                (key, sampled_obs, v, obs_traj, term_traj,
                 mi_obs, mi_actions) = eval_compute(
                    key, training_state, buffer_state,
                )
                # Materialize to numpy on the main thread so the bg thread
                # gets plain arrays (don't pass JAX arrays across threads —
                # they keep referencing GPU memory). v may be a single array
                # or a pytree (e.g. gridworld's {fwd_v, fwd_argmax, rev_v}).
                v_np = jax.tree.map(np.asarray, v)
                sampled_obs_np = np.asarray(sampled_obs)
                obs_traj_np = np.asarray(obs_traj)
                term_traj_np = np.asarray(term_traj)
                mi_obs_np = np.asarray(mi_obs) if has_mi else None
                mi_actions_np = np.asarray(mi_actions) if has_mi else None
                eval_compute_dt = time.time() - t0

                env_steps_val = int(training_state.env_steps)
                log_executor.submit(
                    render_and_log, block, v_np, sampled_obs_np, obs_traj_np,
                    term_traj_np, mi_obs_np, mi_actions_np,
                    metrics_means, sps, env_steps_val, cur_grad_steps,
                )
                _log(f"block {block}/{n_blocks-1}: train={block_dt:.1f}s "
                     f"eval_compute={eval_compute_dt:.2f}s "
                     f"sps={sps:.0f} grad_steps={cur_grad_steps} env_steps={env_steps_val}")
                progress.update(task, advance=cfg.eval_every)
    finally:
        # Wait for any in-flight render to finish before shutting down wandb.
        _log("draining log queue…")
        log_executor.shutdown(wait=True)

    final_path = save_pytree(training_state, checkpoint_dir / "final.bin")
    _log(f"saved final checkpoint to {final_path}")
    wandb.finish()
    return training_state


def main() -> None:
    cfg = tyro.cli(TrainingConfig)
    train_crl(cfg)


if __name__ == "__main__":
    main()
