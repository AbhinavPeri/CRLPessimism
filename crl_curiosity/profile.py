"""Profile-mode entry point for crl_random.

Drops the outer @jax.jit + lax.scan from runner.py and replaces it with a
Python for-loop. Each section (buffer_sample, critic_value_and_grad,
optimizer_step) is its own jitted op bracketed by an nvtx.annotate band, with
a block_until_ready barrier so the GPU work completes before the band closes —
otherwise async dispatch would smear timings across the next band.

Trade-off: dropping the outer jit + scan loses cross-step fusion and adds
Python overhead per step, so absolute SPS is lower than runner.py. But the
ratio between sections is what matters for finding bottlenecks.

Run under nsys to capture the timeline:

    nsys profile --trace=cuda,nvtx,osrt -o profile_logs/run \\
        python -m crl_random.profile --eval-every 50 --profile-blocks 2

(`--eval-every` is unused here; `--profile-iters` controls the per-block step
count.)
"""
from math import ceil

import jax
import jax.random
import nvtx
import tyro

from crl_curiosity.config import TrainingConfig
from crl_curiosity.losses import critic_apply_gradients, make_critic_value_and_grad
from crl_curiosity.networks import initialize_networks
from envs.env_factory import make_env
from utils.buffer import initialize_replay_buffer
from utils.rollout import make_prefill, make_random_policy


def profile_crl_critic(cfg: TrainingConfig) -> None:
    key = jax.random.PRNGKey(cfg.seed)
    key, net_key, prefill_key = jax.random.split(key, 3)

    env, env_params = make_env(cfg.env_spec)
    obs_space = env.observation_space(env_params)
    action_space = env.action_space(env_params)

    training_state, networks = initialize_networks(net_key, obs_space, action_space, cfg)
    replay_buffer, buffer_state = initialize_replay_buffer(obs_space, action_space, cfg)

    prefill = make_prefill(
        env, env_params, make_random_policy(action_space), replay_buffer,
        num_envs=cfg.num_envs, traj_length=cfg.traj_length,
        n_prefill_chunks=ceil(cfg.replay_capacity / cfg.num_envs),
    )
    # Compile prefill without running it, so the timed band below contains
    # only the actual collect_chunks GPU work — not tracing + XLA compile.
    # Calling prefill twice would add the trajectories to the buffer twice;
    # .lower(...).compile() populates the JIT cache without execution.
    prefill.lower(prefill_key, buffer_state, training_state).compile()
    with nvtx.annotate("prefill", color="yellow"):
        prefill_key, buffer_state, training_state = prefill(
            prefill_key, buffer_state, training_state, None,
        )
        jax.block_until_ready(training_state.env_steps)
    assert bool(replay_buffer.can_sample(buffer_state)), (
        "prefill did not satisfy replay_min_size"
    )

    # Each section is its own jitted op so we can bracket the host-side call
    # with an nvtx band. nvtx.annotate is a Python context manager and cannot
    # reach inside a jitted function, so we have to split the work out here.
    sample_batch = jax.jit(lambda bs, k: replay_buffer.sample(bs, k).experience)
    value_and_grad = jax.jit(make_critic_value_and_grad(cfg, networks))
    apply_gradients = jax.jit(critic_apply_gradients)

    def one_step(key, training_state):
        key, sample_key, grad_key = jax.random.split(key, 3)

        with nvtx.annotate("buffer_sample", color="green"):
            batch = sample_batch(buffer_state, sample_key)
            jax.block_until_ready(batch)

        with nvtx.annotate("critic_value_and_grad", color="blue"):
            grad, _, _ = value_and_grad(batch, training_state, grad_key)
            jax.block_until_ready(grad)

        with nvtx.annotate("optimizer_step", color="orange"):
            training_state = apply_gradients(training_state, grad)
            jax.block_until_ready(training_state.critic_state.params)

        return key, training_state

    # Warmup: triggers compilation + cuDNN/cuBLAS autotune so the first
    # profile block isn't dominated by first-call overhead.
    with nvtx.annotate("warmup", color="gray"):
        for _ in range(3):
            key, training_state = one_step(key, training_state)

    for i in range(cfg.profile_blocks):
        with nvtx.annotate(f"profile_block_{i}", color="purple"):
            for _ in range(cfg.profile_iters):
                key, training_state = one_step(key, training_state)

    print(
        f"done — captured {cfg.profile_blocks} blocks of "
        f"{cfg.profile_iters} steps each"
    )


def main() -> None:
    cfg = tyro.cli(TrainingConfig)
    profile_crl_critic(cfg)


if __name__ == "__main__":
    main()
