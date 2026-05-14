from dataclasses import dataclass
from typing import Optional

from envs.env_factory import EnvSpec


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
    policy_lr: float = 3e-4
    critic_lr: float = 3e-4
    alpha_lr: float = 3e-4
    energy_fn: str = "dot"
    contrastive_loss_fn: str = "binary_nce"
    logsumexp_penalty_coeff: float = 0.00
    gamma: float = 0.98
    gumbel_temperature: float = 1.0  # Gumbel-softmax temperature for the discrete
                                     # actor loss. Lower → harder one-hot (closer to
                                     # true Categorical sample); higher → softer
                                     # (more entropy, easier gradient flow).

    # Replay Buffer Config
    traj_length: int = 500
    replay_capacity: int = 300_000     # number of trajectories the buffer holds
    replay_min_size: int = 10_000        # min trajectories before sampling allowed
    replay_batch_size: int = 256     # trajectories per sample

    # Training Config
    env_spec: EnvSpec = "gridworld-open"
    seed: int = 0
    num_envs: int = 1000
    num_train_steps: int = 10_000_000   # gradient updates total
    eval_every: int = 100_000         # epochs per scan block; also wandb log cadence
    warmup_gradient_steps: int = 500_000  # SGCRL-style: online_collect uses uniform
                                          # random actions until gradient_steps exceeds
                                          # this threshold, then switches to the
                                          # behavior_policy below. Avoids polluting the
                                          # buffer with untrained-actor "stuck against
                                          # wall" data.
    behavior_policy: str = "learned"  # post-warmup online collection policy:
                                      #   "random"  — uniform random actions
                                      #   "optimal" — BFS oracle (ε-greedy if
                                      #               oracle_epsilon > 0)
                                      #   "learned" — the trained actor (SGCRL default)
                                      # Warmup always uses uniform random regardless.
    oracle_epsilon: float = 0.0       # ε for behavior_policy="optimal": with prob ε
                                      # the oracle emits a uniform random action.
                                      # Ignored for other behavior policies.

    # Logging / experiment
    wandb_project: str = "crl-pessimism"
    wandb_run_name: Optional[str] = None
    wandb_mode: str = "online"       # "online" | "offline" | "disabled"
    checkpoint_dir: str = "checkpoints"
    video_frame_stride: int = 1      # render every Nth step in eval rollout video

    # Profiling (consumed by profile.py only). Production runner.py ignores these.
    profile_dir: str = "profile_logs"
    profile_blocks: int = 2          # number of nvtx-bracketed profile blocks
    profile_iters: int = 50          # python-loop iterations inside each block
