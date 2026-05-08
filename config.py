from dataclasses import dataclass
from typing import Literal, Optional

EnvSpec = Literal[
    "gridworld-open",
    "gridworld-maze",
    "pointmass-open",
    "pointmass-maze",
]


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
    traj_length: int = 500
    replay_capacity: int = 100000     # number of trajectories the buffer holds
    replay_min_size: int = 64        # min trajectories before sampling allowed
    replay_batch_size: int = 256     # trajectories per sample

    # Training Config
    env_spec: EnvSpec = "gridworld-open"
    seed: int = 0
    num_envs: int = 100
    num_train_steps: int = 10000000   # gradient updates total
    eval_every: int = 100000         # epochs per scan block; also wandb log cadence

    # Logging / experiment
    wandb_project: str = "crl-pessimism"
    wandb_run_name: Optional[str] = None
    wandb_mode: str = "online"       # "online" | "offline" | "disabled"
    checkpoint_dir: str = "checkpoints"
    checkpoint_every: int = 500      # save every N gradient steps; 0 = only final

    # Profiling (consumed by profile.py only). Production main.py ignores these.
    profile_dir: str = "profile_logs"
    profile_blocks: int = 2          # number of nvtx-bracketed profile blocks
    profile_iters: int = 50          # python-loop iterations inside each block
