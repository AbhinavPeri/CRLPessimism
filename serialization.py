"""Save/load JAX pytrees (TrainingState, params, etc.) to disk."""

from pathlib import Path
from typing import TypeVar

import flax.serialization

T = TypeVar("T")


def save_pytree(state: T, path: str | Path) -> Path:
    """Serialize any pytree to `path` via flax.serialization.

    Creates parent directories if missing. Returns the resolved path.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(flax.serialization.to_bytes(state))
    return path


def load_pytree(template: T, path: str | Path) -> T:
    """Restore a pytree from disk into the shape/dtype of `template`.

    `template` must be a pytree with the same structure as the saved object —
    typically a freshly initialized state of the same type. Field values in
    `template` are overwritten by the on-disk bytes; only the structure and
    leaf shapes/dtypes are used.
    """
    path = Path(path)
    return flax.serialization.from_bytes(template, path.read_bytes())
