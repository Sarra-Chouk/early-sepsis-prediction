"""Global RNG setup; estimators must still receive explicit random_state."""
import os
import random
import warnings
import numpy as np
from src.utils.config import DEFAULT_SEED


def seed_everything(seed=DEFAULT_SEED, deterministic=True):
    """Seed Python, NumPy and installed PyTorch with the experiment seed.

    Deterministic PyTorch algorithms raise when a backend cannot guarantee
    reproducibility. Set PYTHONHASHSEED before launching Python: changing it in
    an already running process cannot change the interpreter's hashing seed.
    New NumPy default_rng instances still need an explicit seed.
    """
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError("Seed must be an unsigned 32-bit integer")
    if os.environ.get("PYTHONHASHSEED") != str(seed):
        warnings.warn("Set PYTHONHASHSEED before starting Python for deterministic hashing", stacklevel=2)
    random.seed(seed)
    np.random.seed(seed)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    try:
        import torch
    except ImportError:
        return
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(deterministic)
    torch.backends.cudnn.deterministic = deterministic
    torch.backends.cudnn.benchmark = False


def seed_estimator(estimator, seed=DEFAULT_SEED):
    """Set random_state on a sklearn estimator and its nested Pipeline steps.

    sklearn estimators use their own random_state parameters. Global NumPy
    seeding alone does not document or guarantee their independent RNG state.
    The same estimator is returned, ready for later training.
    """
    params = {}
    for name in estimator.get_params(deep=True):
        if name.split("__")[-1] == "random_state":
            params[name] = seed
    return estimator.set_params(**params)
