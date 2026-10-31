"""Global RNG setup; estimators must still receive explicit random_state."""
import os
import random
import warnings
import numpy as np
from src.utils.config import DEFAULT_SEED


def seed_everything(seed=DEFAULT_SEED, deterministic=True):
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
    """Set all nested sklearn random_state parameters, including Pipeline steps."""
    params = {k: seed for k in estimator.get_params(deep=True) if k.split("__")[-1] == "random_state"}
    return estimator.set_params(**params)
