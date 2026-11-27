import random

import numpy as np


def set_seed(seed=42):
    """Seed Python, NumPy, and PyTorch where available.

    When PyTorch is installed, favor deterministic cuDNN operations and disable cuDNN
    benchmarking.

    Args:
        seed (int): Integer seed to apply to the supported random generators.
    """
    # Set the seed for Python's built-in random module.
    random.seed(seed)

    # Set the seed for NumPy's global random number generator.
    np.random.seed(seed)

    # Set the seed for PyTorch if it is installed.
    try:
        import torch
    except ImportError:
        return

    # Set the seed for PyTorch operations on the CPU.
    torch.manual_seed(seed)

    # Set the seed for PyTorch operations on available GPUs.
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    # Configure PyTorch to favor deterministic CUDA operations.
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False