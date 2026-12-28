"""Fix the random seeds so that experiments can be repeated."""

import random

import numpy as np
import torch


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)  # covers the CPU and every GPU

    # Always use the same convolution algorithm, even if it is a bit slower
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
