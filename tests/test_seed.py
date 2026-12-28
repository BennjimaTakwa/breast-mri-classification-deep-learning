import random

import numpy as np
import torch

from src.utils.seed import set_seed


def draw():
    return random.random(), np.random.rand(3).tolist(), torch.rand(3).tolist()


def test_same_seed_gives_same_numbers():
    set_seed(42)
    first = draw()
    set_seed(42)
    second = draw()
    assert first == second


def test_different_seeds_give_different_numbers():
    set_seed(42)
    first = draw()
    set_seed(7)
    second = draw()
    assert first != second
