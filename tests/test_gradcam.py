import numpy as np
import pytest
import torch
from torch import nn

from src.explainability.examples import background_share
from src.explainability.gradcam import grad_cam
from src.models.cnn import SmallCNN
from src.models.transfer import BACKBONES, TransferModel


@pytest.mark.parametrize("name", ["cnn", *BACKBONES])
def test_heatmap_has_the_size_of_the_image(name):
    torch.manual_seed(0)
    model = SmallCNN() if name == "cnn" else TransferModel(name, pretrained=False)
    heatmap, probabilities = grad_cam(model, torch.randn(1, 96, 96), category=1)
    assert heatmap.shape == (96, 96)
    assert 0 <= heatmap.min() and heatmap.max() <= 1
    assert probabilities.sum() == pytest.approx(1)


def test_heatmap_finds_the_bright_square():
    """Train on an easy task: is the bright square at the top or at the bottom?"""
    torch.manual_seed(0)
    images = 0.1 * torch.randn(32, 1, 64, 64)
    labels = torch.arange(32) % 2
    for image, label in zip(images, labels):
        column = int(torch.randint(4, 44, ()))
        row = 44 if label else 4
        image[0, row : row + 16, column : column + 16] += 3 if label else -3

    model = SmallCNN(dropout=0.0)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.005)
    for _ in range(30):
        optimizer.zero_grad()
        nn.functional.cross_entropy(model(images), labels).backward()
        optimizer.step()

    heatmap, probabilities = grad_cam(model, images[1])
    assert probabilities.argmax() == 1
    assert heatmap[32:].sum() > heatmap[:32].sum()  # the bright square is in the lower half


def test_background_share():
    pixels = np.zeros((4, 4))
    pixels[:, 2:] = 200  # the right half is the breast
    heatmap = np.zeros((4, 4))
    heatmap[0] = [1, 0, 1, 2]
    assert background_share(pixels, heatmap) == (0.25, 0.5)
