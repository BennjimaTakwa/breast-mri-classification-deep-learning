"""Grad-CAM: show which parts of an image increased the score of a category.

A heatmap shows where the model looked. It does not prove that there is a lesion.
"""

import numpy as np
import torch
from torch import nn

from src.models.cnn import SmallCNN


def last_feature_layer(model: nn.Module) -> nn.Module:
    """The last layer that still knows the position of the patterns."""
    if isinstance(model, SmallCNN):
        return model.features[-1][2]  # ReLU of the last block, before the pooling
    return model.last_layers[-1]


def grad_cam(
    model: nn.Module, image: torch.Tensor, category: int | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """Return a heatmap between 0 and 1, and the probability of each category.

    image: one normalized image (1 x height x width).
    category: the category to explain, by default the predicted one.
    """
    model.eval()
    saved = {}
    hook = last_feature_layer(model).register_forward_hook(
        lambda layer, inputs, output: saved.update(maps=output)
    )
    try:
        # The gradient must reach the feature maps, even when the layers are frozen
        batch = image.unsqueeze(0).clone().requires_grad_(True)
        scores = model(batch)[0]
    finally:
        hook.remove()

    category = int(scores.argmax()) if category is None else category
    maps = saved["maps"]
    gradients = torch.autograd.grad(scores[category], maps)[0]

    # Importance of each feature map: average effect on the score
    weights = gradients.mean(dim=(2, 3), keepdim=True)
    heatmap = (weights * maps).sum(dim=1, keepdim=True).relu()
    heatmap = nn.functional.interpolate(
        heatmap, size=image.shape[-2:], mode="bilinear", align_corners=False
    )[0, 0]
    heatmap = heatmap / heatmap.max().clamp(min=1e-8)
    return heatmap.detach().cpu().numpy(), scores.softmax(dim=0).detach().cpu().numpy()
